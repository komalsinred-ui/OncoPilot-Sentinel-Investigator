from __future__ import annotations

import os
import json
import re
from typing import Dict, Any, List, Optional

from openai import OpenAI

from oncodrift.chat.tools import (
    ToolContext,
    query_variants,
    variant_timeline,
    explain_variant,
    drilldown_variants,
    review_variant,
    retrieve_knowledge_tool,
)

SYSTEM = """
You are OncoDrift Copilot, a genomics cohort assistant.

Hard rules:
- You MUST use tools to answer. Do not invent data.
- Only claim something if it is supported by tool results.
- If the user asks for clinical interpretation beyond the available cohort data, say what you can and cannot conclude.
- Be concise, clinical, and structured.

When you answer:
- Provide: (1) direct answer, (2) what you queried (filters), (3) key evidence, (4) sources.
Sources must be from: variant_flags, swarm_reports, liquid_variants_std, and (for general concepts) the KB docs.

Filter handling rules (VERY IMPORTANT):
- If user asks for "late emergent <GENE>", drilldown MUST include filters: gene=<GENE>, late_emergent_flag=true
- If user asks for "suspect FP <GENE>", drilldown MUST include filters: gene=<GENE>, suspect_fp_flag=true
- If user asks for "top drifting <GENE>", drilldown MUST include filters: gene=<GENE>, drift_flag=true
- Always echo back filters actually applied (from tool output applied_filters).

RAG rules:
- If the user asks a GENERAL concept question (definitions, "what does X imply", clinical meaning),
  you MUST call retrieve_knowledge and ground the answer in returned chunks.
- If KB returns no chunks, say so and answer conservatively.
"""

# ---------------------------
# Intent helpers
# ---------------------------
KNOWN_GENES = ["ESR1", "TP53", "PIK3CA", "BRCA1", "BRCA2", "ERBB2"]

def _normalize_gene(val: Any) -> Any:
    if isinstance(val, str):
        return val.strip().upper()
    if isinstance(val, list):
        return [str(x).strip().upper() for x in val]
    return val

def _extract_gene_from_text(text: str) -> Optional[str]:
    p = (text or "").upper()
    for g in KNOWN_GENES:
        if re.search(rf"\b{re.escape(g)}\b", p):
            return g
    return None

def _is_general_concept_question(user_message: str) -> bool:
    """
    Heuristic: questions that should use KB (RAG), not cohort tables.
    """
    p = (user_message or "").lower()
    triggers = [
        "what is", "define", "meaning", "imply", "explain",
        "why does", "when is", "how to interpret", "clinical",
        "longitudinal", "liquid biopsy", "vaf drift", "artifact"
    ]
    # If user asks about a specific sample/variant, it's NOT purely general.
    specific = bool(re.search(r"\b(MTS|MB)[-–]\w+\b", user_message.upper())) or "variant_key" in p or "p." in p
    return (any(t in p for t in triggers) and not specific)

def _kb_doc_routing(user_message: str) -> Dict[str, Any]:
    """
    Deterministic doc routing to prevent retrieving unrelated gene docs
    for general questions like 'What is VAF drift?'.
    """
    p = (user_message or "").lower()
    gene = _extract_gene_from_text(user_message)

    definition_intent = any(k in p for k in ["what is", "define", "meaning of", "imply", "stands for"])
    artifact_intent = any(k in p for k in ["artifact", "false positive", "chip", "noise", "contamination", "index hopping"])
    drift_intent = any(k in p for k in ["drift", "drifting", "rising", "increase over time", "longitudinal"])
    late_intent = ("late" in p and "emerg" in p) or "late-emerg" in p
    concord_intent = any(k in p for k in ["concordance", "liquid-only", "tissue-only", "shared"])

    if gene:
        return {"doc_filter": [f"{gene.lower()}.md", "interpretation_playbook.md"], "top_k": 4}

    if artifact_intent:
        return {"doc_filter": ["artifacts.md", "glossary.md"], "top_k": 4}

    if drift_intent or late_intent or concord_intent:
        return {"doc_filter": ["interpretation_playbook.md", "glossary.md"], "top_k": 4}

    if definition_intent:
        return {"doc_filter": ["glossary.md"], "top_k": 3}

    return {"doc_filter": ["interpretation_playbook.md", "glossary.md"], "top_k": 3}

def _force_drilldown_filters(user_message: str, filters: Dict[str, Any]) -> Dict[str, Any]:
    p = (user_message or "").lower()
    forced = dict(filters or {})

    if "gene" in forced:
        forced["gene"] = _normalize_gene(forced["gene"])

    if ("late" in p and "emerg" in p):
        forced["late_emergent_flag"] = True
        if not forced.get("gene"):
            g = _extract_gene_from_text(user_message)
            if g:
                forced["gene"] = g

    if ("suspect" in p or "false positive" in p or "artifact" in p):
        forced["suspect_fp_flag"] = True
        if not forced.get("gene"):
            g = _extract_gene_from_text(user_message)
            if g:
                forced["gene"] = g

    if ("drift" in p or "drifting" in p or "rising" in p):
        forced["drift_flag"] = True
        if not forced.get("gene"):
            g = _extract_gene_from_text(user_message)
            if g:
                forced["gene"] = g

    if "gene" in forced:
        forced["gene"] = _normalize_gene(forced["gene"])

    return forced

def _better_rag_query(model_query: Optional[str], user_message: str) -> str:
    """
    Prefer model query if it’s non-trivial; otherwise fallback to user_message.
    """
    q = (model_query or "").strip()
    if len(q) < 12:
        return user_message
    # avoid overly generic one-word queries
    if len(q.split()) <= 2:
        return user_message
    return q

# ---------------------------
# Main
# ---------------------------
def run_openai(ctx: ToolContext, user_message: str, model: str = "gpt-4.1-mini") -> Dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return {"error": "Missing OPENAI_API_KEY environment variable."}

    client = OpenAI(api_key=api_key)

    tools = [
        {
            "type": "function",
            "function": {
                "name": "query_variants",
                "description": "Query cohort variants from variant_flags (authoritative). Always pass filters when user mentions gene/flags.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filters": {"type": "object"},
                        "limit": {"type": "integer", "default": 200},
                    },
                    "required": ["filters"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "variant_timeline",
                "description": "Get liquid VAF timeline for a given sample_id and variant_key.",
                "parameters": {
                    "type": "object",
                    "properties": {"sample_id": {"type": "string"}, "variant_key": {"type": "string"}},
                    "required": ["sample_id", "variant_key"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "explain_variant",
                "description": "Get swarm explanation/votes for a given sample_id and variant_key.",
                "parameters": {
                    "type": "object",
                    "properties": {"sample_id": {"type": "string"}, "variant_key": {"type": "string"}},
                    "required": ["sample_id", "variant_key"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "drilldown_variants",
                "description": "Pick representative variant cases matching filters and return their liquid VAF timelines. Must return applied_filters.",
                "parameters": {
                    "type": "object",
                    "properties": {"filters": {"type": "object"}, "top_n": {"type": "integer", "default": 5}},
                    "required": ["filters"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "review_variant",
                "description": "Return a full review pack: flags + swarm explanation/votes + liquid VAF timeline for sample_id and variant_key.",
                "parameters": {
                    "type": "object",
                    "properties": {"sample_id": {"type": "string"}, "variant_key": {"type": "string"}},
                    "required": ["sample_id", "variant_key"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "retrieve_knowledge",
                "description": "Retrieve curated clinical/genomics guidance from KB using embeddings. Use ONLY for general clinical concepts, not cohort facts.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "top_k": {"type": "integer", "default": 5},
                        "doc_filter": {"type": ["array", "null"], "items": {"type": "string"}},
                    },
                    "required": ["query"],
                },
            },
        },
    ]

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_message},
    ]

    tool_log: List[Dict[str, Any]] = []

    # ---- First model pass ----
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=tools,
        tool_choice="auto",
        max_tokens=800,
    )
    msg = resp.choices[0].message

    # ---- If model didn't call tools but this is a KB-style question, force RAG ----
    if not msg.tool_calls and _is_general_concept_question(user_message):
        routing = _kb_doc_routing(user_message)
        out = retrieve_knowledge_tool(
            ctx,
            query=user_message,
            top_k=int(routing["top_k"]),
            doc_filter=routing["doc_filter"],
        )
        if isinstance(out, dict):
            out.setdefault("applied_doc_filter", routing["doc_filter"])
            out.setdefault("applied_top_k", int(routing["top_k"]))

        tool_log.append({"tool": "retrieve_knowledge", "input": {"query": user_message, **routing}, "output": out})

        # ask model again with KB evidence available
        messages.append({
            "role": "tool",
            "tool_call_id": "forced_retrieve_knowledge",
            "content": json.dumps(out),
        })

        resp2 = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=800,
        )
        final_text = resp2.choices[0].message.content or ""
        return {"answer": final_text.strip(), "tool_log": tool_log}

    # ---- Normal tool execution path ----
    if msg.tool_calls:
        messages.append(msg)

        for call in msg.tool_calls:
            name = call.function.name
            args = json.loads(call.function.arguments or "{}")

            if name == "query_variants":
                out = query_variants(ctx, filters=args.get("filters", {}), limit=args.get("limit", 200))

            elif name == "variant_timeline":
                out = variant_timeline(ctx, sample_id=args["sample_id"], variant_key=args["variant_key"])

            elif name == "explain_variant":
                out = explain_variant(ctx, sample_id=args["sample_id"], variant_key=args["variant_key"])

            elif name == "drilldown_variants":
                raw_filters = args.get("filters", {}) or {}
                forced_filters = _force_drilldown_filters(user_message, raw_filters)
                top_n = int(args.get("top_n", 5))

                out = drilldown_variants(ctx, filters=forced_filters, top_n=top_n)
                if isinstance(out, dict) and "applied_filters" not in out:
                    out["applied_filters"] = forced_filters

            elif name == "review_variant":
                out = review_variant(ctx, sample_id=args["sample_id"], variant_key=args["variant_key"])

            elif name == "retrieve_knowledge":
                routing = _kb_doc_routing(user_message)
                doc_filter = args.get("doc_filter") or routing["doc_filter"]
                top_k = int(args.get("top_k", routing["top_k"]))
                query = _better_rag_query(args.get("query"), user_message)

                out = retrieve_knowledge_tool(ctx, query=query, top_k=top_k, doc_filter=doc_filter)
                if isinstance(out, dict):
                    out.setdefault("applied_doc_filter", doc_filter)
                    out.setdefault("applied_top_k", top_k)
                    out.setdefault("applied_query", query)

            else:
                out = {"error": f"Unknown tool: {name}"}

            tool_log.append({"tool": name, "input": args, "output": out})

            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": json.dumps(out)}
            )

        resp2 = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=800,
        )
        final_text = resp2.choices[0].message.content or ""
        return {"answer": final_text.strip(), "tool_log": tool_log}

    # If no tools were called and not a forced-RAG case, return the model message (rare)
    return {"answer": (msg.content or "").strip(), "tool_log": tool_log}
