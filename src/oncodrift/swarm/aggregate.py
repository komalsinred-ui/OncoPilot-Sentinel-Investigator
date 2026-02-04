from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any
from .agents import AgentVote, _level_to_num

@dataclass
class SwarmResult:
    concern_score: float          # 0-100
    confidence_score: float       # 0-100
    final_label: str             # "monitor" | "review" | "likely_artifact"
    narrative: str
    votes: List[AgentVote]

def aggregate_votes(votes: List[AgentVote]) -> SwarmResult:
    # Convert levels to numeric
    concern_nums = [_level_to_num(v.concern) for v in votes]
    conf_nums = [_level_to_num(v.confidence) for v in votes]

    # Average and scale to 0-100
    concern_score = (sum(concern_nums) / (3 * len(concern_nums))) * 100
    confidence_score = (sum(conf_nums) / (3 * len(conf_nums))) * 100

    # Label logic (simple + explainable)
    if any(v.agent == "assay_reliability" and "suspect FP" in v.reason for v in votes):
        final = "likely_artifact"
    elif concern_score >= 70 and confidence_score >= 55:
        final = "review"
    else:
        final = "monitor"

    # Build narrative
    top_reasons = "; ".join([f"{v.agent}: {v.reason}" for v in votes])
    narrative = f"Swarm consensus: {final}. Concern={concern_score:.1f}/100, Confidence={confidence_score:.1f}/100. Evidence: {top_reasons}"

    return SwarmResult(
        concern_score=round(concern_score, 2),
        confidence_score=round(confidence_score, 2),
        final_label=final,
        narrative=narrative,
        votes=votes
    )
