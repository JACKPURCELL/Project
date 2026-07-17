from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import compute_mind_candidate_aware_reward as reward  # noqa: E402
from mind_candidate_aware_prompt import build_messages  # noqa: E402


def response(**overrides: str) -> str:
    values = {
        "Personalized": "stable basketball team coverage and player injury reporting",
        "Exploratory": "adjacent sports business and media rights reporting",
        "Trending": "currently popular playoff game and trade coverage",
        "Zeitgeist": "rapidly developing athlete transfer and league response",
    }
    values.update(overrides)
    return f"<answer>{json.dumps(values)}</answer>"


def test_prompt_exposes_candidates_but_forbids_ids_in_output() -> None:
    messages = build_messages(
        long_term_history="basketball stories",
        current_session="injury report",
        trending_context="playoffs",
        zeitgeist_context="major trade",
        candidate_news="1. [sports/nba] Lakers prepare for playoffs",
    )
    user = messages[1]["content"]
    assert "[CURRENT IMPRESSION CANDIDATES]" in user
    assert "Lakers prepare for playoffs" in user
    assert "Do not output candidate numbers" in user
    assert all(source in user for source in reward.SOURCES)


def test_parser_accepts_flat_four_source_json_and_partial_answer() -> None:
    complete = reward.parse_answer(response())
    partial = reward.parse_answer(response().replace("</answer>", ""))
    assert complete["parse_success"]
    assert partial["parse_success"] and partial["partial"]
    assert all(complete["queries"][source]["valid"] for source in reward.SOURCES)


def test_parser_scores_one_invalid_source_independently() -> None:
    parsed = reward.parse_answer(response(Exploratory=""))
    assert parsed["json_parsed"] and not parsed["parse_success"]
    assert parsed["queries"]["Personalized"]["valid"]
    assert not parsed["queries"]["Exploratory"]["valid"]


def test_joint_reward_mixes_ndcg_and_pairwise_cosine(monkeypatch) -> None:
    class FakeCache:
        def get(self, ids):
            vectors = {
                "N1": [1.0, 0.0],
                "N2": [0.7, 0.3],
                "N3": [0.0, 1.0],
            }
            return ids, np.asarray([vectors[x] for x in ids], dtype=np.float32)

    class FakeClient:
        def embed(self, texts):
            vectors = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]]
            return np.asarray(vectors[: len(texts)], dtype=np.float32)

    monkeypatch.setattr(reward, "get_cache", lambda: FakeCache())
    monkeypatch.setattr(reward, "get_client", lambda: FakeClient())
    result = reward.compute_score(
        "mind_candidate_aware_multiintent",
        response(),
        {
            "candidate_items": ["N1", "N2", "N3"],
            "all_target_items": ["N1", "N3"],
            "target_items_by_intent": {
                "personalized": ["N1"],
                "exploratory": ["N3"],
                "trending": [],
                "zeitgeist": [],
            },
        },
    )
    assert result["applicable_personalized"] == 1.0
    assert result["applicable_exploratory"] == 1.0
    assert result["applicable_trending"] == 0.0
    assert result["retrieval_reward"] > 0.0
    assert result["semantic_reward"] > 0.0
    assert result["union_ndcg@10"] > 0.0
    assert result["score"] > 0.0
