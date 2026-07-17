from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import compute_mind_candidate_aware_intent_reward as reward  # noqa: E402
from mind_candidate_aware_intent_prompt import SYSTEM_PROMPTS, build_messages  # noqa: E402


def response(query: str = "NFL team injuries and Week 10 game analysis") -> str:
    return f'<answer>{json.dumps({"query": query})}</answer>'


def test_each_intent_has_a_distinct_prompt_and_one_query_output() -> None:
    prompts = {}
    for intent in reward.SOURCES:
        messages = build_messages(
            intent=intent,
            long_term_history="NFL and NBA reporting",
            current_session="player injury news",
            trending_context="Week 10 games",
            zeitgeist_context="Chicago and New York Knicks",
            candidate_news="1. [sports/nfl] Team prepares for Week 10",
        )
        prompts[intent] = messages
        assert f"[INTENT]\n{intent.title()}" in messages[1]["content"]
        assert "[CURRENT IMPRESSION CANDIDATES]" in messages[1]["content"]
        assert '"query"' in messages[1]["content"]
        assert "Personalized\": " not in messages[1]["content"]
    assert len(set(SYSTEM_PROMPTS.values())) == 4


def test_parser_accepts_exact_single_query_and_partial_answer() -> None:
    complete = reward.parse_answer(response())
    partial = reward.parse_answer(response().replace("</answer>", ""))
    assert complete["parse_success"]
    assert partial["parse_success"] and partial["partial"]


def test_parser_rejects_joint_or_extra_key_output() -> None:
    joint = '<answer>{"query": "valid", "Personalized": "duplicate"}</answer>'
    parsed = reward.parse_answer(joint)
    assert parsed["json_parsed"]
    assert not parsed["parse_success"]


def test_reward_scores_only_the_current_intent_target(monkeypatch) -> None:
    class FakeCache:
        def get(self, ids):
            vectors = {
                "N1": [1.0, 0.0],
                "N2": [0.7, 0.3],
                "N3": [0.0, 1.0],
            }
            return ids, np.asarray([vectors[item] for item in ids], dtype=np.float32)

    class FakeClient:
        def embed(self, texts):
            return np.asarray([[1.0, 0.0] for _ in texts], dtype=np.float32)

    monkeypatch.setattr(reward, "get_cache", lambda: FakeCache())
    monkeypatch.setattr(reward, "get_client", lambda: FakeClient())
    result = reward.compute_score(
        "mind_candidate_aware_personalized",
        response(),
        {
            "intent": "personalized",
            "candidate_items": ["N1", "N2", "N3"],
            "target_items": ["N1"],
        },
    )
    assert result["applicable_personalized"] == 1.0
    assert result["applicable_exploratory"] == 0.0
    assert result["retrieval_reward"] == 1.0
    assert result["semantic_reward"] > 0.0
    assert result["source_reward"] <= result["score"] <= 1.0


def test_invalid_output_gates_retrieval_reward(monkeypatch) -> None:
    class FailingClient:
        def embed(self, texts):
            raise AssertionError("embedding must not run for invalid output")

    monkeypatch.setattr(reward, "get_client", lambda: FailingClient())
    result = reward.compute_score(
        "mind_candidate_aware_trending",
        '<answer>{"Trending": "wrong schema"}</answer>',
        {"intent": "trending", "candidate_items": ["N1"], "target_items": ["N1"]},
    )
    assert result["score"] == 0.0
    assert result["parse_success"] == 0.0
