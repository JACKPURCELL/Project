from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import compute_mind_semantic_reward as semantic_reward  # noqa: E402
from compute_mind_semantic_reward import ndcg, parse_answer, rank_percentile, recall, score_one, zero_score  # noqa: E402
from build_mind_causal_zeitgeist import build_hourly_bursts  # noqa: E402
from mind_intent_retrieval_prompt import build_intent_retrieval_messages  # noqa: E402
from prepare_mind_semantic_grpo_data import strict_horizons  # noqa: E402
from mind_user_description_prompt import build_user_description_messages  # noqa: E402


def test_parser_accepts_exact_query_json_and_partial_answer() -> None:
    query = " ".join(f"topic{i}" for i in range(120))
    complete = parse_answer(f'<answer>{{"query": {json.dumps(query)}}}</answer>')
    partial = parse_answer(f'<answer>{{"query": {json.dumps(query)}}}')

    assert complete["valid"] and not complete["partial"]
    assert partial["valid"] and partial["partial"]
    assert partial["format_reward"] < complete["format_reward"]


def test_parser_rejects_extra_keys_and_truncates_long_query() -> None:
    invalid = parse_answer('<answer>{"query": "news", "reason": "x"}</answer>')
    long_query = " ".join(f"term{i}" for i in range(280))
    truncated = parse_answer(f'<answer>{{"query": {json.dumps(long_query)}}}</answer>')

    assert not invalid["valid"]
    assert truncated["valid"] and truncated["too_long"]
    assert truncated["length"] == 250


def test_horizon_starts_with_current_click_and_untagged_click_consumes_position() -> None:
    behaviors = pd.DataFrame(
        [
            {"user_id": "U1", "time": "2019-01-01 00:00:00", "impression_id": 1,
             "impressions": "N1-0 N2-1"},
            {"user_id": "U1", "time": "2019-01-01 01:00:00", "impression_id": 2,
             "impressions": "N3-1 N4-0"},
            {"user_id": "U1", "time": "2019-01-01 02:00:00", "impression_id": 3,
             "impressions": "N5-1"},
        ]
    )
    sources = {
        1: {"N2": {"personalized"}},
        2: {},
        3: {"N5": {"trending"}},
    }
    horizon = strict_horizons(
        behaviors,
        sources_by_imp=sources,
        known_news={"N1", "N2", "N3", "N4", "N5"},
        horizon_k=5,
    )[1]

    assert [(x["news_id"], x["position"], x["origin_impression_id"]) for x in horizon] == [
        ("N2", 0, 1),
        ("N3", 1, 2),
        ("N5", 2, 3),
    ]
    assert horizon[1]["sources"] == []
    assert horizon[2]["sources"] == ["trending"]


def test_ranking_metrics() -> None:
    ranked = ["N1", "N2", "N3", "N4"]
    assert recall(ranked, {"N2", "N4"}, 2) == 0.5
    assert 0.0 < ndcg(ranked, {"N2", "N4"}, 4) < 1.0
    assert rank_percentile(ranked, {"N1"}) == 1.0
    assert rank_percentile(ranked, {"N4"}) == 0.0
    assert rank_percentile(ranked, {"N1", "N4"}) == 0.5


def test_score_one_combines_ndcg_and_rank_percentile(monkeypatch) -> None:
    class FakeCache:
        def get(self, ids):
            vectors = {
                "N1": [1.0, 0.0],
                "N2": [0.8, 0.2],
                "N3": [0.0, 1.0],
            }
            return ids, np.array([vectors[nid] for nid in ids], dtype="float32")

    monkeypatch.setattr(semantic_reward, "get_cache", lambda: FakeCache())
    result = score_one(
        {"valid": True, "format_reward": 1.0, "partial": False, "too_short": False,
         "too_long": False, "length": 120},
        np.array([1.0, 0.0], dtype="float32"),
        {"intent": "personalized", "target_blocks": [{
            "candidate_items": ["N1", "N2", "N3"], "target_items": ["N2"]
        }]},
        rank_topk=10,
        semantic_temperature=0.05,
        hard_negative_k=1,
        lambda_rank_percentile=0.1,
        lambda_semantic=0.0,
        lambda_format=0.0,
    )
    assert result["rank_percentile"] == 0.5
    assert abs(result["score"] - result["ndcg@10"] - 0.05) < 1e-9


def test_hourly_zeitgeist_excludes_events_after_query_time() -> None:
    events = pd.DataFrame({
        "time": pd.to_datetime([
            "2019-01-01 07:00:00",
            "2019-01-01 08:00:00",
            "2019-01-01 12:30:00",
            "2019-01-01 12:45:00",
        ]),
        "entity_id": ["known_burst", "known_burst", "future_only", "future_only"],
    })
    pools = build_hourly_bursts(
        events,
        pd.DatetimeIndex(pd.to_datetime(["2019-01-01 00:00:00", "2019-01-01 12:00:00"])),
        current_hours=6,
        baseline_hours=24,
        min_baseline_hours=6,
        burst_ratio=3,
        min_current=2,
    )

    assert "known_burst" in pools[pd.Timestamp("2019-01-01 12:00:00")]
    assert "future_only" not in pools[pd.Timestamp("2019-01-01 12:00:00")]


def test_invalid_output_has_fixed_metric_schema() -> None:
    parsed = parse_answer("not an answer")
    score = zero_score(parsed, "exploratory")

    for source in ("personalized", "exploratory", "trending", "zeitgeist"):
        assert isinstance(score[f"ndcg_{source}"], float)
        assert isinstance(score[f"recall5_{source}"], float)
        assert score[f"intent_{source}"] == (1.0 if source == "exploratory" else 0.0)


def test_exploratory_user_description_requests_adjacent_interest() -> None:
    messages = build_user_description_messages(
        intent="exploratory",
        long_term_history="NBA and NFL stories",
        current_session="A documentary about urban architecture",
        trending_context="none",
        zeitgeist_context="none",
    )
    user = messages[1]["content"]

    assert "adjacent or emerging interests" in user
    assert "meaningfully different" in user
    assert "Do not make the dominant historical topics the main focus" in user
    assert "Good style" not in user
    assert "about 55%" not in user


def test_intent_retrieval_prompts_use_distinct_tasks_without_profile_language() -> None:
    systems = []
    objectives = []
    for intent in ("personalized", "exploratory", "trending", "zeitgeist"):
        messages = build_intent_retrieval_messages(
            intent=intent,
            long_term_history="NBA and NFL stories",
            current_session="A documentary about urban architecture",
            trending_context="A currently popular election story",
            zeitgeist_context="A rapidly bursting wildfire entity",
        )
        systems.append(messages[0]["content"])
        objectives.append(messages[1]["content"].split("[INTENT OBJECTIVE]\n", 1)[1].split(
            "\n\n[LONG-TERM CLICK HISTORY]", 1
        )[0])
        assert "This user may be interested in" in messages[1]["content"]
        assert "abstract psychological interpretation" in messages[1]["content"]
        assert "about 55%" not in messages[1]["content"]
        assert "Good style" not in messages[1]["content"]

        has_trending = "[TRENDING CONTEXT]" in messages[1]["content"]
        has_zeitgeist = "[ZEITGEIST CONTEXT]" in messages[1]["content"]
        assert has_trending == (intent == "trending")
        assert has_zeitgeist == (intent == "zeitgeist")

    assert len(set(systems)) == 4
    assert len(set(objectives)) == 4
