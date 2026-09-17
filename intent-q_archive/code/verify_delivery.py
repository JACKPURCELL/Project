#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


TASK_INTENTS = {
    "amazon": ("personalized", "complementary", "trending", "brand_loyalty"),
    "mind": ("personalized", "exploratory", "trending", "zeitgeist"),
}


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ranking_metrics(ranked_ids: list[str], target_ids: list[str], ks: list[int]) -> dict[str, float]:
    """Binary relevance, one-based ranks, and per-example recall over all positives."""
    targets = set(target_ids)
    if not targets:
        raise ValueError("cannot score an example without relevant targets")
    if len(ranked_ids) != len(set(ranked_ids)):
        raise ValueError("duplicate IDs in a ranked list")
    hit_ranks = [rank for rank, item_id in enumerate(ranked_ids, 1) if item_id in targets]
    metrics = {}
    for k in ks:
        hits = [rank for rank in hit_ranks if rank <= k]
        dcg = math.fsum(1.0 / math.log2(rank + 1) for rank in hits)
        ideal = math.fsum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(targets)) + 1))
        metrics[f"ndcg@{k}"] = dcg / ideal
        metrics[f"recall@{k}"] = len(hits) / len(targets)
    return metrics


def summarize(groups: dict[str, list[dict[str, float]]], weights: dict[str, float]) -> dict:
    if any(not rows for rows in groups.values()):
        raise ValueError("missing evaluation intent group")
    names = next(iter(groups.values()))[0].keys()
    per_intent = {
        intent: {
            "record_count": len(rows),
            **{name: math.fsum(row[name] for row in rows) / len(rows) for name in names},
        }
        for intent, rows in groups.items()
    }
    total = sum(len(rows) for rows in groups.values())
    return {
        "record_count": total,
        "per_intent": per_intent,
        "macro": {
            name: math.fsum(group[name] for group in per_intent.values()) / len(per_intent)
            for name in names
        },
        "sample_mean": {
            name: math.fsum(group[name] * group["record_count"] for group in per_intent.values()) / total
            for name in names
        },
        "natural_frequency_weighted": {
            name: math.fsum(per_intent[intent][name] * weights[intent] for intent in groups)
            for name in names
        },
    }


def validate_ids(ids: object, context: str, *, allow_empty: bool) -> None:
    if not isinstance(ids, list) or any(not isinstance(value, str) or not value for value in ids):
        raise ValueError(f"invalid ID list: {context}")
    if not allow_empty and not ids:
        raise ValueError(f"empty target list: {context}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate IDs: {context}")


def evaluate_task(root: Path, task: str, payload: dict, ks: list[int]) -> dict:
    label_path = root / "data" / "evaluation" / f"{task}_labels.json"
    label_payload = json.loads(label_path.read_text(encoding="utf-8"))
    metadata = label_payload["metadata"]
    records = payload["records"]
    intents = TASK_INTENTS[task]
    if metadata["task"] != task or tuple(metadata["intents"]) != intents:
        raise ValueError(f"invalid label metadata: {task}")
    if metadata["record_count"] != len(records) or len(label_payload["records"]) != len(records):
        raise ValueError(f"label/result count mismatch: {task}")
    if max(ks) > metadata["ranking_cutoff_limit"]:
        raise ValueError(f"requested cutoff exceeds saved ranking depth: {task}")
    labels = {}
    for label in label_payload["records"]:
        example_id = label["example_id"]
        if example_id in labels:
            raise ValueError(f"duplicate label example ID: {task}/{example_id}")
        labels[example_id] = label
    if set(labels) != {record["example_id"] for record in records}:
        raise ValueError(f"label/result example IDs mismatch: {task}")

    weights = metadata["natural_frequency_weights"]
    if set(weights) != set(intents) or any(
        not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
        for value in weights.values()
    ) or not math.isclose(math.fsum(weights.values()), 1.0, abs_tol=1e-9):
        raise ValueError(f"invalid aggregation weights: {task}")
    intent_groups = {intent: [] for intent in intents}
    fusion_groups = {intent: [] for intent in intents}
    for record in records:
        example_id = record["example_id"]
        label = labels[example_id]
        if label["source_row_id"] != record["source_row_id"]:
            raise ValueError(f"label/result source row mismatch: {task}/{example_id}")
        intent = label["evaluation_intent"]
        if intent not in intents:
            raise ValueError(f"unknown evaluation intent: {task}/{example_id}")
        validate_ids(label["intent_target_ids"], f"{task}/{example_id}/intent targets", allow_empty=False)
        validate_ids(label["fusion_target_ids"], f"{task}/{example_id}/fusion targets", allow_empty=False)
        if not set(label["intent_target_ids"]) <= set(label["fusion_target_ids"]):
            raise ValueError(f"intent targets outside observed targets: {task}/{example_id}")
        outputs = {output["intent"]: output for output in record["intent_outputs"]}
        if len(outputs) != 4 or set(outputs) != set(intents):
            raise ValueError(f"invalid intent names: {task}/{example_id}")
        for output in outputs.values():
            validate_ids(output["retrieved_ids"], f"{task}/{example_id}/{output['intent']}", allow_empty=True)
            if not isinstance(output["parsed"], bool):
                raise ValueError(f"invalid parsed flag: {task}/{example_id}/{output['intent']}")
        fused_ids = record["fusion_output"]["retrieved_ids"]
        validate_ids(fused_ids, f"{task}/{example_id}/fusion", allow_empty=True)
        output = outputs[intent]
        intent_ids = output["retrieved_ids"] if output["parsed"] else []
        intent_groups[intent].append(ranking_metrics(intent_ids, label["intent_target_ids"], ks))
        # Score the stored fused ranking directly. Do not fuse the intent outputs again.
        fusion_groups[intent].append(ranking_metrics(fused_ids, label["fusion_target_ids"], ks))

    if any(len(rows) != 512 for rows in intent_groups.values()):
        raise ValueError(f"expected 512 examples per evaluation intent: {task}")
    return {
        "record_count": len(records),
        "unique_source_row_count": len({record["source_row_id"] for record in records}),
        "labels_path": str(label_path.relative_to(root)),
        "labels_sha256": file_hash(label_path),
        "inference_sha256": file_hash(root / "results" / "inference" / f"{task}.json"),
        "natural_frequency_weights": weights,
        "intent_outputs": {"target_scope": "matched_intent_targets", **summarize(intent_groups, weights)},
        "fusion_output": {"target_scope": "observed_targets", **summarize(fusion_groups, weights)},
    }


def print_metrics(task: str, report: dict, ks: list[int]) -> None:
    names = [name for k in ks for name in (f"ndcg@{k}", f"recall@{k}")]
    print(f"\n{task}: {report['record_count']} saved examples")
    print(f"{'output / group':40s} {'n':>5s} " + " ".join(f"{name:>12s}" for name in names))
    for output_name in ("intent_outputs", "fusion_output"):
        summary = report[output_name]
        rows = list(summary["per_intent"].items()) + [
            (name, {"record_count": summary["record_count"], **summary[name]})
            for name in ("macro", "natural_frequency_weighted")
        ]
        for group, row in rows:
            label = f"{output_name} / {group}"
            print(f"{label:40s} {row['record_count']:5d} " + " ".join(f"{row[name]:12.6f}" for name in names))


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the delivery and score its saved 2048 examples per task.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--ks", type=int, nargs="+", default=[10, 100], help="metric cutoffs, from 1 to 100")
    args = parser.parse_args()
    if any(k < 1 or k > 100 for k in args.ks):
        parser.error("--ks must be between 1 and 100; saved rankings contain at most the top 100 IDs")
    ks = sorted(set(args.ks))
    root = args.root.resolve()

    for checkpoint in ("amazon_intentq_step400", "mind_intentq_step400"):
        for name in ("config.json", "model.safetensors.index.json"):
            path = root / "checkpoints" / checkpoint / name
            if not path.exists():
                raise SystemExit(f"missing {path.relative_to(root)}")

    expected_record_keys = {"example_id", "source_row_id", "intent_outputs", "fusion_output"}
    expected_intent_keys = {"intent", "query_text", "parsed", "truncated", "retrieved_ids"}
    expected_fusion_keys = {"strategy", "retrieved_ids"}
    payloads = {}
    for task in ("amazon", "mind"):
        path = root / "results" / "inference" / f"{task}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["metadata"].get("artifact_type") != "inference_examples":
            raise SystemExit(f"invalid result metadata: {task}")
        if len(payload["records"]) != 2048:
            raise SystemExit(f"invalid row count: {task}")
        if payload["metadata"].get("record_count") != len(payload["records"]):
            raise SystemExit(f"invalid declared row count: {task}")
        payloads[task] = payload
        example_ids = set()
        for record in payload["records"]:
            if set(record) != expected_record_keys:
                raise SystemExit(f"invalid record fields: {task}/{record.get('example_id')}")
            if len(record["intent_outputs"]) != 4:
                raise SystemExit(f"invalid intent count: {task}/{record['example_id']}")
            if any(set(output) != expected_intent_keys for output in record["intent_outputs"]):
                raise SystemExit(f"invalid intent fields: {task}/{record['example_id']}")
            if set(record["fusion_output"]) != expected_fusion_keys:
                raise SystemExit(f"invalid fusion fields: {task}/{record['example_id']}")
            if record["example_id"] in example_ids:
                raise SystemExit(f"duplicate example id: {task}/{record['example_id']}")
            example_ids.add(record["example_id"])

    for name in ("paper_tables_1_3.json", "paper_table_4_mind.json"):
        if not (root / "results" / name).exists():
            raise SystemExit(f"missing paper table results: {name}")

    for dataset in ("amazon_multi_intent_balanced_400", "mind_candidate_aware_intent_next1_v7_balanced_400"):
        for split in ("train", "val"):
            path = root / "data" / "processed" / dataset / f"{split}-00000.parquet"
            if not path.exists():
                raise SystemExit(f"missing training input: {path.relative_to(root)}")
    for task in ("amazon", "mind"):
        if not (root / "data" / "requests" / f"{task}_example.jsonl").exists():
            raise SystemExit(f"missing request example: {task}")
    documents = sorted(str(path.relative_to(root)) for path in root.rglob("*.md"))
    allowed_documents = {"README.md", "README_zh.md"}
    if "README_zh.md" not in documents or not set(documents).issubset(allowed_documents):
        raise SystemExit(f"unexpected document layout: {documents}")
    inference_files = {path.name for path in (root / "code" / "research_pipeline" / "inference").glob("*.py")}
    if inference_files != {"run_pipeline.py", "fusion.py"}:
        raise SystemExit(f"unexpected inference layout: {sorted(inference_files)}")

    try:
        tasks = {task: evaluate_task(root, task, payload, ks) for task, payload in payloads.items()}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"evaluation failed: {exc}") from exc
    report = {
        "evaluation_type": "saved_ranking_metrics",
        "description": "Scores the packaged precomputed rankings; does not run checkpoints or measure single-run model inference.",
        "cutoffs": ks,
        "relevance": "binary",
        "aggregation": {
            "macro": "Unweighted mean of the four evaluation-intent group means.",
            "sample_mean": "Mean over all 2048 packaged examples, retaining distinct example IDs with repeated source rows.",
            "natural_frequency_weighted": "Group means weighted by the fixed natural-frequency weights in the packaged labels.",
        },
        "tasks": tasks,
    }
    report_path = root / "results" / "evaluation_metrics.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    for task, task_report in tasks.items():
        print_metrics(task, task_report, ks)
    print(f"\nmetrics saved to {report_path}")

    if args.write_manifest:
        entries = []
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.name != "MANIFEST.sha256.json":
                entries.append({
                    "path": str(path.relative_to(root)),
                    "bytes": path.stat().st_size,
                    "sha256": file_hash(path),
                })
        (root / "MANIFEST.sha256.json").write_text(
            json.dumps(entries, indent=2) + "\n", encoding="utf-8"
        )

    print("company delivery verification passed")


if __name__ == "__main__":
    main()
