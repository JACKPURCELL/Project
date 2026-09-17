#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()

    for checkpoint in ("amazon_intentq_step400", "mind_intentq_step400"):
        for name in ("config.json", "model.safetensors.index.json"):
            path = root / "checkpoints" / checkpoint / name
            if not path.exists():
                raise SystemExit(f"missing {path.relative_to(root)}")

    expected_record_keys = {"example_id", "source_row_id", "intent_outputs", "fusion_output"}
    expected_intent_keys = {"intent", "query_text", "parsed", "truncated", "retrieved_ids"}
    expected_fusion_keys = {"strategy", "retrieved_ids"}
    for task in ("amazon", "mind"):
        path = root / "results" / "inference" / f"{task}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["metadata"].get("artifact_type") != "inference_examples":
            raise SystemExit(f"invalid result metadata: {task}")
        if len(payload["records"]) != 2048:
            raise SystemExit(f"invalid row count: {task}")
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
    if documents != ["README_zh.md"]:
        raise SystemExit(f"unexpected document layout: {documents}")
    inference_files = {path.name for path in (root / "code" / "research_pipeline" / "inference").glob("*.py")}
    if inference_files != {"run_pipeline.py", "fusion.py"}:
        raise SystemExit(f"unexpected inference layout: {sorted(inference_files)}")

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
