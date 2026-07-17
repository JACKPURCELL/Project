# Checkpoint Retention, 2026-07-16

Policy: retain the validation-best saved checkpoint and the final saved checkpoint for each experiment. If they are the same, retain one. Single-checkpoint smoke runs are unchanged.

| Experiment | Primary selection metric | Best | Last | Retained |
|---|---:|---:|---:|---:|
| Amazon direct BM25 clean | retrieval NDCG | 500 | 781 | 500, 781 |
| Amazon Rec-R1 BM25 | NDCG@50 | 600 | 756 | 600, 756 |
| Amazon Lucene metadata | NDCG@50 | 200 | 400 | 200, 400 |
| Amazon Lucene concise | NDCG@50 | 200 | 400 | 200, 400 |
| Amazon component v2 | NDCG@50 | 100 | 250 | 100, 250 |
| Amazon component v3 positive | NDCG@50 | 150 | 150 | 150 |
| Amazon semantic | NDCG@2000 | 100 | 200 | 100, 200 |
| Amazon sequential BM25 | NDCG@50 | 300 | 781 | 300, 781 |
| MIND direct BM25 pilot | retrieval reward | 50 | 100 | 50, 100 |
| MIND long example BM25 | retrieval NDCG | 500 | 699 | 500, 699 |
| MIND long query BM25 | retrieval reward | 200 | 400 | 200, 400 |
| MIND semantic V1 | common-set evaluation | 350 | 350 | 350 |
| MIND semantic V2 | common-set evaluation | 125 | 375 | 125, 375 |
| MIND semantic V3 | common-set evaluation | 375 | 375 | 375 |
| Qwen3-4B SFT | final evaluated model; no separate validation selection | 951 | 951 | 951 |

All one-step/one-checkpoint smoke experiments remain intact. MIND V1/V2/V3 recovery assets are archived at `reports/recovery/mind_dense_attempts_0716/config_logs_snapshot.tar.gz` with SHA256 `8520571f7a1493f039fd376a8d4b94ae672d095f038ec356231e986741ef03eb`.

The cleanup removes only `global_step_*` directories. It does not remove logs, reports, launchers, processed data, rollout logs, merged SFT models, or experiment directories.

## Cleanup Result

- Completed: 2026-07-16
- Removed: 88 intermediate checkpoints
- Removed apparent bytes: 4,222,863,754,661 bytes
- Checkpoint storage: 5.3 TB before, 1.5 TB after
- Filesystem availability: 2.2 TB before, 6.0 TB after
- Post-cleanup dry-run: 0 additional checkpoints eligible for deletion
- Retained `global_step_*` directories: 31
