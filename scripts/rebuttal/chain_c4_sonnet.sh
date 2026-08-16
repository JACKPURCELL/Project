#!/usr/bin/env bash
# Sonnet zero-shot generation for C4. Generation only — it is pure Bedrock and touches no GPU, so
# it runs while the 1M index is still building. The eval stage needs the embedding server and the
# finished index, and is launched separately once those are free.
#
# Sonnet runs a PREFIX of the 4B row list (fewer --n-rows on the same seed), so its rows stay a
# strict subset and every 4B-vs-Sonnet comparison is still paired.
set -uo pipefail
ROOT=/home/ubuntu/Project; cd "$ROOT"
export PYTHONPATH="${ROOT}/src:${ROOT}/scripts/rebuttal"
export AWS_REGION=us-east-1
export AWS_BEARER_TOKEN_BEDROCK="$(cat /tmp/claude-1000/-home-ubuntu-Project/bbf96907-d417-4883-9d1f-20e1aa1833bd/scratchpad/.bedrock_token)"
PY=/home/ubuntu/miniconda3/envs/verl2/bin/python
N=${N:-1024}
W=${W:-24}

for arm in perintent v1 single; do
  echo "=== sonnet gen: $arm ($N rows) ==="
  $PY scripts/rebuttal/c4_zeroshot.py --stage gen --model sonnet --arm "$arm" \
    --n-rows "$N" --workers "$W" --max-tokens 400
done
echo "=== sonnet gen done ==="
