#!/usr/bin/env bash
# Source this file after activating the Python environment.
PIPELINE_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PIPELINE_PROJECT_ROOT
export PYTHONPATH="${VERL_ROOT:-}:${PIPELINE_PROJECT_ROOT}/code/research_pipeline/data:${PIPELINE_PROJECT_ROOT}/code/research_pipeline/prompts:${PIPELINE_PROJECT_ROOT}/code/research_pipeline/retrieval:${PIPELINE_PROJECT_ROOT}/code/research_pipeline/reward:${PYTHONPATH:-}"
export AMAZON_EMBEDDING_URL="${AMAZON_EMBEDDING_URL:-http://127.0.0.1:8001}"
export MIND_EMBEDDING_URL="${MIND_EMBEDDING_URL:-http://127.0.0.1:8001}"
export AMAZON_PRODUCT_EMBEDDING_CACHE="${AMAZON_PRODUCT_EMBEDDING_CACHE:-${PIPELINE_PROJECT_ROOT}/artifacts/catalog_indexes/amazon}"
export MIND_NEWS_EMBEDDING_CACHE="${MIND_NEWS_EMBEDDING_CACHE:-${PIPELINE_PROJECT_ROOT}/artifacts/catalog_indexes/mind}"
export TOKENIZERS_PARALLELISM=false
