"""Runtime compatibility patches for the project Python entrypoints.

Python imports ``sitecustomize`` automatically when this directory is on
PYTHONPATH. verl/vLLM worker processes inherit ``PYTHONPATH=$PROJ/src`` from
``run_grpo_verl.sh``, so this keeps the patch local to project runs.
"""

try:
    from transformers.models.qwen2.tokenization_qwen2 import Qwen2Tokenizer

    if not hasattr(Qwen2Tokenizer, "all_special_tokens_extended"):
        Qwen2Tokenizer.all_special_tokens_extended = property(lambda self: self.all_special_tokens)
except Exception:
    pass
