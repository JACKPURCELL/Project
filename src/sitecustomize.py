"""Runtime compatibility patches for the local verl/vLLM environment."""

try:
    import triton
    import triton.language as tl

    if not hasattr(tl, "constexpr_function") and hasattr(triton, "constexpr_function"):
        tl.constexpr_function = triton.constexpr_function
except Exception:
    pass
