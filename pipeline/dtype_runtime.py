from __future__ import annotations

import re
from types import MethodType
from typing import Iterable


def _input_dtype_preserving_forward(
    module: object,
    input_tensor: object,
    *args: object,
    **kwargs: object,
) -> object:
    output = module._napkin_original_forward(input_tensor, *args, **kwargs)
    return output.to(dtype=input_tensor.dtype)


def preserve_named_module_input_dtype(
    module: object,
    *,
    target_patterns: Iterable[str],
) -> int:
    """Cast selected module outputs back to their input tensor dtype.

    Normalization implementations commonly accumulate in FP32. Some also
    return FP32 when their parameter shell was initialized in FP32, which can
    violate the same-dtype contract of downstream accelerator kernels. This
    keeps the internal calculation untouched and restores the model's compute
    dtype at the module boundary. Name patterns keep the workaround narrowly
    scoped and reusable across model families.
    """

    if not hasattr(module, "named_modules"):
        return 0

    patterns = tuple(target_patterns)
    patched = 0
    for name, child in list(module.named_modules()):
        if not any(re.search(pattern, name) for pattern in patterns):
            continue
        if getattr(child, "_napkin_preserves_input_dtype", False):
            continue
        if not callable(getattr(child, "forward", None)):
            continue
        child._napkin_original_forward = child.forward
        child.forward = MethodType(_input_dtype_preserving_forward, child)
        child._napkin_preserves_input_dtype = True
        patched += 1
    return patched
