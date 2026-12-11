"""Process-local Torch2.6 kernel configuration; attention math is unchanged."""
import importlib

import torch


def install():
    assert torch.__version__.startswith("2.6."), torch.__version__
    # Initialize the lowering registry before importing its kernel module.
    importlib.import_module("torch._inductor.lowering")
    module = importlib.import_module("torch._inductor.kernel.flex_attention")
    if not getattr(module, "_rule_v5_fixed_backward", False):
        original = module._get_default_config_bwd

        def valid_default(query):
            config = original(query)
            if query.get_size()[-1] == 128 and config[2] == 8:
                # Native Torch2.6 skips every eight-warp backward candidate.
                # This four-warp candidate compiled successfully in the GPU audit.
                return (32, 32, 4, 1)
            return config

        module._get_default_config_bwd = valid_default
        module._rule_v5_fixed_backward = True
    return {"torch": torch.__version__, "scope": "Current process only; no installed Torch files changed",
            "head128_backward_config": [32, 32, 4, 1],
            "attention_math_mask_GQA_changed": False, "autotune": False}
