#!/usr/bin/env python
"""Config shim to load NVIDIA-Nemotron-3-Ultra-550B-A55B (nemotron_h, latent-MoE) under the
Aurora frameworks vLLM 0.15 stack.

Why this is needed
------------------
- transformers 4.57.6 (in frameworks/2025.3.1) has no `nemotron_h` in its AutoConfig map, so
  `AutoConfig.from_pretrained` raises "does not recognize this architecture".
- vLLM 0.15 ships its own `NemotronHConfig` and a full MoE-capable `nemotron_h` model, BUT:
    * `nemotron_h` is NOT in vLLM's `_CONFIG_REGISTRY`, so vLLM's `get_config()` falls through to
      HF `AutoConfig` (which fails as above); and
    * vLLM's `NemotronHConfig` predates this newer NVIDIA checkpoint schema: it derives
      `layers_block_type` from `hybrid_override_pattern` (a read-only property) and uses the older
      kwarg names (`mamba_n_groups`, `mamba_d_conv`, ...). This checkpoint's config.json instead
      provides an explicit `layers_block_type` list (incl. `moe`) and `n_groups`/`conv_kernel`/...,
      with `num_hidden_layers: null`.

Fix
---
Register a thin `NemotronHConfig` subclass for model_type "nemotron_h" that:
  1. converts `layers_block_type` -> `hybrid_override_pattern` using the vLLM char map
     (mamba=M, attention=*, mlp=-, **moe=E**) so the 48 MoE layers are built as MoE (not MLP);
  2. migrates new key names to the ctor kwargs vLLM 0.15 expects;
  3. derives `num_hidden_layers` from the pattern when it is null.

Just `import nemotron_h_shim` before constructing `vllm.LLM(...)` or launching `vllm serve`.
"""
from __future__ import annotations

_CHARMAP = {"mamba": "M", "attention": "*", "mlp": "-", "moe": "E"}


def _install():
    from vllm.transformers_utils.configs.nemotron_h import NemotronHConfig
    from transformers import AutoConfig

    class NemotronHUltraConfig(NemotronHConfig):
        model_type = "nemotron_h"

        def __init__(self, **kw):
            lbt = kw.pop("layers_block_type", None)  # read-only property on parent; drop it
            if "hybrid_override_pattern" not in kw and lbt:
                kw["hybrid_override_pattern"] = "".join(_CHARMAP[x] for x in lbt)
            # new NVIDIA schema key names -> vLLM 0.15 ctor kwargs
            if "n_groups" in kw and "mamba_n_groups" not in kw:
                kw["mamba_n_groups"] = kw["n_groups"]
            if "conv_kernel" in kw and "mamba_d_conv" not in kw:
                kw["mamba_d_conv"] = kw["conv_kernel"]
            if "expand" in kw and "mamba_expand" not in kw:
                kw["mamba_expand"] = kw["expand"]
            if not kw.get("num_hidden_layers") and kw.get("hybrid_override_pattern"):
                kw["num_hidden_layers"] = len(kw["hybrid_override_pattern"])
            super().__init__(**kw)

    try:
        AutoConfig.register("nemotron_h", NemotronHUltraConfig, exist_ok=True)
    except TypeError:
        # older transformers without exist_ok
        try:
            AutoConfig.register("nemotron_h", NemotronHUltraConfig)
        except Exception:
            pass
    # also make vLLM's own registry prefer our class if it ever adds nemotron_h lookup
    try:
        import vllm.transformers_utils.config as _vc
        _vc._CONFIG_REGISTRY["nemotron_h"] = NemotronHUltraConfig  # type: ignore[attr-defined]
    except Exception:
        pass
    return NemotronHUltraConfig


def register_model_eager():
    """Register NemotronHForCausalLM as an EAGER (already-imported) model class so vLLM does NOT
    spawn its `python -m vllm.model_executor.models.registry` inspection subprocess.

    On Aurora PVC that inspection subprocess SIGSEGVs (silent crash), even though importing
    `vllm.model_executor.models.nemotron_h` in the main process works fine. By passing the actual
    class object to `ModelRegistry.register_model`, vLLM stores it as a `_RegisteredModel` whose
    `inspect_model_cls()` returns the interfaces directly (in-process) — no subprocess, no crash.
    """
    import sys
    try:
        import importlib
        from vllm import ModelRegistry
        mod = importlib.import_module("vllm.model_executor.models.nemotron_h")
        cls = getattr(mod, "NemotronHForCausalLM")
        ModelRegistry.register_model("NemotronHForCausalLM", cls)
        return True
    except Exception as e:  # non-fatal
        print(f"[nemotron_h_shim] register_model_eager failed: {type(e).__name__}: {e}",
              file=sys.stderr, flush=True)
        return False


NemotronHUltraConfig = _install()
register_model_eager()

