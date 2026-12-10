#!/usr/bin/env python3
"""校验结构对齐：官方拓扑（meta）+ 同拓扑缩小版 CPU 前向。

用法（在 learning_notes 根目录）：
  python3 -m models.deepseek-v4.1-flash.reference.verify_structure
或：
  python3 models/deepseek-v4.1-flash/reference/verify_structure.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch


def _load_local():
    """允许直接 python path/to/verify_structure.py 运行。"""
    here = Path(__file__).resolve().parent
    if str(here.parent.parent.parent) not in sys.path:
        sys.path.insert(0, str(here.parent.parent.parent))
    # package name 含点号，用路径加载更稳
    pkg = "models.deepseek_v41_flash_reference"
    if pkg not in sys.modules:
        import types

        pkg_mod = types.ModuleType(pkg)
        pkg_mod.__path__ = [str(here)]  # type: ignore[attr-defined]
        pkg_mod.__package__ = pkg
        sys.modules[pkg] = pkg_mod

    def load(qualname: str, file: str):
        spec = importlib.util.spec_from_file_location(qualname, here / file)
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        mod.__package__ = pkg
        sys.modules[qualname] = mod
        spec.loader.exec_module(mod)
        return mod

    cfg_mod = load(f"{pkg}.config", "config.py")
    load(f"{pkg}.modules", "modules.py")
    load(f"{pkg}.attention", "attention.py")
    model_mod = load(f"{pkg}.model", "model.py")
    return cfg_mod, model_mod


def count_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def expected_modes():
    # 与 HF text_config 一致：ratio=0 → swa；kv_source → full；index_source → reindex；其余 reuse
    modes = []
    kv = {2, 8, 14, 20}
    idx = {2, 8, 14, 20, 24, 28, 32, 36}
    ratios = [0, 0] + [2] * 18 + [1] * 20
    for i, r in enumerate(ratios):
        if r == 0:
            modes.append("swa_only")
        elif i in kv:
            modes.append("full")
        elif i in idx:
            modes.append("reindex")
        else:
            modes.append("reuse")
    return modes


def check_meta(cfg_mod, model_mod) -> None:
    cfg = cfg_mod.official_config()
    assert cfg.num_hidden_layers == 40
    assert cfg.hidden_size == 5120
    assert cfg.n_routed_experts == 384
    assert cfg.num_experts_per_tok == 6
    assert cfg.hc_mult == 4
    assert cfg.sliding_window == 128
    assert cfg.q_lora_rank == 1280
    assert cfg.o_lora_rank == 1024
    assert cfg.num_nextn_predict_layers == 3
    assert list(cfg.kv_source_layer_ids) == [2, 8, 14, 20]
    assert list(cfg.index_source_layer_ids) == [2, 8, 14, 20, 24, 28, 32, 36]
    assert list(cfg.engram_layer_ids) == [1, 14]
    assert cfg.layer_modes() == expected_modes()
    assert cfg.num_encoder_layers == 20

    with torch.device("meta"):
        model = model_mod.DeepseekV41ForCausalLM(cfg)
    n = count_params(model)
    # 不要求精确到官方总参（Engram 表被压缩），但量级应在百 B 参数附近的主干级
    print(f"[meta] layers={cfg.num_hidden_layers} hidden={cfg.hidden_size} experts={cfg.n_routed_experts}")
    print(f"[meta] modes={cfg.layer_modes()}")
    print(f"[meta] n_params(approx, compressed engram)={n}")
    print(f"[meta] nextn={len(model.nextn_layers)} vision_layers={cfg.vision_num_hidden_layers}")
    assert len(model.model.layers) == 40
    assert len(model.nextn_layers) == 3
    assert set(model.model.engrams.keys()) == {"1", "14"}
    print("[meta] structure OK")


def check_cpu_smoke(cfg_mod, model_mod) -> None:
    cfg = cfg_mod.official_config().scaled_for_cpu_smoke()
    assert cfg.layer_modes() == expected_modes()
    model = model_mod.DeepseekV41ForCausalLM(cfg)
    model.eval()
    # T 需能被 encoder m=2 整除
    t = 16
    ids = torch.randint(0, cfg.vocab_size, (1, t))
    # vision：patch=14, downsample=3 → 选 42x42 → 3x3 patches → unshuffle 后 1 token
    pixels = torch.randn(1, 3, 42, 42)
    with torch.no_grad():
        logits, traces = model(ids, pixels=pixels, image_positions=[0], return_nextn=True)
    assert logits.shape == (1, t, cfg.vocab_size)
    assert len(traces) == cfg.num_hidden_layers + 1  # + nextn trace
    modes = [tr["mode"] for tr in traces[:-1]]
    assert modes == expected_modes()
    # CED：decoder 第一层 Full(layer 20) global_source=computed，且 encoder_final 路径走通
    assert traces[20]["mode"] == "full"
    assert traces[20]["is_decoder"] is True
    assert traces[20]["global_source"] == "computed"
    assert traces[2]["mode"] == "full" and traces[2]["is_decoder"] is False
    assert traces[24]["mode"] == "reindex" and traces[24]["index_action"] == "fresh_topk"
    assert traces[25]["mode"] == "reuse" and traces[25]["index_action"] == "reuse_topk"
    assert traces[1]["engram"] is True and traces[14]["engram"] is True
    print(f"[smoke] logits={tuple(logits.shape)} params={count_params(model)}")
    print(f"[smoke] modes={modes}")
    print(
        f"[smoke] L2={traces[2]['mode']}/{traces[2]['global_source']} "
        f"L20={traces[20]['mode']}/{traces[20]['global_source']} "
        f"L24={traces[24]['mode']}/{traces[24]['index_action']}"
    )
    print("[smoke] forward OK")


def main() -> None:
    cfg_mod, model_mod = _load_local()
    check_meta(cfg_mod, model_mod)
    check_cpu_smoke(cfg_mod, model_mod)
    print("self-check OK")


if __name__ == "__main__":
    main()
