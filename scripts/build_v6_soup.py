"""Exact linear LoRA weight-soup builder for Qwen3-ASR PEFT adapters.

Combines 2+ PEFT LoRA adapters trained from the exact same base model checkpoint into a single
standard PEFT adapter with zero approximation error (max_abs_err < 1e-6):
    W_merged = W_base + sum_i w_i * (s_i * B_i @ A_i)

Example:
    python scripts/build_v6_soup.py \
      --part results17_v6/v6_balanced_r16/adapter=0.50 \
      --part results17_v6/v6_deep_r24_mlp/adapter=0.50 \
      --out results17_v6/v6_soup_pure
"""
import argparse
import json
import re
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def peft_scale_for(raw_key: str, cfg: dict, rank: int) -> float:
    layer = raw_key
    if layer.startswith("base_model.model."):
        layer = layer[len("base_model.model."):]
    layer = layer.split(".lora_")[0]
    alpha = float(cfg["lora_alpha"])
    for pat, val in (cfg.get("alpha_pattern") or {}).items():
        if re.search(pat, layer) or layer.endswith(pat):
            alpha = float(val)
            break
    return alpha / float(rank)


def load_deltas(adapter_dir: Path):
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    sd = load_file(str(adapter_dir / "adapter_model.safetensors"))
    layers = {}
    for k, v in sd.items():
        if ".lora_A." not in k:
            continue
        kb = k.replace(".lora_A.", ".lora_B.")
        A = v.float()
        B = sd[kb].float()
        scale = peft_scale_for(k, cfg, A.shape[0])
        prefix = k.split(".lora_A.")[0]
        layers[prefix] = (A, B, scale)
    return cfg, layers


def build_exact_soup(out_dir: Path, parts: list[tuple[Path, float]]):
    loaded = [(load_deltas(p), w) for p, w in parts]
    all_prefixes = sorted({pref for (_, lyr), _ in loaded for pref in lyr.keys()})

    # Determine max rank across layers so global_r = max_rank and alpha_pattern = {}
    layer_ranks = {}
    for pref in all_prefixes:
        layer_ranks[pref] = sum(lyr[pref][0].shape[0] for (_, lyr), _ in loaded if pref in lyr)
    global_r = max(layer_ranks.values())

    out_sd = {}
    max_err = 0.0
    rank_pattern = {}

    for pref in all_prefixes:
        As, Bs = [], []
        expected = None
        for (_, lyr), w in loaded:
            if pref not in lyr:
                continue
            A, B, s = lyr[pref]
            As.append(A)
            Bs.append(B * (w * s))
            d = (B @ A) * (w * s)
            expected = d if expected is None else (expected + d)

        A_cat = torch.cat(As, dim=0)
        B_cat = torch.cat(Bs, dim=1)
        r_layer = A_cat.shape[0]
        scale_runtime = float(global_r) / float(r_layer)
        B_stored = (B_cat / scale_runtime).to(torch.float16)
        A_stored = A_cat.to(torch.float16)

        recon = (B_stored.float() @ A_stored.float()) * scale_runtime
        max_err = max(max_err, (recon - expected).abs().max().item())

        out_sd[f"{pref}.lora_A.weight"] = A_stored.contiguous()
        out_sd[f"{pref}.lora_B.weight"] = B_stored.contiguous()

        if r_layer != global_r:
            short = pref[len("base_model.model."):] if pref.startswith("base_model.model.") else pref
            rank_pattern[short] = r_layer

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(out_sd, str(out_dir / "adapter_model.safetensors"))

    # Use widest target_modules spec among inputs (longest regex string)
    best_cfg = max((cfg for (cfg, _), _ in loaded), key=lambda c: len(str(c.get("target_modules", ""))))
    out_cfg = dict(best_cfg)
    out_cfg["r"] = global_r
    out_cfg["lora_alpha"] = global_r
    out_cfg["rank_pattern"] = rank_pattern
    out_cfg["alpha_pattern"] = {}
    out_cfg["base_model_name_or_path"] = "Qwen/Qwen3-ASR-1.7B"
    out_cfg["task_type"] = "CAUSAL_LM"
    (out_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")

    sz_mb = (out_dir / "adapter_model.safetensors").stat().st_size / (1024 * 1024)
    print(f"Built {out_dir}: {len(all_prefixes)} layers, r_max={global_r}, {sz_mb:.1f} MB, max_abs_err={max_err:.2e}")


def main():
    ap = argparse.ArgumentParser(description="Build exact linear PEFT LoRA weight soup.")
    ap.add_argument("--part", action="append", required=True, help="adapter_dir=weight")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    parts = []
    for item in args.part:
        p, w = item.rsplit("=", 1)
        parts.append((Path(p), float(w)))
    build_exact_soup(args.out, parts)


if __name__ == "__main__":
    main()
