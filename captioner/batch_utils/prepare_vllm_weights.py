#!/usr/bin/env python3
"""Offline weight preparation for Flora vLLM batch inference.

Performs two one-time, idempotent conversions (preserving Qwen3.5 Gated DeltaNet
A_log and dt_bias parameters in strict FP32):
  1. TempSeg (Qwen3.5-9B + 496 FP32 LoRA tensors) -> merged BF16 + 48 FP32 GDN (~17.53 GiB)
  2. Captioner (Qwen3.5-27B 109.5 GB FP32 shards)  -> BF16 + 96 FP32 GDN (~50.96 GiB),
     stripping 256 empty `_extra_state` keys and fixing `text_config.output_hidden_states=False`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

BATCH_UTILS_DIR = Path(__file__).resolve().parent
VENDOR_DIR = BATCH_UTILS_DIR / "vendor"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))


def is_gdn_fp32_key(name: str) -> bool:
    return name.endswith(".A_log") or name.endswith(".dt_bias") or name in ("A_log", "dt_bias")


def _copy_if_exists(src_dirs: tuple[Path, ...], dst_dir: Path) -> None:
    asset_names = (
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "added_tokens.json",
        "special_tokens_map.json",
        "processor_config.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "chat_template.jinja",
        "generation_config.json",
    )
    for src_dir in src_dirs:
        for fn in asset_names:
            src = src_dir / fn
            if src.is_file():
                dst = dst_dir / fn
                if dst.exists():
                    dst.unlink()
                shutil.copyfile(src, dst)


def _patch_config(cfg_path: Path) -> None:
    cfg = json.loads(cfg_path.read_text())
    cfg["dtype"] = "bfloat16"
    cfg.pop("torch_dtype", None)
    if "text_config" in cfg:
        cfg["text_config"]["dtype"] = "bfloat16"
        cfg["text_config"]["output_hidden_states"] = False
        cfg["text_config"]["mamba_ssm_dtype"] = "float32"
        cfg["text_config"].pop("torch_dtype", None)
    if "vision_config" in cfg:
        cfg["vision_config"]["dtype"] = "bfloat16"
        cfg["vision_config"]["output_hidden_states"] = False
        cfg["vision_config"].pop("torch_dtype", None)
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")


def export_tempseg_merged(model_cache: Path, out_root: Path, local_files_only: bool) -> Path:
    out_dir = out_root / "tempseg_merged_bf16"
    if (out_dir / "model.safetensors.index.json").is_file() or (out_dir / "model.safetensors").is_file():
        print(f"[TempSeg] Already exported at {out_dir}, skipping.", flush=True)
        return out_dir

    t0 = time.monotonic()
    models_json = json.loads((BATCH_UTILS_DIR / "models.json").read_text())
    from huggingface_hub import snapshot_download

    base_dir = Path(
        snapshot_download(
            models_json["tempseg_base"]["repo"],
            revision=models_json["tempseg_base"]["revision"],
            allow_patterns=["*.safetensors", "*.json", "*.jinja"],
            local_files_only=local_files_only,
            token=os.environ.get("HF_TOKEN"),
        )
    )
    export_dir = model_cache / "tempseg"
    if not (export_dir / "adapter_model.safetensors").is_file():
        snapshot_download(
            models_json["tempseg"]["repo"],
            revision=models_json["tempseg"]["revision"],
            local_dir=str(export_dir),
            local_files_only=local_files_only,
            token=os.environ.get("HF_TOKEN"),
        )

    from peft import PeftConfig, get_peft_model, set_peft_model_state_dict
    from production_gdn_fix import _keep_native_gdn_fp32
    from transformers import AutoModelForImageTextToText
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5PreTrainedModel

    print("[TempSeg] Loading Qwen3.5-9B + 496 FP32 LoRA tensors...", flush=True)
    _keep_native_gdn_fp32(Qwen3_5PreTrainedModel)
    base_model = AutoModelForImageTextToText.from_pretrained(
        str(base_dir), local_files_only=True, dtype=torch.bfloat16, device_map="cpu"
    )
    adapter_state = load_file(str(export_dir / "adapter_model.safetensors"), device="cpu")
    assert len(adapter_state) == 496 and sum(v.numel() for v in adapter_state.values()) == 86556672

    peft_model = get_peft_model(
        base_model,
        PeftConfig.from_pretrained(str(export_dir), local_files_only=True),
        adapter_name="candidate",
        autocast_adapter_dtype=True,
    )
    set_peft_model_state_dict(peft_model, adapter_state, adapter_name="candidate")
    print(f"[TempSeg] Merging LoRA into BF16 base ({time.monotonic() - t0:.1f}s)...", flush=True)
    merged = peft_model.merge_and_unload()

    dtype_counts = Counter()
    gdn_fp32 = 0
    for name, p in merged.named_parameters():
        if is_gdn_fp32_key(name):
            assert p.dtype == torch.float32, f"GDN param {name} lost FP32: {p.dtype}"
            gdn_fp32 += 1
        elif p.dtype != torch.bfloat16:
            p.data = p.data.to(torch.bfloat16)
        dtype_counts[str(p.dtype)] += 1
    assert gdn_fp32 == 48, f"Expected 48 FP32 GDN tensors on 9B, found {gdn_fp32}"
    print(f"[TempSeg] Verified dtypes={dict(dtype_counts)} gdn_fp32={gdn_fp32}", flush=True)

    tmp_out = out_root / "tempseg_merged_bf16.tmp"
    if tmp_out.exists():
        shutil.rmtree(tmp_out)
    tmp_out.mkdir(parents=True)
    merged.save_pretrained(str(tmp_out), safe_serialization=True, max_shard_size="5GB")
    _copy_if_exists((base_dir, export_dir), tmp_out)
    _patch_config(tmp_out / "config.json")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp_out.rename(out_dir)
    del merged, peft_model, base_model, adapter_state
    print(f"[TempSeg] Exported -> {out_dir} in {time.monotonic() - t0:.1f}s", flush=True)
    return out_dir


def export_captioner_bf16(model_cache: Path, out_root: Path, local_files_only: bool) -> Path:
    out_dir = out_root / "captioner_bf16"
    if (out_dir / "model.safetensors.index.json").is_file():
        print(f"[Captioner] Already exported at {out_dir}, skipping.", flush=True)
        return out_dir

    t0 = time.monotonic()
    models_json = json.loads((BATCH_UTILS_DIR / "models.json").read_text())
    src_dir = model_cache / "captioner"
    if not (src_dir / "model.safetensors.index.json").is_file():
        from huggingface_hub import snapshot_download

        snapshot_download(
            models_json["captioner"]["repo"],
            revision=models_json["captioner"]["revision"],
            local_dir=str(src_dir),
            local_files_only=local_files_only,
            token=os.environ.get("HF_TOKEN"),
        )

    index = json.loads((src_dir / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    print(f"[Captioner] Converting {len(shards)} FP32 shards -> BF16 (+FP32 GDN)...", flush=True)

    tmp_out = out_root / "captioner_bf16.tmp"
    if tmp_out.exists():
        shutil.rmtree(tmp_out)
    tmp_out.mkdir(parents=True)

    new_weight_map = {}
    total_bytes = 0
    dtype_counts = Counter()
    dropped_extra = 0
    gdn_fp32 = 0

    for idx_s, shard_name in enumerate(shards, 1):
        sd = load_file(str(src_dir / shard_name), device="cpu")
        out_sd = {}
        for k, v in sd.items():
            if "_extra_state" in k:
                dropped_extra += 1
                continue
            if is_gdn_fp32_key(k):
                t = v.to(torch.float32).contiguous()
                gdn_fp32 += 1
            elif v.is_floating_point():
                t = v.to(torch.bfloat16).contiguous()
            else:
                t = v.contiguous()
            out_sd[k] = t
            new_weight_map[k] = shard_name
            total_bytes += t.numel() * t.element_size()
            dtype_counts[str(t.dtype)] += 1
        save_file(out_sd, str(tmp_out / shard_name), metadata={"format": "pt"})
        del sd, out_sd
        if idx_s % 5 == 0 or idx_s == len(shards):
            print(f"  shard {idx_s}/{len(shards)} done ({time.monotonic() - t0:.1f}s)", flush=True)

    assert gdn_fp32 == 96, f"Expected 96 FP32 GDN tensors on 27B, found {gdn_fp32}"
    (tmp_out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": new_weight_map}, indent=2) + "\n"
    )
    _copy_if_exists((src_dir,), tmp_out)
    dst_cfg = tmp_out / "config.json"
    shutil.copyfile(src_dir / "config.json", dst_cfg)
    _patch_config(dst_cfg)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp_out.rename(out_dir)
    print(
        f"[Captioner] Exported -> {out_dir} in {time.monotonic() - t0:.1f}s: "
        f"{total_bytes / 1024**3:.2f} GiB dtypes={dict(dtype_counts)} gdn_fp32={gdn_fp32} dropped_extra={dropped_extra}",
        flush=True,
    )
    return out_dir


def main() -> None:
    default_cache = Path(os.environ.get("FLORA_MODEL_CACHE", Path.home() / ".cache" / "flora" / "models"))
    p = argparse.ArgumentParser(description="Prepare merged BF16 (+FP32 GDN) Flora checkpoints for vLLM.")
    p.add_argument("--model-cache", type=Path, default=default_cache, help="Directory holding downloaded tempseg/ and captioner/ snapshots.")
    p.add_argument("--output-dir", type=Path, default=default_cache / "vllm_bf16", help="Destination directory for exported vLLM checkpoints.")
    p.add_argument("--local-files-only", action="store_true", help="Do not hit Hugging Face Hub; require local cache.")
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    export_tempseg_merged(args.model_cache, args.output_dir, args.local_files_only)
    export_captioner_bf16(args.model_cache, args.output_dir, args.local_files_only)
    print("ALL VLLM WEIGHTS READY!", flush=True)


if __name__ == "__main__":
    main()
