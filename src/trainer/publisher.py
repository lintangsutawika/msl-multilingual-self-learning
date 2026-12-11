"""Checkpoint publisher: MILES --custom-megatron-post-save-hook-path for the trainer.

MILES calls ``post_save(args, rollout_id, checkpoint_dir, hf_checkpoint_dir)`` on rank 0
after each save (once for the actor, with the HF export dir, and once for the critic,
with ``hf_checkpoint_dir=None``). For the actor it

  1. copies the base model's non-weight files (config, tokenizer, chat template, ...)
     into the HF export, which only holds weights + index, so SGLang can load it;
  2. atomically replaces ``<run>/LATEST`` with {"version": N, "path": ...},
     which the rollout job's weight watcher polls (version 0 = the base model; versions
     keep increasing across trainer restarts);
  3. prunes old HF exports, keeping the newest KEEP_HF (and never the one LATEST names),
     plus every KEEP_HF_EVERY-th version as a rollback point.

For both roles it prunes old Megatron ``iter_*`` dirs, keeping the newest KEEP_CKPT
(an actor + critic save is ~260 GB).

Env:
    HF_BASE_DIR   base HF snapshot to copy non-weight files from (required)
    KEEP_HF       HF exports to keep (default 3)
    KEEP_HF_EVERY also keep every export whose version is a multiple of this (default 20; 0 = off):
                  rollback points to branch a new run from (run 8's last healthy weights,
                  ~step 60, were pruned before its collapse at step 70 was noticed)
    KEEP_CKPT     Megatron checkpoints to keep per role (default 1)
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt")


def _log(msg: str) -> None:
    print(f"[publisher] {msg}", flush=True)


def _copy_base_files(hf: Path) -> None:
    base = Path(os.environ["HF_BASE_DIR"])
    for f in base.iterdir():
        if f.is_file() and not f.name.endswith(WEIGHT_SUFFIXES) and f.name != "model.safetensors.index.json":
            if not (hf / f.name).exists():
                shutil.copy(f.resolve(), hf / f.name)  # snapshot files are symlinks into blobs/


def _publish(run_dir: Path, version: int, hf: Path) -> None:
    tmp = run_dir / "LATEST.tmp"
    tmp.write_text(json.dumps({"version": version, "path": str(hf)}) + "\n")
    os.replace(tmp, run_dir / "LATEST")


def _prune(dirs: list[Path], keep: int, protect: set[Path]) -> None:
    for d in sorted(dirs, key=lambda p: p.stat().st_mtime)[:-keep or None]:
        if d.resolve() not in protect:
            shutil.rmtree(d, ignore_errors=True)
            _log(f"pruned {d}")


def _rollback_points(dirs: list[Path]) -> set[Path]:
    every = int(os.environ.get("KEEP_HF_EVERY", "20"))
    keep = set()
    for d in dirs:
        try:
            version = int(d.name.removeprefix("step_")) + 1  # step_{rollout_id} holds version rollout_id + 1
        except ValueError:
            continue
        if every and version % every == 0:
            keep.add(d.resolve())
    return keep


def _publish_adapter(args, rollout_id: int, adapter: Path) -> None:
    """LoRA without a merged export (no --save-hf): copy the HF PEFT adapter (adapter_config.json +
    adapter_model.*) of <save>/iter_N/adapter to <run>/hf/step_N and publish that; the pool hot-loads it as an
    adapter (src/pool/msl_pool.py load_adapter). The Megatron iter_N dirs (native shards + optimizer) are pruned
    by KEEP_CKPT independently."""
    files = [f for f in adapter.iterdir() if f.name == "adapter_config.json" or f.name.startswith("adapter_model.")]
    if not any(f.name.startswith("adapter_model.") for f in files):
        _log(f"no adapter_model.* in {adapter}; not publishing")
        return
    run_dir = Path(args.save).parent
    hf = run_dir / "hf" / f"step_{rollout_id}"
    tmp = hf.with_name(hf.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for f in files:
        shutil.copy(f, tmp / f.name)
    shutil.rmtree(hf, ignore_errors=True)
    os.replace(tmp, hf)
    try:
        prev = int(json.loads((run_dir / "LATEST").read_text())["version"])
    except Exception:
        prev = 0
    version = max(rollout_id + 1, prev + 1)
    _publish(run_dir, version, hf)
    _log(f"published LoRA adapter v{version} -> {hf}")
    old = [d for d in hf.parent.glob("step_*") if d != hf]
    protect = _rollback_points(old)
    _prune([d for d in old if d.resolve() not in protect], int(os.environ.get("KEEP_HF", "3")) - 1, {hf.resolve()})


def post_save(args, rollout_id: int, checkpoint_dir, hf_checkpoint_dir) -> None:
    ckpt = Path(checkpoint_dir)
    _prune([d for d in ckpt.parent.glob("iter_*") if d != ckpt], int(os.environ.get("KEEP_CKPT", "1")) - 1, set())
    if hf_checkpoint_dir is None:
        adapter = ckpt / "adapter"
        if int(os.environ.get("LORA_RANK", "0") or 0) > 0 and (adapter / "adapter_config.json").exists():
            _publish_adapter(args, rollout_id, adapter)
        return  # critic save (or a LoRA adapter, published above)
    hf = Path(hf_checkpoint_dir)
    if not any(hf.glob("*.safetensors")):
        _log(f"no weights in {hf}; not publishing")
        return
    _copy_base_files(hf)
    run_dir = Path(args.save).parent
    # Versions only increase, also across trainer restarts (a restart counts rollout_id from 0
    # again, and the weight watcher only swaps to a version newer than the served one).
    try:
        prev = int(json.loads((run_dir / "LATEST").read_text())["version"])
    except Exception:
        prev = 0
    version = max(rollout_id + 1, prev + 1)
    _publish(run_dir, version, hf)
    _log(f"published v{version} -> {hf}")
    old = [d for d in hf.parent.glob("step_*") if d != hf]
    protect = _rollback_points(old)
    _prune([d for d in old if d.resolve() not in protect], int(os.environ.get("KEEP_HF", "3")) - 1, {hf.resolve()})
