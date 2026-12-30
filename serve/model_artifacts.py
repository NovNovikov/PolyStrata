"""Shared filesystem preflight for strata-poly target and optional drafter GGUFs."""
from __future__ import annotations

import os
import re
from pathlib import Path

_SPLIT = re.compile(r"(.*)-(\d{5})-of-(\d{5})\.gguf")


def arg(args, flag):
    """Native CLI takes the last occurrence of a valued option."""
    for i in range(len(args) - 2, -1, -1):
        if args[i] == flag:
            return args[i + 1]
    return None


def draft_enabled(args):
    """Same explicit disable cases as Engine::load, before inspecting any draft file."""
    if "--no-draft" in args or "--dump-layers" in args:
        return False

    def integer(flag, default):
        # The CLI uses atoi. Do not make a preflight accept a nonnumeric batch
        # of its own; its normal option validation diagnoses these.
        try:
            return int(arg(args, flag) or default)
        except (ValueError, TypeError):
            return 0

    return integer("--window", 0) != 1 and min(integer("--prompt-batch", 1024),
                                               integer("--max-context", 8192)) != 1


def mimo_dflash_problem(args: list[str], cfg: dict) -> str | None:
    """Cheap listing/startup checks; the native preflight also checks the actual GGUF descriptors before switch."""
    if "--mimo-dflash" not in args:
        return None

    def last(*flags, default=None):
        for i in range(len(args) - 2, -1, -1):
            if args[i] in flags:
                return args[i + 1]
        return default

    def integer(*flags, default=0):
        value = last(*flags, default=default)
        try:
            return int(value)
        except (ValueError, TypeError):
            raise ValueError(f"{flags[0]} requires an integer") from None

    try:
        if not arg(args, "--mimo-dflash"):
            return "--mimo-dflash needs a GGUF path"
        if "--no-draft" in args or "--draft-model" in args:
            return "--mimo-dflash cannot be combined with --draft-model or --no-draft"
        if "--dump-layers" in args or integer("--window") == 1 or integer("--prompt-batch", default=1024) == 1 or integer("--read-chunk", "--read-chunk-tokens") == 1:
            return "--mimo-dflash needs a decode window and a prompt batch of at least two"
        if "--compact-graphs" in args:
            return "--mimo-dflash supports regular CUDA graphs, not --compact-graphs"
        if last("--kv", default="fp16") != "fp16":
            return "MiMo DFlash needs FP16 target KV (--kv fp16); Q8_0 denotes the drafter weights"
        if cfg.get("vision") or cfg.get("ds4_pictures") or any(o in args for o in ("--vision", "--images", "--lora", "--lora-scaled")):
            return "MiMo DFlash does not support vision, audio or adapters"
        env = cfg.get("env") or {}
        if not isinstance(env, dict):
            return '"env" must be an object'
        tail = str(env.get("STRATA_ROUTE_TAIL_SKIP", os.environ.get("STRATA_ROUTE_TAIL_SKIP", integer("--tail-skip"))))
        if (tail and int(tail)) or float(last("--skip-weight", default=0)) > 0:
            return "--mimo-dflash requires exact target routing (no --tail-skip or --skip-weight)"
        if cfg.get("backend") in ("hip", "sycl", "metal", "cpu"):
            return "--mimo-dflash requires the CUDA backend"
        from serve.replicas import gpu_groups
        gpu = cfg.get("gpu")
        cards = gpu if isinstance(gpu, (list, tuple)) else [x for x in str(gpu).split(",") if x.strip()]
        para = cfg.get("parallel")
        if (integer("--batch", "--slots") or (last("--batch", "--slots") is None and type(para) is int and para > 1)
                or last("--layer-split") or len(cards) > 1 or gpu_groups(cfg)):
            return "--mimo-dflash requires one GPU and serial requests (no split, parallel slots or replicas)"
    except (ValueError, TypeError) as e:
        return f"invalid MiMo DFlash configuration: {e}"
    return None


def split_paths(path: Path, declared_count: int | None = None) -> list[Path]:
    """The first shard plus its siblings, in native loader order."""
    match = _SPLIT.fullmatch(path.name)
    if declared_count is None:
        declared_count = int(match[3]) if match else 1
    if not 1 <= declared_count <= 99999:
        raise ValueError(f"{path.name}: invalid split.count ({declared_count})")
    if declared_count == 1:
        return [path]
    if not match or match[2] != "00001" or int(match[3]) != declared_count:
        raise ValueError(f"{path.name}: expected first shard ending in -00001-of-{declared_count:05d}.gguf")
    return [path.with_name(f"{match[1]}-{i:05d}-of-{declared_count:05d}.gguf")
            for i in range(1, declared_count + 1)]
