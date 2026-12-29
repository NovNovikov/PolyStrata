"""Shared filesystem preflight for strata-poly target and optional drafter GGUFs."""
from __future__ import annotations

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
