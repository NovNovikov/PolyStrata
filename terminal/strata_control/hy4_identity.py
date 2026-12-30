"""Lightweight Hy4 run-config identity; shared by the engine resolver, HTTP, probes and calibration."""
from __future__ import annotations

ARCH = "hy4flash"
EXE_PREFIX = "strata-hy4"
REFERENCE = "component:strata-hy4"


def _base(exe) -> str:
    """The program's file name, whichever separator the config was written with (a Windows path read on Linux, or the other way round)."""
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def native_config(cfg: dict | None) -> bool:
    """The config identity for startup/lazy load; the running worker publishes INFO."""
    if not isinstance(cfg, dict):
        return False
    args = cfg.get("args") or []
    model = next((args[i + 1] for i, a in enumerate(args)
                  if a in ("--native", "--model") and i + 1 < len(args)), None)
    if _base(model).endswith(".strata"):
        return False
    if cfg.get("arch") in ("hy4-flash", "hy_v4_flash"):
        return True
    return _base(model).endswith(".gguf") and (
        cfg.get("arch") == ARCH or is_hy4_exe(cfg.get("exe")) or "--vision-shard" in args)


def is_hy4(cfg: dict | None) -> bool:
    """A run config for the Hy4-Flash engine: its arch, or its program."""
    if not isinstance(cfg, dict):
        return False
    if cfg.get("arch") in (ARCH, "hy4-flash", "hy_v4_flash") or native_config(cfg):
        return True
    exe = str(cfg.get("exe") or "")
    return exe == REFERENCE or _base(exe).startswith(EXE_PREFIX)


def is_hy4_exe(exe) -> bool:
    return str(exe or "") == REFERENCE or _base(exe).startswith(EXE_PREFIX)


