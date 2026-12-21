"""Launch the Qwen 4 LoRA server with a mode-specific temporary config."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def mode_name(value):
    modes = {"": "dflash2", "1": "none", "2": "mtp", "3": "dflash2",
             "none": "none", "mtp": "mtp", "dflash": "dflash2", "dflash2": "dflash2"}
    try:
        return modes[value.strip().lower()]
    except KeyError:
        raise ValueError("Select 1 (none), 2 (MTP), or 3 (DFlash 2).") from None


def draft_args(args, mode, pack=None):
    if mode == "mtp":
        return list(args)
    # Remove options with values from the original MTP configuration.
    valued = {"--spec", "--spec-min-p", "--mtp", "--draft", "--draft-model", "--draft-tap",
              "--draft-fallback", "--mtp-draft-vocab", "--pipeline-windows"}
    result = []
    i = 0
    while i < len(args):
        if args[i] in valued:
            if i + 1 >= len(args) or args[i + 1].startswith("--"):
                raise ValueError(f"Missing value for {args[i]}")
            i += 2
        else:
            result.append(args[i])
            i += 1
    if mode == "none":
        return result + ["--spec", "0"]
    if mode != "dflash2" or pack is None:
        raise ValueError("DFlash 2 requires a draft pack.")
    if "--prefill-head-alias" in result:
        result.remove("--prefill-head-alias")
    return result + ["--draft", "dflash2", "--draft-model", str(pack), "--draft-tap", "block-input",
                     "--draft-fallback", "none", "--spec", "6", "--pipeline-windows", "0"]


def is_dflash_pack(path):
    try:
        with path.open("rb") as f:
            return f.read(4) == b"DF2P"
    except OSError:
        return False


def main():
    mode = mode_name(os.environ.get("QWEN4_DRAFT_MODE", ""))
    config = Path(os.environ.get("POLYSTRATA_CONFIG", ROOT / "strata-qwen4-atomic-q6.json")).resolve()
    cfg = json.loads(config.read_text(encoding="utf-8-sig"))
    pack = None
    if mode == "dflash2":
        model_pack = Path(cfg["args"][cfg["args"].index("--pack") + 1])
        default_pack = model_pack.parent / "qwen4-35b-a3b-dflash2.q4_0.pack"
        pack = Path(os.environ.get("QWEN4_DFLASH2_PACK", str(default_pack))).expanduser().resolve()
        if not is_dflash_pack(pack):
            print(f"DFlash 2 pack missing or not DF2P: {pack}", file=sys.stderr)
            try:
                entered = input("Enter the Qwen 4 DF2P pack path (Enter to cancel): ").strip().strip('"')
            except EOFError:
                entered = ""
            if not entered:
                return 1
            pack = Path(entered).expanduser().resolve()
            if not is_dflash_pack(pack):
                raise ValueError(f"Not a DF2P pack: {pack}")
    cfg["args"] = draft_args(cfg["args"], mode, pack)
    env = os.environ.copy()
    if mode == "dflash2":
        env["STRATA_DF2_HEAD"] = "native"
    else:
        env.pop("STRATA_DF2_HEAD", None)
    command = [sys.executable, str(ROOT / "serve/server.py"), "--engine", "strata"]
    if env.get("QWEN4_DISK_CACHE", "1") == "1":
        suffix = {"mtp": "", "none": "-none", "dflash2": "-dflash2"}[mode]
        cache_root = Path(os.environ.get("QWEN4_CACHE_ROOT", ROOT / "polystrata-kv-cache"))
        command += ["--slot-save-path", str(cache_root / ("qwen4-atomic-q6-lora" + suffix)),
                    "--slot-save-auto", "--slot-save-max-mb", "10000"]
    # Keep the temporary config beside the original so relative paths retain their meaning.
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".json", prefix=".qwen4-launch-",
                                         dir=config.parent, delete=False) as f:
            tmp = Path(f.name)
            json.dump(cfg, f, ensure_ascii=False)
        command += ["--config", str(tmp), "--port", "8080", "--open"]
        print(f"Qwen 4 draft mode: {mode}", flush=True)
        return subprocess.call(command, cwd=ROOT, env=env)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError) as exc:
        print(f"Qwen 4 launcher: {exc}", file=sys.stderr)
        sys.exit(1)
