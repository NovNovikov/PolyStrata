"""The Hy4-Flash engine as serve sees it: another engine program (`strata-hy4`) behind the same `--serve` line protocol, with its own short list of arguments.

Everything serve adds to a Flash-Next start (the drafter's flags, the card-fit rules, `--vram-reserve-mib`, `--resident-budget-gib`, `--pool-workers`, `--batch`, the expert profile,
the saved tuning) is a flag of the Strata engine that strata-hy4 does not have, and it refuses a flag it does not know.  So for this engine `engine_args` returns the config's own
arguments plus the few it owns, and every step that would rewrite them is skipped by one test, `is_hy4(cfg)`: a config of any other engine takes exactly the path it took before.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from strata_control.hy4_identity import ARCH, EXE_PREFIX, REFERENCE, _base, is_hy4, is_hy4_exe, native_config
#: official model-card sampling & auto-BOS contract (add_bos_token=False prevents shifting Engram n-gram hashes)
SAMPLING_DEFAULTS = {"temperature": 0.9, "top_p": 1.0, "top_k": -1}
ADD_BOS_TOKEN = False
#: the ids that end a reply besides the tokenizer's eos: <hy_end:6124c78e> / <hy_end:opensource> 120025 and <hy_EOT> 120008
END_TEXTS = ("<｜hy_end:6124c78e｜>", "<｜hy_end:opensource｜>", "<｜hy_EOT｜>")
END_IDS = frozenset({120025, 120008})
#: what the engine refuses to do for a request, with the reason a client reads (400 before anything is sent)
REFUSED = {"logprobs": "logprobs: not supported by the Hy4-Flash engine",
           "logit_bias": "logit_bias: not supported by the Hy4-Flash engine"}


def is_hy4_model_path(path) -> bool:
    """True when a model path names a Tencent Hy4-Flash `.strata` file (even if the run config's arch/exe was miswritten)."""
    name = _base(path)
    return name.startswith("hy4-flash") and name.endswith(".strata")


NO_DRAFTER_NOTE = "Hy4-Flash: this engine has no drafter (DFly2) yet, so it starts without it"
NO_IMAGES_NOTE = "Hy4-Flash: this engine does not read images yet, so it starts without the image reader"
NO_IMAGES_REPLY = ("this Hy4-Flash engine does not read images yet; send the text of the picture, or update Strata (an engine that reads images says images=1 at its start)")
_PROBES: dict = {}


def wants_drafter(cfg: dict) -> bool:
    """The drafter (DFly2) is on unless the person said off: the family's default is on (hy4_family.DEFAULT_DRAFTER, owner 2026-11-19); `mtp` / `dflash2` / `auto` are Qwen's
    words and mean "the default" here."""
    from strata_control import hy4_family
    choice = str(cfg.get("drafting") or hy4_family.DEFAULT_DRAFTER).lower()
    return choice != "off"


def parse_info(text: str) -> dict:
    """The key=value facts of `strata-hy4 --info`'s line (arch=hy4flash drafter=dfly2 images=1 ...); {} when there is none."""
    for line in str(text or "").splitlines():
        if line.startswith("arch="):
            return dict(p.split("=", 1) for p in line.split() if "=" in p)
    return {}


def probe(exe: str | None, args: list, cfg: dict | None = None, timeout: float = 30.0) -> dict | None:
    """What the engine program says it can do: `exe --info <model file>` (no graphics card, no model load: it reads Section 0).  None when it cannot be asked (not a file, an
    older program with no --info, a failure): the caller then assumes the plain engine, with neither drafter nor images.  Asked once per program file and model."""
    import subprocess
    model = next((args[i + 1] for i, a in enumerate(args) if a in ("--native", "--model") and i + 1 < len(args)), None)
    if not exe or not model or not Path(str(exe)).is_file():
        return None
    try:
        st = Path(str(exe)).stat()
        key = (str(exe), st.st_mtime_ns, st.st_size, str(model))
    except OSError:
        return None
    if key in _PROBES:
        return _PROBES[key]
    from strata_control.childenv import quiet_crash_env
    env = quiet_crash_env(dict(os.environ))          # no debugger on a user's machine (the same rule every program of ours is started with)
    dirs = [d for d in ((cfg or {}).get("lib_dirs") or []) if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else ("DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH")
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    try:
        done = subprocess.run([str(exe), "--info", str(model)], capture_output=True, text=True, errors="replace", timeout=timeout, env=env, cwd=str(Path(str(exe)).parent))
        info = parse_info(done.stdout) if done.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        info = None
    _PROBES[key] = info or None
    return _PROBES[key]


def drafter_args(cfg: dict, info: dict | None = None) -> list[str]:
    """`--draft dfly2.1` or `--draft dfly2` when the drafter is wanted AND the engine says it has one (`--info`: drafter=dfly2|dfly2.1);
    explicit `--draft off` when drafting is explicitly disabled on a drafter-capable engine so an engine defaulting to drafting ON stays off."""
    drafter = (info or {}).get("drafter")
    if drafter not in ("dfly2", "dfly2.1"):
        return []
    if not wants_drafter(cfg):
        return ["--draft", "off"]
    return ["--draft", drafter]


def _effective_backend(cfg: dict, exe: str | None = None) -> str:
    backend = str(cfg.get("backend") or "").strip().lower()
    if backend in ("cuda", "hip", "sycl", "metal"):
        return backend
    target = exe or cfg.get("exe")
    if target:
        base = _base(target)
        if "sycl" in base:
            return "sycl"
        if "metal" in base:
            return "metal"
        from serve.server_parts.engines import engine_has_text
        if engine_has_text(str(target), b"backend=hip") is True:
            return "hip"
        if engine_has_text(str(target), b"strata-hy4-sycl") is True:
            return "sycl"
        if engine_has_text(str(target), b"STRATA_METAL_ARENA_GB") is True:
            return "metal"
        if engine_has_text(str(target), b"HY4_FLASH_EXPERT_HOST mode=") is True:
            return "cuda"
    return backend


def pool_workers_env(cfg: dict, args: list[str] | None = None, exe: str | None = None) -> dict[str, str]:
    """F11: Translate `--pool-workers N` (or `threads`) into the exact env var read by each Hy4 backend:
    - AMD HIP (`hy4_graph.hip.h:2214`): `HY4_CPU_THREADS` (NEVER `--threads`, which crashes `hy4_main.hip.cpp`!)
    - NVIDIA CUDA GGUF (`forward.cu:3681`): `STRATA_HY4_FLASH_CPU_WORKERS`
    - NVIDIA CUDA legacy `.strata` (`hy4_graph.hip.h:2214`): `HY4_CPU_THREADS`
    - Intel SYCL (`sy_main.cpp:277`) / Apple Metal: `{}` (SYCL uses `--threads N` CLI flag)."""
    from strata_control import user_args
    src_args = list(args) if args is not None else list(cfg.get("args") or [])
    if args is None:
        mine = user_args.capture(cfg)
        if mine:
            src_args = user_args.merge(src_args, mine)
    pw_val: str | None = None
    for flag in ("--pool-workers", "--threads"):
        for i in range(len(src_args) - 2, -1, -1):
            if src_args[i] == flag and str(src_args[i + 1]).isdigit() and int(src_args[i + 1]) > 0:
                pw_val = str(int(src_args[i + 1]))
                break
        if pw_val is not None:
            break
    if pw_val is None:
        t = cfg.get("threads")
        if isinstance(t, int) and not isinstance(t, bool) and t > 0:
            pw_val = str(t)
    if pw_val is None:
        return {}
    backend = _effective_backend(cfg, exe)
    is_gguf_cfg = cfg.get("arch") == "hy4-flash"
    if backend == "hip":
        return {"HY4_CPU_THREADS": pw_val}
    if backend == "cuda" or (is_gguf_cfg and backend == ""):
        return {"STRATA_HY4_FLASH_CPU_WORKERS": pw_val} if is_gguf_cfg else {"HY4_CPU_THREADS": pw_val}
    return {}


def with_pool_workers_env(cfg: dict, env: dict[str, str], exe: str | None = None) -> dict[str, str]:
    """Populate `env` with backend-exact Hy4 CPU worker env var from `--pool-workers` unless already explicitly set."""
    for k, v in pool_workers_env(cfg, exe=exe).items():
        env.setdefault(k, v)
    return env


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """The arguments of a Hy4-Flash start: the config's (setup wrote --native, --engram, --vision, --max-context, ...), the options the person set by hand over them, `--gpus`
    for multi-GPU expert parallelism (Main first, Helpers after, matching child_env's Helper..Main visibility order), the drafter (on by default, when the engine has it) and
    nothing else.  What the engine says it cannot do (`--info`) is left out with one line: no drafter yet, no image reader yet: a start never fails because of them."""
    from serve.server_parts.engines import engine_has_text, gpu_list
    from strata_control import user_args
    args = list(cfg["args"])
    mine = user_args.capture(cfg)
    if mine:
        args = user_args.merge(args, mine)
    # Auto-wire --engram <ngram_path> across all 4 backends (CUDA, HIP, SYCL, Metal) when a separate Engram GGUF is present
    engram = resolve_engram_arg(cfg, args)
    if engram:
        args += ["--engram", engram]
    is_gguf_cfg = cfg.get("arch") == "hy4-flash"
    eff_exe = exe or cfg.get("exe")
    backend = _effective_backend(cfg, eff_exe)
    # #6497 / F11: Route `--pool-workers N` per backend so AMD HIP never crashes with `ERR unknown flag --threads`
    # and NVIDIA CUDA actually honors the cap via `STRATA_HY4_FLASH_CPU_WORKERS` (SYCL accepts `--threads N`).
    if "--pool-workers" in args or (backend == "hip" and "--threads" in args):
        pw_val = None
        out_args: list[str] = []
        i = 0
        while i < len(args):
            tok = args[i]
            if tok == "--pool-workers" or (backend == "hip" and tok == "--threads"):
                if i + 1 < len(args) and not str(args[i + 1]).startswith("--"):
                    cand = str(args[i + 1]).strip()
                    if cand.isdigit() and int(cand) > 0:
                        pw_val = str(int(cand))
                    i += 2
                else:
                    i += 1
            else:
                out_args.append(args[i])
                i += 1
        args = out_args
        if pw_val:
            if backend == "hip":
                cfg.setdefault("env", {}).setdefault("HY4_CPU_THREADS", pw_val)
            elif backend == "cuda" or (is_gguf_cfg and backend == ""):
                env_key = "STRATA_HY4_FLASH_CPU_WORKERS" if is_gguf_cfg else "HY4_CPU_THREADS"
                cfg.setdefault("env", {}).setdefault(env_key, pw_val)
            elif backend == "metal":
                pass
            elif backend == "sycl":
                if "--threads" not in args:
                    args += ["--threads", pw_val]
            else:
                # Unknown backend (legacy `.strata` test configs without `backend`): check binary capability if readable.
                has_threads = engine_has_text(str(eff_exe), b"--threads") if eff_exe else None
                if has_threads is False:
                    cfg.setdefault("env", {}).setdefault("HY4_CPU_THREADS", pw_val)
                elif "--threads" not in args:
                    args += ["--threads", pw_val]
    if is_gguf_cfg and backend in ("cuda", "metal"):
        # Direct GGUF CUDA/Metal strata-hy4 runs carry their own flags (--native, --engram, --pack, --context,
        # --expert-vram, --vision-shard, --draft-model, --hy4-peer-device, --session-cache-dir); honor --parallel,
        # explicit drafting=off (F13), and strip Flash-Next flags.
        par = cfg.get("parallel")
        if isinstance(par, int) and not isinstance(par, bool) and par > 1 and "--parallel" not in args:
            args += ["--parallel", str(par)]
        if str(cfg.get("drafting") or "").strip().lower() == "off" and "--draft" not in args and "--mtp" not in args:
            args += ["--draft", "off"]
        args = [a for a in args if a != "--prompt-cache-spread"]
        args = session_cache_args(args, cfg, eff_exe, backend, announce=announce)
        return finalize_hy4_args(cfg,args,eff_exe)
    if is_gguf_cfg:
        par = cfg.get("parallel")
        if isinstance(par, int) and not isinstance(par, bool) and par > 1 and "--parallel" not in args:
            args += ["--parallel", str(par)]
        if str(cfg.get("drafting") or "").strip().lower() == "off" and "--draft" not in args and "--mtp" not in args:
            args += ["--draft", "off"]
    # child_env exposes Helper..Main in CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES / ZE_AFFINITY_MASK for
    # legacy `.strata` (`arch="hy4flash"`, Main = N-1), whereas `arch="hy4-flash"` uses Main-first order (Main = 0).
    # strata-hy4 --gpus <csv> takes primary_gpu FIRST and peer_devs after.
    n_gpus = len(gpu_list(cfg))
    if n_gpus >= 2 and "--gpus" not in args:
        if is_gguf_cfg:
            local_order = [str(i) for i in range(n_gpus)]
        else:
            local_order = [str(n_gpus - 1)] + [str(i) for i in range(n_gpus - 1)]
        args += ["--gpus", ",".join(local_order)]
    if n_gpus >= 2 and "--layer-split" not in args and cfg.get("layer_split"):
        args += ["--layer-split", str(cfg["layer_split"])]
    if "--session-reuse" not in args:            # the engine keeps the longest common prefix of a conversation: on unless the config says 0
        args += ["--session-reuse", "1"]
    if is_gguf_cfg and backend in ("hip", "sycl"):
        # Defense-in-depth (#95 P1-7): translate or strip CUDA-only --set flags that HIP / SYCL reject with ERR unknown flag.
        _hip_unsupported = {"--repeat-penalty", "--repeat-last", "--greedy", "--conversation-cache-slots"}
        _sycl_unsupported = {"--temp", "--temperature", "--top-k", "--top-p", "--repeat-penalty", "--repeat-last",
                             "--seed", "--greedy", "--conversation-cache-mib", "--conversation-cache-gib", "--conversation-cache-slots"}
        _val_flags = {"--temp", "--temperature", "--top-k", "--top-p", "--repeat-penalty", "--repeat-last",
                      "--seed", "--conversation-cache-mib", "--conversation-cache-gib", "--conversation-cache-slots",
                      "--conversation-cache-dir", "--session-cache-dir", "--session-cache-max-gib", "--session-cache-slots"}
        cleaned: list[str] = []
        dropped: list[str] = []
        i = 0
        while i < len(args):
            tok = str(args[i])
            has_val = tok in _val_flags and i + 1 < len(args) and not str(args[i + 1]).startswith("--")
            if backend == "hip" and tok == "--temp" and has_val:
                if "--temperature" not in args:
                    cleaned += ["--temperature", str(args[i + 1])]
                i += 2
                continue
            if backend == "hip" and tok == "--conversation-cache-mib" and has_val:
                if "--conversation-cache-gib" not in args:
                    try:
                        gib = max(0.0, float(args[i + 1])) / 1024.0
                        cleaned += ["--conversation-cache-gib", f"{gib:g}"]
                    except ValueError:
                        dropped.append(tok)
                i += 2
                continue
            bad_set = _hip_unsupported if backend == "hip" else _sycl_unsupported
            if tok in bad_set:
                dropped.append(tok)
                i += 2 if has_val else 1
                continue
            cleaned.append(args[i])
            i += 1
        if dropped and announce:
            print(f"[strata] Hy4-Flash ({backend}): ignored unsupported flag(s) {', '.join(dropped)}", flush=True)
        args = cleaned
    wants_images = "--vision" in args or "--vision-shard" in args
    has_draft_flag = "--draft" in args or "--mtp" in args
    want_draft = wants_drafter(cfg)
    info = probe(exe, args, cfg) if (exe and (wants_images or (not has_draft_flag and not is_gguf_cfg))) else None
    if not has_draft_flag and not is_gguf_cfg:
        add = drafter_args(cfg, info)
        args += add
        if want_draft and not add and announce:
            print(f"[strata] {NO_DRAFTER_NOTE}", flush=True)
    images_unsupported = (info is not None and info.get("images") != "1") if is_gguf_cfg else ((info or {}).get("images") != "1")
    if wants_images and images_unsupported:
        for vflag in ("--vision", "--vision-shard"):
            while vflag in args:
                at = args.index(vflag)
                del args[at:at + 2]              # --vision / --vision-shard <Vision shard>
        if "--vision-mode" in args:
            vm_at = args.index("--vision-mode")
            del args[vm_at:vm_at + 2]
        if announce:
            print(f"[strata] {NO_IMAGES_NOTE}", flush=True)
    elif wants_images and "--vision-mode" not in args:
        vmode = str(cfg.get("vision_mode") or "").strip().lower()
        if vmode in ("cpu", "gpu"):
            args += ["--vision-mode", vmode]
    # #11095 / #11110: shape engines do not accept --prompt-cache-spread.
    args = [a for a in args if a != "--prompt-cache-spread"]
    args = session_cache_args(args, cfg, exe or cfg.get("exe"), backend or "cuda", announce=announce)
    return finalize_hy4_args(cfg,args,exe or cfg.get("exe"))

def finalize_hy4_args(cfg,args,exe=None):
    retired={"--resident-experts-full-ram","--dfly-defer-expert-promotion"}
    if any(str(arg).split("=",1)[0] in retired for arg in args):
        raise ValueError("The previous Hy4 experimental cache flags are retired; remove them to use upstream Hy4.")
    validate_control_vector_args(cfg,args)
    result=semantic_args(cfg,args)
    from serve.server_parts.engines import engine_has_text
    if exe and Path(str(exe)).is_file() and Path(str(exe)).suffix.lower() not in (".cmd",".bat",".py"):
        with open(exe,"rb") as f: magic=f.read(4)
        if magic[:2]==b"MZ" or magic==b"\x7fELF":
            for flag in ("--hy4-checkpoint-dir","--cvec"):
                if flag in result and engine_has_text(str(exe),flag.encode()) is not True:
                    raise ValueError(f"Selected Hy4 engine lacks {flag}; rebuild PolyStrata locally or choose its executable with --engine-path")
    return result



def semantic_args(cfg, args):
    cache = cfg.get("hy4_checkpoints")
    if cache is None and "--hy4-checkpoint-dir" not in args:
        return args
    from serve.server_parts.engines import gpu_list
    if _effective_backend(cfg) not in ("","cuda") or not native_config(cfg) or len(gpu_list(cfg))>1:
        raise ValueError("Hy4 semantic checkpoints require a single CUDA GGUF worker")
    if isinstance(cfg.get("parallel"),int) and cfg["parallel"]>1:
        raise ValueError("Hy4 semantic checkpoints require one request slot")
    for i,arg in enumerate(args):
        flag,eq,value=arg.partition("=")
        if flag in ("--parallel","--batch","--slots"):
            if not eq:value=args[i+1] if i+1<len(args) else ""
            if value not in (("1",) if flag=="--parallel" else ("0","1")):
                raise ValueError("Hy4 semantic checkpoints require one request slot")
    if cache is None:
        cache={}  # native user_args selects the directory directly
    if "--mtp" in args or ("--kv-resident" in args and args[args.index("--kv-resident")+1:args.index("--kv-resident")+2]!=["0"]) or "--expert-mask" in args:
        raise ValueError("Hy4 semantic checkpoints do not support MTP, mirrored KV or an expert mask")
    if "--hy4-checkpoint-dir" in args and not cache:
        return args
    if not isinstance(cache, dict) or set(cache) - {"directory", "max_mib", "max_files"}:
        raise ValueError("hy4_checkpoints: expected directory, optional max_mib and max_files")
    directory = cache.get("directory")
    if not isinstance(directory, str) or not directory.strip():
        raise ValueError("hy4_checkpoints.directory must be a nonempty path")
    extra = ["--hy4-checkpoint-dir", directory]
    for field, opt, limit in (("max_mib", "--hy4-checkpoint-mib", 1 << 22),
                              ("max_files", "--hy4-checkpoint-count", 1024)):
        if field in cache:
            val = cache[field]
            if type(val) is not int or not 0 <= val <= limit:
                raise ValueError(f"hy4_checkpoints.{field} must be an integer in 0..{limit}")
            extra += [opt, str(val)]
    return [v for i in range(0,len(extra),2) if extra[i] not in args for v in extra[i:i+2]] + args


def semantic_capable(engine):
    return not getattr(engine,"batch",0) and str((getattr(engine,"info",None) or {}).get("hy4_checkpoints")) == "1"

def semantic_vision_capable(engine):
    info = getattr(engine, "info", None) or {}
    return native(engine) and semantic_capable(engine) and str(info.get("hy4_vision_checkpoints")) == "1"




def validate_control_vector_args(cfg: dict, args: list[str]) -> None:
    flags = {"--cvec", "--cvec-scale", "--cvec-layers"}
    if "--cvec-check" in args:
        raise ValueError("--cvec-check only validates a file; remove it from the server profile")
    if any(arg.partition("=")[0] in flags and "=" in arg for arg in args):
        raise ValueError("control-vector options and values must be separate arguments")
    if not flags.intersection(args):
        return
    if "--cvec" not in args:
        raise ValueError("--cvec-scale and --cvec-layers require --cvec FILE.gguf")
    if cfg.get("backend") not in (None, "", "cuda"):
        raise ValueError("Hy4.1 control vectors require the CUDA GGUF engine")
    # CUDA's native runner validates the actual device flags. The launcher
    # must also refuse a multi-GPU config even if no flags were added.
    from serve.server_parts.engines import gpu_list
    if len(gpu_list(cfg)) > 1:
        raise ValueError("Hy4.1 control vectors require one CUDA GPU per worker")
    if isinstance(cfg.get("parallel"), int) and cfg["parallel"] > 1:
        raise ValueError("Hy4.1 control vectors require one request slot per worker")
    for i, arg in enumerate(args):
        flag, eq, value = arg.partition("=")
        if flag in ("--parallel", "--batch", "--slots"):
            if not eq:
                value = args[i + 1] if i + 1 < len(args) else ""
            if value not in (("1",) if flag == "--parallel" else ("0", "1")):
                raise ValueError("Hy4.1 control vectors require one request slot per worker")


def requested_control_vector(engine) -> bool:
    info = getattr(engine, "info", None) or {}
    if info.get("hy4_control_vector") == 1:
        return True
    # A lazily loaded worker does not have INFO yet.
    spawn = getattr(engine, "spawn", None)
    return bool(spawn and "--cvec" in spawn[1])


def encode_path(path) -> str:
    """A file path as the protocol's `image=` value: it ends at the next space, so a space is %20 and a percent sign %25 (the engine decodes the same two)."""
    return str(path).replace("%", "%25").replace(" ", "%20")


def decode_path(text: str) -> str:
    return str(text).replace("%20", " ").replace("%25", "%")


def write_images(sources, load, normalize, cancel=None, folder=None) -> list[str]:
    """The picture files of one request, in prompt order, for the engine to read: each source (a data: URL, an http(s) URL, a local path) is read by `load`, made one of the
    formats the engine decodes (JPEG, PNG, BMP, GIF: `normalize`, which turns an EXIF-rotated JPEG upright and converts WebP and the rest to PNG) and written under a unique
    per-request name (`<hash>-<nonce>-<idx>.<ext>`) so a cancelled request's `drop_embeddings()` never unlinks a follow-up request's copy of the same picture in multi-turn chat.
    Returns the paths.  A source that cannot be read is a ValueError (a 400 that says so)."""
    import hashlib
    import secrets
    import tempfile
    base = Path(folder) if folder else Path(tempfile.gettempdir()) / "strata-hy4-images"
    base.mkdir(parents=True, exist_ok=True)
    nonce = secrets.token_hex(6)
    out: list[str] = []
    try:
        for idx, src in enumerate(sources):
            if cancel is not None and cancel.is_set():
                raise ValueError("the request was cancelled")
            data = normalize(src if isinstance(src, bytes) else load(src))
            ext = ".png" if data[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg" if data[:3] == b"\xff\xd8\xff" else ".bmp" if data[:2] == b"BM" else ".gif" if data[:3] == b"GIF" else ".img"
            p = base / f"{hashlib.sha256(data).hexdigest()[:24]}-{nonce}-{idx}{ext}"
            p.write_bytes(data)
            out.append(str(p))
    except Exception:
        for p in out:
            Path(p).unlink(missing_ok=True)
        raise
    return out


def native(engine) -> bool:
    """The native GGUF worker and the .strata shape runner can have the same executable name."""
    info = getattr(engine, "info", None) or {}
    return str(info.get("hy4_flash_raw_completion")) == "1" or str(info.get("hy4_native_v")) == "1"


def native_v1(engine) -> bool:
    return str((getattr(engine, "info", None) or {}).get("hy4_native_v")) == "1"


def native_vision_arg(engine, path) -> str:
    path = str(path)
    if str((getattr(engine, "info", None) or {}).get("hy4_vision_bundle_hex")) == "1":
        return "image_bundle_hex=" + path.encode("utf-8").hex()
    if any(c.isspace() or c == "\0" for c in path):
        raise ValueError("this older Hy4.1 engine needs a picture bundle path without spaces; update the engine")
    return path


# One constraint table for direct requests, saved sampling defaults and the
# native wire format. The legacy shape engine keeps its original limits.
NATIVE_SAMPLING = {
    # HTTP name: native field, lowest, highest, old-worker neutral, whole number
    "temperature": ("temperature", 0, 3.4028234663852886e38, None, False),
    "top_p": ("top_p", 0, 1, None, False),
    "top_k": ("top_k", -1, 0x7fffffff, None, True),
    "min_p": ("min_p", 0, 1, 0, False),
    "repetition_penalty": ("penalty_repeat", 0, 3.4028234663852886e38, 1, False),
    "frequency_penalty": ("penalty_freq", -3.4028234663852886e38, 3.4028234663852886e38, 0, False),
    "presence_penalty": ("penalty_present", -3.4028234663852886e38, 3.4028234663852886e38, 0, False),
    "penalty_last_n": ("penalty_last_n", -1, 0x7fffffff, 64, True),
    "seed": ("seed", -1, 0xffffffffffffffff, None, True),
}


def native_sampling_value(key, value):
    import math
    _, lo, hi, _, integer = NATIVE_SAMPLING[key]
    if (type(value) not in (int, float) or not lo <= value <= hi
            or (integer and (value != int(value) or int(value) > hi))
            or (key == "repetition_penalty" and value <= 2 ** -150)):
        raise ValueError(f"{key}: outside the native Hy4.1 numeric range")
    if integer:
        return int(value)
    value = float(value)
    # Do not let a value that rounds to zero trip the strict native parser.
    return 0.0 if math.fabs(value) <= 2 ** -150 else value


def native_keys(engine, req: dict) -> str:
    """Validate native Hy4 options and represent explicit neutral values as well as nondefaults."""
    import time
    from serve.server_parts.http_api import check_request_sampling
    options = dict(req)
    if options.get("penalty_last_n") is None and options.get("repeat_last_n") is not None:
        options["penalty_last_n"] = options["repeat_last_n"]
    try:
        check_request_sampling(options)
    except OverflowError:
        raise ValueError("sampling: outside the native Hy4.1 numeric range") from None
    v1 = native_v1(engine)
    spawn = getattr(engine, "spawn", None)
    args = spawn[1] if spawn else ()
    repeat_configured = "--repeat-penalty" in args
    keys = {}
    for key, (wire, _, _, neutral, _) in NATIVE_SAMPLING.items():
        value = options.get(key)
        if value is None:
            continue
        value = native_sampling_value(key, value)
        if not v1 and neutral is not None:
            if value != neutral or (repeat_configured and key in ("repetition_penalty", "penalty_last_n")):
                raise ValueError(f"{key}: this older Hy4.1 engine does not support this request option; update the engine")
            continue
        if key == "top_k" and value == -1:
            value = 0
        if key == "seed" and value == -1:
            value = time.time_ns() & 0x7fffffffffffffff or 1
        keys[wire] = value
    for key, wire in (("cache_prompt", "cache_prompt"), ("strata_checkpoint", "ckpt")):
        value = options.get(key)
        if value is not None:
            if type(value) is not bool:
                raise ValueError(f"{key}: true or false")
            keys[wire] = int(value)
    raw = req.get("_hy4_flash_raw")
    if raw is not None:
        if not isinstance(raw, tuple) or len(raw) != 2 or not all(type(v) is bool for v in raw):
            raise ValueError("invalid native Hy4.1 raw completion options")
        reuse, ignore = raw
        keys.update(temperature=0, cache_prompt=int(reuse), ignore_eos=int(ignore))
    return "".join(f" {key}={value}" for key, value in keys.items())


def native_normalize(engine, req: dict) -> None:
    """Keep 0/-1 aliases before the model or shared defaults are merged."""
    if native(engine) and req.get("penalty_last_n") is None and req.get("repeat_last_n") is not None:
        req["penalty_last_n"] = req["repeat_last_n"]


def refuse(engine, req: dict) -> None:
    """A request for something this engine cannot do is a 400 with the reason, never a silent difference in the answer."""
    from serve.server_parts.core import top_logprobs
    info = getattr(engine, "info", None) or {}
    if info.get("hy4_control_vector") == 1 and info.get("hy4_control_vector_active") == 1 and req.get("experimental_speed_projection") is False:
        raise ValueError("Hy4.1 control vector is fixed for this worker: restart without --cvec to disable it")
    if (native(engine) or getattr(engine, "hy4_engine", False) is True) and top_logprobs(req) is not None:
        raise ValueError(REFUSED["logprobs"])
    if native(engine):
        if req.get("logit_bias"):
            raise ValueError(REFUSED["logit_bias"])
        native_normalize(engine, req)
        native_keys(engine, req)


def literal_tags(tokenizer) -> list[str]:
    """The texts of Hy4's tagged tokens that are not special (the think and tool-call tags): written inside a message they stay text, as `<think>` does for Qwen."""
    types = getattr(tokenizer, "token_types", None) or []
    toks = getattr(tokenizer, "tokens", None) or []
    return [toks[i] for i, ty in enumerate(types) if ty == 4 and i < len(toks)]


def end_ids(tokenizer) -> set[int]:
    ids = set()
    for text in END_TEXTS:
        got = tokenizer.encode(text, parse_special=True)
        if len(got) == 1:
            ids.add(int(got[0]))
    return ids


def model_path(cfg: dict) -> Path | None:
    args = cfg.get("args") or []
    for key in ("--native", "--model"):
        if key in args and args.index(key) + 1 < len(args):
            return Path(args[args.index(key) + 1])
    return None


# Only this fixed numerical/enum schema may cross the diagnostic log boundary.
# A malformed/older/unrelated worker cannot inject arbitrary request text or a
# pathname through an otherwise unrecognised key, mark, or status.
_CACHE_DIAG_INTS = frozenset("""
request prompt group reused recalc_planned live_tokens live_available live_lcp
live_aligned live_swa_first live_swa_last live_swa_intervals live_best ram_files ram_lcp ram_best
ram_donor_lcp ram_swa_first ram_swa_last ram_swa_intervals ram_park_depth ram_bytes ram_evictions
ram_evicted_now disk_files disk_eligible disk_key_matches disk_deepest
disk_key_depth disk_exact_depth disk_requested_depth disk_restored
disk_attempted disk_rejected disk_last_failed_depth disk_bytes disk_quota_bytes
disk_quota_files disk_evictions disk_evicted_now requested_marks keep_turn
image_common recalc_done prefill_complete live_image_limit ram_image_common ram_donor_image_common
image_count image_rows projection_encoded projection_ram_hits projection_disk_hits projection_retained_spill
projection_duplicates projection_files projection_planned_depth projection_persisted_depth projection_approved_marks vision_capture_bytes_peak
projection_bytes projection_evictions projection_evicted_now disk_identity_unavailable
""".split())
_CACHE_DIAG_TIMES = {"restore_ms", "prefill_ms", "first_output_ms", "vision_prepare_ms", "vision_plan_ms", "vision_commit_ms"}
_CACHE_DIAG_ENUM_KEYS = frozenset("""
policy source live ram ram_park disk disk_plan disk_store disk_failure image restore_error ram_image projection vision_commit
""".split())
_CACHE_DIAG_VALUES = frozenset("""
not_attempted not_measured none live ram disk enabled global_off image_disabled
cache_prompt_off reuse_disabled not_applicable no_live unavailable prefix_mismatch
alignment_or_last_token swa_gap swa_limited usable disabled no_parked not_needed
duplicate quota host_memory allocation parked unconfigured directory_io locked
lock_io scan_io quota_or_io ready unsupported_profile init_failed model_identity_changed
no_files no_shorter_mark identity_or_prefix_mismatch live_or_ram_wins searching
indexer_unavailable invalid_depth cancelled restored rejected not_requested
store_unavailable restore_only invalid_mark transfer_failure live_ram_transfer_failure disk_transfer_failure invalid_geometry_or_store
quota_item_too_large existing temp_open_io download_failed write_io quota_or_trim_io
rename_io saved file_size_mismatch open_io header_io header_mismatch identity_io
identity_mismatch prefix_io payload_io upload_failed checksum_io checksum_mismatch
trailing_bytes not_reached incomplete_swa invalid_or_unreached_depth
matched diverged partial missing image_boundary image_divergence identity_unavailable
projection_prepared projection_isolated projection_unavailable projector_changed projection_cancelled
projection_failed projection_not_prepared vision_plan_failure vision_mark_unavailable
host_capture_unavailable capture_incomplete_or_cancelled captured_pending cancelled_before_commit
primary_mark_unavailable commit_skipped_primary_unavailable commit_finished vision_sidecar_unavailable
""".split())

_CACHE_DIAG_MARK_VALUES = frozenset("""
not_reached saved existing store_unavailable invalid_or_unreached_depth
indexer_unavailable incomplete_swa swa_gap cancelled model_identity_changed
invalid_geometry_or_store quota_item_too_large temp_open_io download_failed
write_io quota_or_trim_io rename_io vision_mark_unavailable host_capture_unavailable
capture_incomplete_or_cancelled captured_pending cancelled_before_commit commit_skipped_primary_unavailable
vision_sidecar_unavailable
""".split())


def cache_diagnostic(line: str):
    """Return sanitized metadata-only fields, or None for malformed framing."""
    if len(line) > 8192:
        return None
    kind, _, payload = line.partition(" ")
    if kind not in ("CKDIAG", "CKSAVE"):
        return None
    fields = {}
    known = _CACHE_DIAG_INTS | _CACHE_DIAG_TIMES | _CACHE_DIAG_ENUM_KEYS | {"marks"}
    for pair in payload.split():
        name, sep, value = pair.partition("=")
        if name not in known:
            continue
        if not sep or name in fields:
            return None
        if name in _CACHE_DIAG_INTS and re.fullmatch(r"-?\d{1,20}", value, re.ASCII):
            fields[name] = value
        elif name in _CACHE_DIAG_TIMES and re.fullmatch(r"-?\d{1,15}(?:\.\d{1,3})?", value, re.ASCII):
            if float(value) < -1:
                return None
            fields[name] = value
        elif name in _CACHE_DIAG_ENUM_KEYS and value in _CACHE_DIAG_VALUES:
            fields[name] = value
        elif name == "marks":
            if value != "none":
                marks = value.split(",")
                depths = set()
                if not 1 <= len(marks) <= 5:
                    return None
                for mark in marks:
                    depth, colon, status = mark.partition(":")
                    if not re.fullmatch(r"\d{1,10}", depth, re.ASCII) or int(depth) <= 0 or int(depth) in depths:
                        return None
                    if kind == "CKSAVE":
                        if not colon or status not in _CACHE_DIAG_MARK_VALUES:
                            return None
                    elif colon:
                        return None
                    depths.add(int(depth))
            fields[name] = value
        else:
            return None
    if "request" not in fields or int(fields["request"]) <= 0:
        return None
    for key in _CACHE_DIAG_INTS & fields.keys():
        if int(fields[key]) < -1:
            return None
    for key in ("keep_turn", "prefill_complete"):
        if key in fields and fields[key] not in ("0", "1"):
            return None
    if kind == "CKDIAG":
        if not {"prompt", "reused", "source", "recalc_planned"} <= fields.keys():
            return None
        prompt, reused, remaining = (int(fields[k]) for k in ("prompt", "reused", "recalc_planned"))
        if not (prompt > 0 and 0 <= reused < prompt and remaining == prompt - reused):
            return None
        if fields["source"] not in (("live", "ram", "disk") if reused else ("none",)):
            return None
    elif not {"recalc_done", "marks"} <= fields.keys() or int(fields["recalc_done"]) < 0:
        return None
    return kind, fields


def resolve_engram_arg(cfg: dict, args: list[str]) -> str | None:
    """Return an `--engram <path>` target to inject for a Hy4.1-Flash GGUF run config when `--engram` is not
    already in `args`: uses `cfg["hy4_engram"]` when set, else auto-discovers a sibling Engram GGUF (such as
    `ngram.gguf` in BF16) beside a single-file trunk (`2.25.gguf`, `2.75.gguf`, `3.0.gguf`, `3.5.gguf`, etc.)."""
    if "--engram" in args:
        return None
    configured = cfg.get("hy4_engram")
    if isinstance(configured, str) and configured.strip():
        return configured.strip()
    mpath = model_path(cfg)
    if mpath is None or mpath.suffix.lower() != ".gguf":
        return None
    try:
        from strata_control import hy4_gguf
        from strata_control.models import SHARD
        m = SHARD.fullmatch(mpath.name)
        if m and int(m.group(3)) >= 2:
            sib2 = mpath.with_name(f"{m.group(1)}-00002-of-{int(m.group(3)):05d}.gguf")
            if sib2.is_file():
                return None
        found = hy4_gguf.find_local_engram(mpath.parent, model_path=mpath, verify=True, raise_on_hy40=True)
        return str(found) if found is not None else None
    except ValueError:
        raise
    except Exception:                                    # noqa: BLE001
        return None



def _session_disabled(val) -> bool:
    return val is not None and str(val).strip().lower() in _SESSION_DISABLED_TOKENS



def resolve_session_cache_dir(cfg: dict, environ=None) -> Path | None:
    """Resolve the default-ON 3-tier NVMe session spill folder (`<data_dir>/sessions/hy4-flash`),
    respecting `cfg["session_cache_dir"]`, `cfg["data_dir"]`, `STRATA_HY4_FLASH_SESSION_DIR`,
    `STRATA_DATA_DIR`, `STRATA_HOME`, and sandbox isolation (`paths.state_base`)."""
    env = os.environ if environ is None else environ
    explicit = cfg.get("session_cache_dir")
    if explicit is not None and str(explicit).strip() != "":
        if _session_disabled(explicit):
            return None
        return Path(str(explicit)).expanduser().resolve()
    env_dir = env.get("STRATA_HY4_FLASH_SESSION_DIR")
    if env_dir is not None and str(env_dir).strip() != "":
        if _session_disabled(env_dir):
            return None
        return Path(str(env_dir)).expanduser().resolve()
    data_dir = cfg.get("data_dir")
    if data_dir and str(data_dir).strip():
        return Path(str(data_dir)).expanduser().resolve() / "sessions" / "hy4-flash"
    for key in ("STRATA_DATA_DIR", "STRATA_HOME"):
        val = env.get(key)
        if val and str(val).strip():
            return Path(str(val)).expanduser().resolve() / "sessions" / "hy4-flash"
    from strata_control import paths
    return paths.state_base(env) / "sessions" / "hy4-flash"



def session_cache_args(args: list[str], cfg: dict, exe: str | None, backend: str, *,
                       announce: bool = True, environ=None) -> list[str]:
    """Wire default-ON 3-tier session cache CLI flags per backend, guarded by `engine_has_text` so
    older binaries lacking the flag never break. Translates `--session-cache-dir` / `--session-cache-max-gib`
    cleanly to HIP's `--conversation-cache-dir` / `--conversation-cache-gib` when needed.
    F8: When explicitly disabled (`off` / `none` / `0` / `false`), ALWAYS pass explicit `off` to AMD HIP
    (as well as CUDA/SYCL/Metal) so `hy4_convcache_3tier.h` never falls back to its default SSD folder."""
    from serve.server_parts.engines import engine_has_text

    has_sess_dir = engine_has_text(exe, b"--session-cache-dir") if exe else None
    has_conv_dir = engine_has_text(exe, b"--conversation-cache-dir") if exe else None
    has_max_gib = engine_has_text(exe, b"--session-cache-max-gib") if exe else None
    has_slots = engine_has_text(exe, b"--session-cache-slots") if exe else None
    has_conv_gib = engine_has_text(exe, b"--conversation-cache-gib") if exe else None

    out: list[str] = []
    dropped: list[str] = []
    explicit_dir_seen = False
    i = 0
    while i < len(args):
        tok = str(args[i])
        has_val = i + 1 < len(args) and not str(args[i + 1]).startswith("--")
        if tok == "--session-cache-dir" and has_val:
            explicit_dir_seen = True
            val = str(args[i + 1])
            norm_val = "off" if _session_disabled(val) else val
            if backend == "hip" and has_sess_dir is not True:
                if has_conv_dir is True:
                    if "--conversation-cache-dir" not in args:
                        out += ["--conversation-cache-dir", norm_val]
                elif has_conv_dir is False:
                    dropped.append(tok)
                    if _session_disabled(val):
                        cfg.setdefault("env", {}).setdefault("STRATA_HY4_FLASH_SESSION_DIR", "off")
                else:
                    out += [tok, norm_val]
            elif has_sess_dir is False:
                dropped.append(tok)
                if _session_disabled(val):
                    cfg.setdefault("env", {}).setdefault("STRATA_HY4_FLASH_SESSION_DIR", "off")
            else:
                out += [tok, norm_val]
            i += 2
            continue
        if tok == "--conversation-cache-dir" and has_val:
            explicit_dir_seen = True
            val = str(args[i + 1])
            if _session_disabled(val):
                if backend == "hip":
                    if has_sess_dir is True:
                        out += ["--session-cache-dir", "off"]
                    elif has_conv_dir is not False:
                        out += ["--conversation-cache-dir", "off"]
                    else:
                        cfg.setdefault("env", {}).setdefault("STRATA_HY4_FLASH_SESSION_DIR", "off")
                elif has_sess_dir is True:
                    out += ["--session-cache-dir", "off"]
            elif has_conv_dir is False:
                if has_sess_dir is True:
                    out += ["--session-cache-dir", val]
                else:
                    dropped.append(tok)
            else:
                out += [tok, val]
            i += 2
            continue
        if tok == "--session-cache-max-gib" and has_val:
            val = str(args[i + 1])
            if backend == "hip" and has_max_gib is not True:
                if has_conv_gib is True and "--conversation-cache-gib" not in args:
                    out += ["--conversation-cache-gib", val]
                elif has_conv_gib is False:
                    dropped.append(tok)
            elif has_max_gib is False:
                dropped.append(tok)
            else:
                out += [tok, val]
            i += 2
            continue
        if tok == "--session-cache-slots" and has_val:
            val = str(args[i + 1])
            if has_slots is False:
                dropped.append(tok)
            else:
                out += [tok, val]
            i += 2
            continue
        out.append(args[i])
        i += 1

    if dropped and announce:
        print(f"[strata] Hy4-Flash ({backend or 'cuda'}): ignored unsupported session cache flag(s) {', '.join(dropped)}",
              flush=True)

    if explicit_dir_seen:
        return out

    sdir = resolve_session_cache_dir(cfg, environ=environ)
    if sdir is None:
        if backend == "hip":
            if has_sess_dir is True:
                out += ["--session-cache-dir", "off"]
            elif has_conv_dir is True:
                out += ["--conversation-cache-dir", "off"]
            cfg.setdefault("env", {}).setdefault("STRATA_HY4_FLASH_SESSION_DIR", "off")
        elif has_sess_dir is True:
            out += ["--session-cache-dir", "off"]
        return out

    if backend == "hip":
        if has_conv_dir is True:
            out += ["--conversation-cache-dir", str(sdir)]
        elif has_sess_dir is True:
            out += ["--session-cache-dir", str(sdir)]
    elif has_sess_dir is True:
        out += ["--session-cache-dir", str(sdir)]
    return out

