"""DeepSeek-V4.1-Flash-1214 (`strata-dsv41`) engine kind adapter for `terminal/serve/`.

Supports direct GGUF loading (`--model`), automatic 3-format Engram resolution (`--engram`: IQ4_NL GGUF default ->
Q8_0 GGUF -> official 1214 MXFP8 safetensors model-00047/00048), DSpark-3 MoE drafter (`--dspark-gguf` / `--dspark`),
and Vision (`--mmproj` + `--vision-mode cpu|gpu`, CPU default on < 22 GB discrete cards, GPU on >= 24 GB / UMA),
and `--parallel N` (1..8 conversations at once: READY ... multi=N, GEN rid=<id>).
"""
from __future__ import annotations

import re
from pathlib import Path

from strata_control import dsv41_family as fam

ARCH = fam.ARCH
EXE_PREFIX = "strata-dsv41"
REFERENCE = f"component:{fam.COMPONENT}"
END_TEXTS = fam.END_TEXTS
MODEL_IDS = (
    "deepseek41",
    "deepseek-v4.1-flash",
    "deepseek-v4.1-flash-1214",
    *(f"deepseek-v4.1-flash-{b.lower()}" for b in fam.BUILDS),
    *(f"deepseek-v4.1-flash-1214-{b.lower()}" for b in fam.BUILDS),
)
READY_WINDOW_S = 1800.0
REFUSED = {
    "logprobs": "logprobs: not supported by the DeepSeek-V4.1-Flash-1214 engine",
    "logit_bias": "logit_bias: not supported by the DeepSeek-V4.1-Flash-1214 engine",
}
NO_IMAGES_REPLY = "this DeepSeek-V4.1-Flash-1214 server was started without --mmproj, so it cannot read images"

_DSV41_MODEL_RE = re.compile(r"(?:deepseek[-_]?v4[._]?1[-_]?flash.*)\.gguf$", re.I)


def _base(exe) -> str:
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_dsv41(cfg: dict | None) -> bool:
    if not isinstance(cfg, dict):
        return False
    arch = str(cfg.get("arch") or "").strip().lower()
    if arch in ("deepseek41", "deepseek4", "deepseek-v4.1-flash"):
        return True
    exe = str(cfg.get("exe") or "")
    return exe == REFERENCE or _base(exe).startswith(EXE_PREFIX)


def is_dsv41_exe(exe) -> bool:
    return _base(exe).startswith(EXE_PREFIX)


def is_dsv41_model_path(path) -> bool:
    name = _base(path)
    if fam.is_companion_path(name):
        return False
    if _DSV41_MODEL_RE.fullmatch(name):
        return True
    if name in fam.SHORT_GSQ_FILENAMES:
        parent = Path(str(path or "")).parent.name.lower()
        return any(tok in parent for tok in ("deepseek", "dsv41", "ds4"))
    return False


def model_path(cfg: dict) -> Path | None:
    args = cfg.get("args") or []
    for key in ("--model", "--pack"):
        if key in args and args.index(key) + 1 < len(args):
            return Path(args[args.index(key) + 1])
    return None


def _strip_flag_pair(args: list[str], *flags: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(args):
        if args[i] in flags:
            i += 2 if (i + 1 < len(args) and not str(args[i + 1]).startswith("--")) else 1
            continue
        out.append(args[i])
        i += 1
    return out


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """Build the clean CLI argument list for `strata-dsv41` from a run config + user overrides."""
    from strata_control import user_args

    args = [str(x) for x in (cfg.get("args") or [])]
    mine = user_args.capture(cfg)
    if mine:
        args = user_args.merge(args, mine)

    mpath = model_path(cfg)

    # Auto-wire --engram if config specifies dsv41_engram or a local Engram sidecar sits beside --model
    if "--engram" not in args:
        eg = cfg.get(fam.ENGRAM_CONFIG_KEY)
        if not eg and mpath is not None:
            found, _fmt = fam.engram_sidecar(mpath)
            eg = str(found) if found else None
        if eg:
            args += ["--engram", str(eg)]

    # DSpark-3 MoE drafter: honor explicit off, else wire dsv41_dspark / auto-discovered dspark.gguf
    if cfg.get("mtp") is False or cfg.get("drafting") == "off":
        args = _strip_flag_pair(args, "--dspark-gguf", "--dspark")
        args += ["--dspark", "off"]
    elif "--dspark-gguf" not in args and "--dspark" not in args:
        ds = cfg.get(fam.DSPARK_CONFIG_KEY)
        if not ds and mpath is not None:
            found_ds = fam.dspark_sidecar(mpath)
            ds = str(found_ds) if found_ds else None
        if ds:
            args += ["--dspark-gguf", str(ds)]

    # --parallel <n>: several requests at once (READY ... multi=<n>): the engine takes 1..8 conversations
    par = cfg.get("parallel")
    if isinstance(par, int) and not isinstance(par, bool) and par > 1 and "--parallel" not in args:
        args += ["--parallel", str(min(par, fam.PARALLEL_MAX))]
    # Vision: honor explicit off, else wire --mmproj + --vision-mode cpu|gpu
    if cfg.get("ui_vision_enabled") is False:
        args = _strip_flag_pair(args, "--mmproj", "--vision-mode", "--vision")
        args = [a for a in args if a not in ("--vision-resident", "--vision-lazy")]
        args += ["--vision", "off"]
    else:
        mm = cfg.get(fam.VISION_CONFIG_KEY)
        if mm and "--mmproj" not in args:
            args += ["--mmproj", str(mm)]
        elif "--mmproj" not in args and mpath is not None:
            found_mm = fam.mmproj_sidecar(mpath)
            if found_mm:
                args += ["--mmproj", str(found_mm)]
        vdev = cfg.get(fam.VISION_DEVICE_KEY)
        if vdev in ("cpu", "gpu") and "--mmproj" in args and "--vision-mode" not in args:
            args += ["--vision-mode", vdev]

    # #11095 / #11110: strata-dsv41 rejects --prompt-cache-spread as an unknown option; strip it from saved configs too.
    args = [a for a in args if a != "--prompt-cache-spread"]

    block=cfg.get("dsv41_checkpoints")
    if block is not None:
        if not isinstance(block,dict) or set(block)-{"directory","max_mib","max_files"}:
            raise ValueError("dsv41_checkpoints: expected directory, optional max_mib and max_files")
        directory=block.get("directory")
        if not isinstance(directory,str) or not directory.strip() or "\0" in directory:
            raise ValueError("dsv41_checkpoints.directory must be a nonempty path")
        extra=["--dsv41-checkpoint-dir",directory]
        for field,opt,maximum in (("max_mib","--dsv41-checkpoint-mib",1<<22),("max_files","--dsv41-checkpoint-count",1024)):
            if field in block:
                val=block[field]
                if type(val) is not int or not 1<=val<=maximum:raise ValueError(f"dsv41_checkpoints.{field}: expected 1..{maximum}")
                extra += [opt,str(val)]
        args=[x for i in range(0,len(extra),2) if extra[i] not in args for x in extra[i:i+2]]+args
    if "--dsv41-checkpoint-dir" in args and "--parallel" in args and args[args.index("--parallel")+1]!="1":
        raise ValueError("DeepSeek semantic checkpoints require --parallel 1")
    return args


def semantic_capable(engine):
    return (getattr(engine,"dsv41_engine",False) is True and not getattr(engine,"batch",0)
            and str((getattr(engine,"info",None) or {}).get("dsv41_checkpoints"))=="1")


def cache_prompt_capable(engine):
    """Serial worker accepts dck=off independently of whether a Store is enabled."""
    return semantic_capable(engine) or (
        getattr(engine,"dsv41_engine",False) is True and not getattr(engine,"batch",0)
        and getattr(engine,"dsv41_multi",0)<=1
        and str((getattr(engine,"info",None) or {}).get("dsv41_cache_prompt"))=="1")


def semantic_vision_capable(engine):
    return semantic_capable(engine) and str((getattr(engine,"info",None) or {}).get("dsv41_vision_checkpoints"))=="1"


def semantic_marks(service,messages,tools,kwargs,ids):
    """Mark boundaries in a full 1214 render, not in truncated histories.
    The template's last_user-dependent drop_thinking changes earlier turns
    when a history is truncated. An annotated clone of the actual template
    must produce the identical prompt after markers are removed.
    """
    import copy,os,uuid
    from serve.frontend import (_has_image,_text_of,continuation_of,mark_think_literals,unmark_think_literals)
    from serve import muse_kind
    if len(ids)<2:return ()
    source=getattr(service.template,"source","")
    needle="{%- set idx = loop.index0 -%}"
    if source.count(needle)!=1:
        return muse_kind.semantic_marks(service,messages,tools,kwargs,ids)
    depth=[len(ids)-1]
    root=0
    for m in messages:
        if m.get("role") not in ("system","developer"):break
        root+=1
    assistants=[i for i,m in enumerate(messages) if m.get("role")=="assistant"
                and not (i==len(messages)-1 and continuation_of(messages))
                and (i==len(messages)-1 or os.environ.get("STRATA_KEEP_EMPTY_TURNS")=="1"
                     or _text_of(m.get("content")).strip() or _has_image(m.get("content"))
                     or m.get("content_blocks") or m.get("tool_calls"))]
    n=len(assistants);pivot=n-n%5
    cuts=([assistants[-1]+1] if n else [])+([root] if root else [])
    if pivot:
        cuts.append(assistants[pivot-1]+1)
        if pivot>5 and n%5<3:cuts.append(assistants[pivot-6]+1)
    cuts=list(dict.fromkeys(k for k in cuts if k<len(messages)))
    if not cuts:return tuple(depth)
    marked,mt,changed=mark_think_literals(messages,tools,service.literals)
    try:
        # Unique per render; cannot be a user delimiter, nor an emitted token.
        nonce="\u0001poly-ds4-"+uuid.uuid4().hex+"-"
        markers={k:nonce+str(k)+"\u0001" for k in cuts}
        annotated=[dict(m, _poly_ds4_mark=markers.get(i,"")) for i,m in enumerate(marked)]
        cached=getattr(service,"_dsv41_marked_template",None)
        if cached is None or cached[0] is not service.template or cached[1]!=source:
            template=copy.copy(service.template)
            template.template=service.template.template.environment.from_string(
                source.replace(needle,needle+'{{- m.get("_poly_ds4_mark", "") -}}',1))
            service._dsv41_marked_template=(service.template,source,template)
        else:
            template=cached[2]
        annotated_text=template.render(annotated,tools=mt,**kwargs)
        cleaned=annotated_text
        for marker in markers.values():cleaned=cleaned.replace(marker,"")
        full=(service.render_continuation(marked,mt,kwargs) if continuation_of(messages)
              else service.render_prompt(marked,mt,kwargs))
        if (cleaned!=full and (not continuation_of(messages) or not cleaned.startswith(full))):
            return tuple(depth)
        def tokens(raw):
            text,plain=unmark_think_literals(raw,service.literals) if changed else (raw,())
            return service.tok.encode(text,parse_special=True,plain=plain) if plain else service.tok.encode(text,parse_special=True)
        reference=tokens(full)
        if reference!=ids[:len(reference)]:return tuple(depth)
        for k in cuts:
            marker=markers[k]
            if annotated_text.count(marker)!=1:continue
            prefix=annotated_text[:annotated_text.index(marker)]
            for other in markers.values():prefix=prefix.replace(other,"")
            if len(prefix)>=len(full) or not full.startswith(prefix):continue
            head=tokens(prefix)
            at=0
            while at<len(head) and at<len(ids) and head[at]==ids[at]:at+=1
            if at and at<len(ids)-1 and len(head)-at<=8 and at not in depth:depth.append(at)
    except (ValueError,TypeError,AttributeError):
        return tuple(depth)
    return tuple(depth)


def refuse(engine, req: dict) -> None:
    if getattr(engine, "dsv41_engine", False) is not True:
        return
    from serve.server_parts.core import top_logprobs
    if top_logprobs(req) is not None:
        raise ValueError(REFUSED["logprobs"])
    if req.get("logit_bias"):
        raise ValueError(REFUSED["logit_bias"])


def end_ids(tokenizer) -> set[int]:
    ids = {fam.EOS_ID}
    for text in END_TEXTS:
        got = tokenizer.encode(text, parse_special=True)
        if len(got) == 1:
            ids.add(int(got[0]))
    return ids


def default_effort(cfg: dict | None) -> str:
    word = (cfg or {}).get("reasoning_effort")
    return fam.reasoning_level(word)
