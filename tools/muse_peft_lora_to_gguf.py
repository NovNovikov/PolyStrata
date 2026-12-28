#!/usr/bin/env python3
"""Convert a standard Muse Glimmer 1.5 PEFT safetensors adapter to native GGUF.

No model download or dependency on torch. Q/K B rows are reordered exactly
as the first-party base GGUF converter reorders Q/K weight output rows.
The base model file is validated by the native loader at startup.
"""
from __future__ import annotations

import argparse
import json
import math
import mmap
import re
import struct
from pathlib import Path

TYPES = {"F32": (0, 4), "F16": (1, 2), "BF16": (30, 2)}
SITES = {
    "self_attn.q_proj": ("attn_q", 32), "self_attn.k_proj": ("attn_k", 2),
    "self_attn.v_proj": ("attn_v", 0), "self_attn.gate_proj": ("attn_gate", 0),
    "self_attn.o_proj": ("attn_output", 0), "mlp.gate_proj": ("ffn_gate", 0),
    "mlp.up_proj": ("ffn_up", 0), "mlp.down_proj": ("ffn_down", 0),
}
MATRIX = {
    "attn_q": (6656, 4096), "attn_k": (6656, 256), "attn_v": (6656, 256),
    "attn_gate": (6656, 4096), "attn_output": (4096, 6656),
    "ffn_gate": (6656, 19968), "ffn_up": (6656, 19968), "ffn_down": (19968, 6656),
    "output": (6656, 202048),
}
HEAD_RE = re.compile(r"(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?lm_head\.lora_([AB])(?:\.default)?\.weight")
LAYER_RE = re.compile(r"(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?(?:model\.)?layers\.(\d+)\.(self_attn\.\w+|mlp\.\w+)\.lora_([AB])(?:\.default)?\.weight")


def target(name):
    m = LAYER_RE.fullmatch(name)
    if m:
        layer, site, factor = m.groups()
        if int(layer) >= 52 or site not in SITES:
            raise ValueError(f"unsupported Muse LoRA target {name}")
        mapped, heads = SITES[site]
        return f"blk.{int(layer)}.{mapped}.weight", factor, heads, MATRIX[mapped]
    m = HEAD_RE.fullmatch(name)
    if m:
        return "output.weight", m[1], 0, MATRIX["output"]
    raise ValueError(f"unsupported Muse LoRA target {name}")


def interleave_b(data: bytes, rows: int, columns: int, element_bytes: int, heads: int) -> bytes:
    """HF rotate-half rows -> native GGUF interleaved rows (B only, A unchanged)."""
    if heads < 1 or rows % (2 * heads) or len(data) != rows * columns * element_bytes:
        raise ValueError("invalid Q/K LoRA row geometry")
    row_bytes = columns * element_bytes
    width = rows // heads
    result = bytearray(len(data))
    for head in range(heads):
        for r in range(width):
            src = (head * width + (r % 2) * (width // 2) + r // 2) * row_bytes
            dst = (head * width + r) * row_bytes
            result[dst:dst+row_bytes] = data[src:src+row_bytes]
    return bytes(result)


def pack_string(txt):
    data = txt.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def pad32(n):
    return (-n) % 32


def convert(directory: Path, output: Path):
    cfg = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
    if cfg.get("peft_type", "LORA") != "LORA" or cfg.get("bias", "none") != "none":
        raise ValueError("ordinary LoRA only (no bias training)")
    for field in ("use_dora", "use_rslora", "fan_in_fan_out", "modules_to_save", "rank_pattern",
                  "alpha_pattern", "lora_bias", "trainable_token_indices", "target_parameters",
                  "layer_replication", "aLoRA_invocation_tokens", "megatron_config"):
        if cfg.get(field):
            raise ValueError(f"unsupported PEFT option {field}")
    rank, alpha = cfg.get("r"), cfg.get("lora_alpha")
    if type(rank) is not int or rank < 1 or rank > 512 or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("positive uniform r (<=512) and lora_alpha required")
    # GGUF alpha is stored as FP32; reject overflow before writing.
    alpha_bits = struct.pack("<f", alpha)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    src = directory / "adapter_model.safetensors"
    with src.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        if len(mm) < 8:
            raise ValueError("invalid safetensors file")
        n, = struct.unpack_from("<Q", mm)
        if not 0 < n <= min(len(mm)-8, 64 << 20):
            raise ValueError("invalid safetensors header length")
        raw = json.loads(mm[8:8+n])
        origin = 8+n
        tensors = {}
        pairs = {}
        intervals = []
        for name, info in raw.items():
            if name == "__metadata__":
                continue
            mapped, factor, heads, (inp, out) = target(name)
            width, height = (inp, rank) if factor == "A" else (rank, out)
            if info.get("dtype") not in TYPES or info.get("shape") != [height, width]:
                raise ValueError(f"unsupported dtype/shape for {name}: expected [{height}, {width}]")
            dtype, stride = TYPES[info["dtype"]]
            start, end = info["data_offsets"]
            if not (type(start) is int and type(end) is int and 0 <= start < end <= len(mm)-origin
                    and end-start == width*height*stride):
                raise ValueError(f"invalid tensor offsets for {name}")
            leaf = mapped + ".lora_" + factor.lower()
            if leaf in tensors:
                raise ValueError(f"duplicate tensor {leaf}")
            intervals.append((start,end))
            pairs.setdefault(mapped, set()).add(factor)
            tensors[leaf] = (width,height,dtype,stride,origin+start,origin+end,heads if factor=="B" else 0)
        if not pairs or any(v != {"A","B"} for v in pairs.values()):
            raise ValueError("adapter must contain complete A/B pairs")
        spans=sorted(intervals)
        if any(b[0]<a[1] for a,b in zip(spans,spans[1:])):
            raise ValueError("overlapping safetensors ranges")
        meta = b"".join(pack_string(k)+struct.pack("<I",8)+pack_string(v) for k,v in (
            ("general.architecture","muse-glimmer"),("general.type","adapter"),("adapter.type","lora")))
        meta += pack_string("adapter.lora.alpha")+struct.pack("<I",6)+alpha_bits
        header = bytearray(b"GGUF"+struct.pack("<IQQ",3,len(tensors),4)+meta)
        offset=0
        for leaf,(w,h,dtype,stride,start,end,heads) in sorted(tensors.items()):
            offset+=pad32(offset)
            header += pack_string(leaf)+struct.pack("<IQQIQ",2,w,h,dtype,offset)
            offset+=end-start
        header += b"\0"*pad32(len(header))
        created=False
        try:
            with output.open("xb") as dst:
                created=True
                dst.write(header)
                offset=0
                for _,(w,h,dtype,stride,start,end,heads) in sorted(tensors.items()):
                    pad=pad32(offset)
                    dst.write(b"\0"*pad)
                    data=mm[start:end]
                    if heads:
                        data=interleave_b(data,h,w,stride,heads)
                    dst.write(data)
                    offset+=pad+len(data)
        except BaseException:
            if created:
                output.unlink(missing_ok=True)
            raise
    print(f"{output}: {len(pairs)} Muse LoRA projection pairs, rank {rank}, alpha {alpha}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter_directory",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    convert(args.adapter_directory,args.output)
