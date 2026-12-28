"""A/B GGUF layout and independent Q/K RoPE row oracle for Muse PEFT conversion."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

import muse_peft_lora_to_gguf as conv


def pack_f32(items):
    return struct.pack("<" + "f"*len(items), *items)


def write_safe(path, tensors):
    header={}
    raw=bytearray()
    for name,(dtype,shape,data) in tensors.items():
        header[name]={"dtype":dtype,"shape":shape,"data_offsets":[len(raw),len(raw)+len(data)]}
        raw+=data
    h=json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q",len(h))+h+raw)


def inspect_gguf(path):
    raw=path.read_bytes()
    assert raw[:4]==b"GGUF"
    version, n, kv=struct.unpack_from("<IQQ",raw,4)
    assert version==3
    pos=24
    def number(fmt):
        nonlocal pos
        v,=struct.unpack_from("<"+fmt,raw,pos)
        pos+=struct.calcsize("<"+fmt)
        return v
    def text():
        nonlocal pos
        sz=number("Q")
        v=raw[pos:pos+sz].decode()
        pos+=sz
        return v
    meta={}
    for _ in range(kv):
        k=text();typ=number("I")
        meta[k]=text() if typ==8 else number("f")
    infos={}
    for _ in range(n):
        k=text();dims=tuple(number("Q") for _ in range(number("I")))
        typ=number("I");offset=number("Q")
        infos[k]=(dims,typ,offset)
    base=(pos+31)//32*32
    return meta,{k:(dims,typ,raw[base+offset:base+offset+dims[0]*dims[1]*(4 if typ==0 else 2)])
                 for k,(dims,typ,offset) in infos.items()}


class TestMuseConverter(unittest.TestCase):
    def test_interleave_identity_per_head(self):
        src=bytes(range(16))
        # Two heads of eight rows: not global transpose or A transpose.
        self.assertEqual(conv.interleave_b(src,16,1,1,2),bytes([0,4,1,5,2,6,3,7,8,12,9,13,10,14,11,15]))
        self.assertRaises(ValueError,conv.interleave_b,src,16,1,1,3)

    def test_exact_factors_and_strict_reject(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            cfg={"peft_type":"LORA","r":2,"lora_alpha":4}
            (root/"adapter_config.json").write_text(json.dumps(cfg))
            t={}
            for site,outputs,heads in (("q_proj",4096,32),("k_proj",256,2),("v_proj",256,0)):
                prefix=f"base_model.model.model.layers.1.self_attn.{site}.lora_"
                # BF16 A raw bit patterns; B distinct output rows in FP32.
                a=struct.pack("<H",0x3f80)*(2*6656)
                b=pack_f32([float(row*2+col) for row in range(outputs) for col in range(2)])
                t[prefix+"A.weight"]=("BF16",[2,6656],a)
                t[prefix+"B.weight"]=("F32",[outputs,2],b)
            write_safe(root/"adapter_model.safetensors",t)
            out=root/"adapter.gguf"
            conv.convert(root,out)
            meta, factor=inspect_gguf(out)
            self.assertEqual(meta["general.architecture"],"muse-glimmer")
            self.assertEqual(meta["adapter.lora.alpha"],4)
            self.assertEqual(len(factor),6)
            for letter,outputs,heads in (("q",4096,32),("k",256,2),("v",256,0)):
                prefix=f"blk.1.attn_{letter}.weight.lora_"
                self.assertEqual(factor[prefix+"a"],((6656,2),30,a))
                dims,typ,data=factor[prefix+"b"]
                self.assertEqual((dims,typ),((2,outputs),0))
                rows=struct.unpack("<"+"f"*(outputs*2),data)
                for idx in range(outputs):
                    # Independent reference: even/odd rows go to the
                    # corresponding first/second half of *each* head.
                    expected=idx
                    if heads:
                        h,local=divmod(idx,128)
                        expected=128*h+local//2+(64 if local&1 else 0)
                    self.assertEqual(rows[2*idx:2*idx+2],(2.0*expected,2.0*expected+1))
            for bad in ({"use_dora":True},{"rank_pattern":{"x":4}},{"bias":"all"},{"use_rslora":True}):
                (root/"adapter_config.json").write_text(json.dumps(cfg|bad))
                with self.assertRaises(ValueError):
                    conv.convert(root,root/"bad.gguf")
                self.assertFalse((root/"bad.gguf").exists())
            (root/"adapter_config.json").write_text(json.dumps(cfg))
            unsupported=t|{"model.vision_tower.layers.0.proj.lora_A.weight":("F32",[1,1],pack_f32([1]))}
            write_safe(root/"adapter_model.safetensors",unsupported)
            with self.assertRaises(ValueError):conv.convert(root,root/"bad.gguf")
            self.assertFalse((root/"bad.gguf").exists())


if __name__=="__main__":
    unittest.main()
