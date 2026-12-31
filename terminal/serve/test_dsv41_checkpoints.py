"""DeepSeek semantic cache wire contract through the actual Service and native runtime."""
import contextlib
import http.server
import json
import os
from pathlib import Path
import tempfile
import threading
import urllib.request
import unittest
import sys
import base64

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from serve import dsv41_kind,ds_pictures
from serve.server import ByteTokenizer,ChatTemplate,Service,StrataEngine,make_handler
from serve.test_muse_checkpoints import png_bytes

TEMPLATE="""{% for m in messages %}[{{ m.role }}]{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{% if p.type == 'image' %}<|ds_image|>{% elif p.type == 'text' %}{{ p.text }}{% endif %}{% endfor %}{% endif %}[/]{% endfor %}{% if add_generation_prompt %}[assistant]{% endif %}"""

class Tok(ByteTokenizer):
    SPECIALS=ByteTokenizer.SPECIALS+["<|ds_image|>","<｜deepseek_image｜>","<｜begin▁of▁sentence｜>","<｜end▁of▁sentence｜>","<｜User｜>","<｜Assistant｜>"]

FAKE=r'''
import sys,json
from pathlib import Path
log=Path(sys.argv[2])
print("INFO arch=deepseek41 images=1 dsv41_checkpoints=1 dsv41_vision_checkpoints=1",flush=True)
print("READY 262144 stop",flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):break
    if line.startswith("GEN"):
        f=line.split(); ids=list(map(int,f[-1].split(",")))
        options=dict(x.split("=",1) for x in f[2:-1] if "=" in x)
        with log.open("a") as out:out.write(json.dumps({"ids":ids,"options":options,"geni":f[0]=="GENI"})+"\n")
        print("PP 1 %d 1 1 0"%len(ids),flush=True)
        for _ in range(int(f[1])):print("T 97",flush=True)
        print("DONE %s %d 1.0 1.0 length 0 0 0 0 0"%(f[1],len(ids)),flush=True)
'''

def m(role,content):return {"role":role,"content":content}

class Dsv41CheckpointArgs(unittest.TestCase):
    def test_explicit_and_structured(self):
        cfg={"arch":"deepseek41","args":["--model","m.gguf","--dsv41-checkpoint-mib","12"],
             "dsv41_checkpoints":{"directory":"D:/cache with spaces","max_mib":27,"max_files":3}}
        args=dsv41_kind.engine_args(cfg)
        self.assertIn("--dsv41-checkpoint-dir",args)
        self.assertEqual(args[args.index("--dsv41-checkpoint-mib")+1],"12")
        self.assertEqual(args[args.index("--dsv41-checkpoint-count")+1],"3")
        with self.assertRaises(ValueError):dsv41_kind.engine_args({**cfg,"parallel":2})
        for b in (True,{},{"directory":"x","max_files":0},{"directory":"x","max_mib":True}):
            with self.assertRaises(ValueError):dsv41_kind.engine_args({"args":[],"dsv41_checkpoints":b})

    def test_exact_ds_picture_marker_remapping(self):
        with tempfile.TemporaryDirectory() as td:
            p=ds_pictures.DsPictures(image_token=99,tmp_dir=td)
            marks=[5,3,1,2]
            ids,path=p.build([5,99,4,99,3,2],[png_bytes((1,2,3))]*2,semantic_depths=marks)
            n=(len(ids)-6)//2
            self.assertEqual(marks,[5+2*n,3+n,1,2+n])
            self.assertTrue(Path(path).exists())

@unittest.skipIf(os.name=="nt","synthetic worker uses POSIX shebang")
class Dsv41CheckpointHTTP(unittest.TestCase):
    template=TEMPLATE
    image_marker="<|ds_image|>"
    worker=FAKE
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup);self.root=Path(tmp.name)
        p=self.root/"template.jinja";p.write_text(self.template)
        self.executable=self.root/"strata-dsv41";self.executable.write_text("#!"+sys.executable+"\n"+self.worker)
        self.executable.chmod(0o700);self.log=self.root/"wire"
        self.engine=StrataEngine(str(self.executable),[str(self.log)],cwd=str(self.root));self.addCleanup(self.engine.close)
        self.tok=Tok()
        self.svc=Service(self.engine,self.tok,ChatTemplate(p),model_name="deepseek41")
        token=self.tok.encode(self.image_marker,parse_special=True)[0]
        self.svc.vision=ds_pictures.DsPictures(image_token=token,tmp_dir=self.root)
        self.server=http.server.ThreadingHTTPServer(("127.0.0.1",0),make_handler(self.svc))
        self.server.daemon_threads=True
        thread=threading.Thread(target=self.server.serve_forever,daemon=True);thread.start()
        self.addCleanup(self.server.shutdown);self.addCleanup(self.server.server_close)
        self.url=f"http://127.0.0.1:{self.server.server_port}/v1/chat/completions"
        self.history=[m("system","system " * 15)]
        for i in range(11):self.history += [m("user",f"query {i} "*10),{**m("assistant",f"response {i} "*10),"reasoning_content":f"private reasoning {i}"}]

    def chat(self,messages,**kwargs):
        data={"model":"deepseek41","messages":messages,"max_tokens":3,"temperature":0,**kwargs}
        req=urllib.request.Request(self.url,json.dumps(data).encode(),headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=10) as r:json.load(r)
        return json.loads(self.log.read_text().splitlines()[-1])

    def test_real_wire_text_edit_and_read_only(self):
        for text in ("original","edited"):
            got=self.chat(self.history+[m("user",text)])
            marks=list(map(int,got["options"]["dck"].split(",")))
            self.assertEqual(len(marks),5)
            self.assertEqual(marks[0],len(got["ids"])-1)
        got=self.chat(self.history+[m("user","probe")],strata_checkpoint=False)
        self.assertEqual(got["options"]["dck"],"read")
        got=self.chat(self.history+[m("user","probe")],cache_prompt=False)
        self.assertEqual(got["options"]["dck"],"off")

    def test_real_wire_vision(self):
        photo={"type":"image_url","image_url":{"url":"data:image/png;base64,"+base64.b64encode(png_bytes((10,20,30))).decode()}}
        got=self.chat(self.history+[m("user",[{"type":"text","text":"read"},photo])])
        self.assertTrue(got["geni"])
        marks=list(map(int,got["options"]["dck"].split(",")))
        self.assertEqual(marks[0],len(got["ids"])-1)

class Dsv41NoStoreHTTP(Dsv41CheckpointHTTP):
    worker=FAKE.replace("dsv41_checkpoints=1 dsv41_vision_checkpoints=1","dsv41_cache_prompt=1")
    def test_real_wire_text_edit_and_read_only(self):
        for text,off in (("original",False),("original",True),("edited",True),("edited",False)):
            got=self.chat(self.history+[m("user",text)],cache_prompt=not off)
            self.assertEqual(got["options"].get("dck"),"off" if off else None)
        self.assertFalse(dsv41_kind.semantic_capable(self.engine))
        self.assertTrue(dsv41_kind.cache_prompt_capable(self.engine))
        ids=self.tok.encode("a long system prompt "*80)
        list(self.engine.generate(ids,1,{"temperature":0,"cache_prompt":False,"strata_prefix":{"tokens":300}},threading.Event()))
        got=json.loads(self.log.read_text().splitlines()[-1])
        self.assertEqual(got["options"].get("pin"),"300")
        self.assertEqual(got["options"].get("dck"),"off")
    def test_real_wire_vision(self):
        photo={"type":"image_url","image_url":{"url":"data:image/png;base64,"+base64.b64encode(png_bytes((10,20,30))).decode()}}
        for off in (False,True,True,False):
            got=self.chat(self.history+[m("user",[{"type":"text","text":"read"},photo])],cache_prompt=not off)
            self.assertTrue(got["geni"])
            self.assertEqual(got["options"].get("dck"),"off" if off else None)

class Dsv41OldWorkerHTTP(Dsv41NoStoreHTTP):
    worker=FAKE.replace("dsv41_checkpoints=1 dsv41_vision_checkpoints=1","")
    def test_real_wire_text_edit_and_read_only(self):
        for off in (True,False,True):
            got=self.chat(self.history+[m("user","probe")],cache_prompt=not off)
            self.assertNotIn("dck",got["options"])
        self.assertFalse(dsv41_kind.cache_prompt_capable(self.engine))
    def test_real_wire_vision(self):
        photo={"type":"image_url","image_url":{"url":"data:image/png;base64,"+base64.b64encode(png_bytes((10,20,30))).decode()}}
        got=self.chat(self.history+[m("user",[{"type":"text","text":"read"},photo])],cache_prompt=False)
        self.assertTrue(got["geni"])
        self.assertNotIn("dck",got["options"])

class Official1214CheckpointHTTP(Dsv41CheckpointHTTP):
    template=(Path(__file__).parent/"fixtures/deepseek41/chat_template.jinja").read_text(encoding="utf-8")
    image_marker="<｜deepseek_image｜>"

    def test_exact_milestones_with_reasoning_modes(self):
        for effort in ("high","none"):
            first=self.chat(self.history+[m("user","OLD precise question")],reasoning_effort=effort)
            second=self.chat(self.history+[m("user","NEW edited question")],reasoning_effort=effort)
            a=list(map(int,first["options"]["dck"].split(",")))
            b=list(map(int,second["options"]["dck"].split(",")))
            self.assertEqual(len(a),5)
            self.assertEqual(a[1:],b[1:])
            self.assertEqual(first["ids"][:a[1]],second["ids"][:b[1]])

if __name__=="__main__":unittest.main()

@unittest.skipUnless(os.environ.get("POLY_DSV41_CHECKPOINT_NATIVE_ARGV") and os.environ.get("POLY_DSV41_CHECKPOINT_NATIVE_IDS"),
                     "requires a physical GPU and the actual DeepSeek weights")
class Dsv41CheckpointNative(unittest.TestCase):
    def test_paired_restart_and_last_turn_edit(self):
        argv=json.loads(os.environ["POLY_DSV41_CHECKPOINT_NATIVE_ARGV"])
        original=list(map(int,json.loads(os.environ["POLY_DSV41_CHECKPOINT_NATIVE_IDS"])))
        self.assertGreater(len(original),300)
        edit_at=len(original)-16
        edited=original[:edit_at]+original[-16:][::-1]
        marks=(len(original)-1,edit_at,100)
        with tempfile.TemporaryDirectory() as td:
            def request(cache,toks,depths,off=False):
                eng=StrataEngine(argv[0],argv[1:]+["--dsv41-checkpoint-dir",str(cache)])
                try:
                    cancel=threading.Event()
                    cancel._dsv41_checkpoint_plan=(toks,depths,None)
                    out=[t for t in eng.generate(toks,4,{"temperature":0,"cache_prompt":not off},cancel) if t is not None]
                    return out,eng.last.get("reused",0)
                finally:eng.close()
            request(Path(td)/"cached",original,marks)
            restored,reused=request(Path(td)/"cached",edited,marks)
            fresh,_=request(Path(td)/"fresh",edited,marks,True)
            self.assertGreaterEqual(reused,edit_at)
            self.assertEqual(restored,fresh)

    def test_native_no_store_cache_prompt_false(self):
        argv=json.loads(os.environ["POLY_DSV41_CHECKPOINT_NATIVE_ARGV"])
        original=list(map(int,json.loads(os.environ["POLY_DSV41_CHECKPOINT_NATIVE_IDS"])))
        self.assertGreater(len(original),300)
        edited=original[:-16]+original[-16:][::-1]
        args=list(argv[1:])
        for opt in ("--dsv41-checkpoint-dir","--dsv41-checkpoint-mib","--dsv41-checkpoint-count"):
            while opt in args:
                i=args.index(opt);del args[i:i+2]
        env=os.environ.copy();env.update({"STRATA_DS4_REUSE":"1","STRATA_DS4_PREFIX_KEEP":"2","STRATA_DS4_PREFIX_MIN":"128","STRATA_DS4_SLOT_KEEP":"0"})
        eng=StrataEngine(argv[0],args+["--no-expert-cache","--profile-readonly"],env=env)
        try:
            self.assertFalse(dsv41_kind.semantic_capable(eng))
            self.assertTrue(dsv41_kind.cache_prompt_capable(eng))
            def req(ids,cache,pin=False):
                sampling={"temperature":0,"cache_prompt":cache}
                if pin:sampling["strata_prefix"]={"tokens":256}
                out=[t for t in eng.generate(ids,4,sampling,threading.Event()) if t is not None]
                return out,eng.last.get("reused",0)
            fresh0,r0=req(original,False,True)
            self.assertEqual(r0,0)
            first,reused0=req(original,True)
            self.assertEqual((first,reused0),(fresh0,0))
            _,reused=req(original,True)
            self.assertGreater(reused,0)
            fresh,r0=req(original,False)
            self.assertEqual((fresh,r0),(first,0))
            changed,r1=req(edited,False)
            self.assertEqual(r1,0)
            again,r2=req(edited,True)
            self.assertEqual((again,r2),(changed,0))
        finally:eng.close()
