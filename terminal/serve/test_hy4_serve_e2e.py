"""`strata serve` on a Hy4-Flash run config, end to end, against tools/hy4_mock_engine.py (which speaks the engine line protocol the real strata-hy4 --serve must):
the real serve/server.py process, the real tokenizer code and the model's real chat template, over HTTP (OpenAI and Anthropic routes).  What the real runner adds is the
token ids; everything on this side of the pipe is the product.

    python -m pytest serve/test_hy4_serve_e2e.py
"""
from __future__ import annotations

import base64
import http.client
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import hy4_tokenizer  # noqa: E402
import strata_tokenizer as ST  # noqa: E402
from test_hy4_tokenizer import fake_hf_tokenizer  # noqa: E402

SERVER = ROOT / "serve" / "server.py"
MOCK = ROOT / "tools" / "hy4_mock_engine.py"
TEMPLATE = ROOT / "tests" / "data" / "hy4" / "chat_template.jinja"
HY = "｜"
EXTRA_TAGS = ["<tool_calls:opensource>", "</tool_calls:opensource>", "<tool_call:opensource>", "</tool_call:opensource>",
              "<arg_key:opensource>", "</arg_key:opensource>", "<arg_value:opensource>", "</arg_value:opensource>"]
END = f"<{HY}hy_end:opensource{HY}>"
IMAGE_PAD = f"<{HY}hy_image▁pad:opensource{HY}>"
IMAGE_TAGS = [f"<{HY}hy_image▁start:opensource{HY}>", IMAGE_PAD, f"<{HY}hy_image▁end:opensource{HY}>"]
PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc\xf8\xff\xff?\x00\x05\xfe\x02\xfe\xa7\x9a\xa0\xa0\x00\x00\x00\x00IEND\xaeB`\x82")


def tokenizer_json() -> dict:
    hf = fake_hf_tokenizer()
    base = max(a["id"] for a in hf["added_tokens"]) + 1
    for i, t in enumerate(EXTRA_TAGS):
        hf["added_tokens"].append({"id": base + i, "content": t, "special": False})
    for i, t in enumerate(IMAGE_TAGS):
        hf["added_tokens"].append({"id": base + len(EXTRA_TAGS) + i, "content": t, "special": True})
    return hf


def clean_env(extra: dict | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if k.upper() not in ("PYTHONPATH", "PYTHONHOME")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["STRATA_NO_PRESET"] = "1"
    if os.environ.get("STRATA_HY4_TEST_DEPS"):
        env["PYTHONPATH"] = os.environ["STRATA_HY4_TEST_DEPS"]
    env.update(extra or {})
    return env


class Hy4Serve(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        cls.dir = d
        tokdir = d / "tokenizer"
        hf = tokenizer_json()
        # the eos is the added END token (the fake vocabulary's ids differ from the real 120025)
        end_id = next(a["id"] for a in hf["added_tokens"] if a["content"] == END)
        hy4_tokenizer.convert(hf, TEMPLATE.read_text(encoding="utf-8"), tokdir, bos=0, eos=end_id, pad=0)
        vocab = json.loads((tokdir / "vocab.json").read_text(encoding="utf-8"))
        tokens = [None] * len(vocab)
        for t, i in vocab.items():
            tokens[i] = t
        cls.tk = ST.Tokenizer(tokens, (tokdir / "merges.txt").read_text(encoding="utf-8").split("\n"), json.loads((tokdir / "token_type.json").read_text()), "deepseek3",
                              {"eos": end_id})
        cls.end_id = end_id
        cls.pad_id = next(a["id"] for a in hf["added_tokens"] if a["content"] == IMAGE_PAD)
        cls.script = d / "script.json"
        cls.record = d / "gens.txt"
        py = d / "mock_engine_launcher.py"
        py.write_text(f"import runpy, sys\nsys.argv[0] = {str(MOCK)!r}\nrunpy.run_path({str(MOCK)!r}, run_name='__main__')\n")
        if os.name == "nt":
            exe = d / "strata-hy4.cmd"
            exe.write_text(f'@"{sys.executable}" "{MOCK}" %*\r\n')
        else:
            exe = d / "strata-hy4"
            exe.write_text(f"#!{sys.executable}\nimport runpy, sys\nrunpy.run_path({str(MOCK)!r}, run_name='__main__')\n")
            exe.chmod(0o700)
        model = d / "Hy4-Flash-SQ-64.strata"
        model.write_bytes(b"x")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            cls.port = s.getsockname()[1]
        cfg = {"exe": str(exe), "arch": "hy4flash", "model_name": "hy4-flash-sq-64", "tokenizer": str(tokdir), "cwd": str(d), "log": str(d / "engine.log"), "port": cls.port,
               "args": ["--native", str(model), "--engram", str(d / "e.strata"), "--vision", str(d / "v.strata"), "--max-context", "8192", "--script", str(cls.script), "--record", str(cls.record)]}
        cls.cfg_path = d / "strata-hy4-flash-sq-64.json"
        cls.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        cls.proc = None

    @classmethod
    def tearDownClass(cls):
        cls.stop()
        cls.tmp.cleanup()

    @classmethod
    def stop(cls):
        cls.out = ""
        if cls.proc is not None and cls.proc.poll() is None:
            cls.proc.terminate()
            try:
                cls.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                cls.proc.kill()
        if cls.proc is not None:
            try:
                cls.out = cls.proc.stdout.read() or ""
            except (OSError, ValueError):
                pass
        cls.proc = None

    def ids_of(self, text: str) -> list[int]:
        return self.tk.encode(text, parse_special=True)

    def start(self, answers: list[list[int]], caps: str = "", cfg_path=None):
        self.stop()
        self.script.write_text(json.dumps(answers), encoding="utf-8")
        self.record.write_text("", encoding="utf-8")
        type(self).proc = subprocess.Popen([sys.executable, str(SERVER), "--engine", "strata", "--config", str(cfg_path or self.cfg_path), "--host", "127.0.0.1", "--port", str(self.port)],
                                           cwd=str(self.dir), env=clean_env({"HY4_MOCK_CAPS": caps, "HY4_MOCK_PAD_ID": str(self.pad_id)}), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        t0 = time.time()
        while time.time() - t0 < 90:
            if self.proc.poll() is not None:
                self.fail("serve exited with %s: %s" % (self.proc.returncode, (self.proc.stdout.read() or "")[-1500:]))
            try:
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
                c.request("GET", "/health")
                r = c.getresponse()
                r.read()
                c.close()
                if r.status == 200:
                    return
            except OSError:
                pass
            time.sleep(0.3)
        self.fail("serve did not answer /health")

    def call(self, path: str, body: dict, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json", **(headers or {})})
        r = c.getresponse()
        data = r.read().decode("utf-8")
        c.close()
        return r.status, data

    def get(self, path: str, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        c.request("GET", path, headers=headers or {})
        r = c.getresponse()
        data = r.read().decode("utf-8")
        c.close()
        return r.status, data

    def gens(self) -> list[str]:
        return [x for x in self.record.read_text(encoding="utf-8").splitlines() if x.strip()]

    # ------------------------------------------------------------------------------------------------------------------------
    def test_a_chat_answer_with_reasoning(self):
        text = "need a greeting</think:opensource>Hello there." + END
        self.start([self.ids_of(text)])
        status, data = self.call("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 200})
        self.assertEqual(status, 200, data)
        msg = json.loads(data)["choices"][0]
        self.assertEqual(msg["message"]["content"].strip(), "Hello there.")
        self.assertEqual((msg["message"].get("reasoning_content") or msg["message"].get("reasoning") or "").strip(), "need a greeting")
        self.assertEqual(msg["finish_reason"], "stop")
        # what the engine was sent: Hy4's own template, ids, no BOS added by serve, the generation prompt opens the think block
        sent = self.gens()[-1].split()
        self.assertEqual(sent[0], "GEN")
        ids = [int(x) for x in sent[-1].split(",")]
        prompt = self.tk.decode(ids)
        self.assertTrue(prompt.startswith(f"<{HY}hy_start:opensource{HY}>system<{HY}hy_middle:opensource{HY}><{HY}reasoning_mode:opensource{HY}>reasoning_effort:high"), prompt[:120])
        self.assertTrue(prompt.endswith(f"<{HY}hy_start:opensource{HY}>assistant<{HY}hy_middle:opensource{HY}><think:opensource>"), prompt[-120:])
        self.assertIn("user<", prompt)

    def test_no_think_and_sampling_keys(self):
        self.start([self.ids_of("Hi." + END)])
        status, data = self.call("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 50, "temperature": 0.7, "top_p": 0.9, "top_k": 40,
                                                          "reasoning_effort": "none", "seed": 5})
        self.assertEqual(status, 200, data)
        self.assertEqual(json.loads(data)["choices"][0]["message"]["content"].strip(), "Hi.")
        sent = self.gens()[-1].split()
        keys = dict(p.split("=") for p in sent[2:-1])
        self.assertEqual((keys["temperature"], keys["top_p"], keys["top_k"], keys["seed"]), ("0.7", "0.9", "40", "5"))
        prompt = self.tk.decode([int(x) for x in sent[-1].split(",")])
        self.assertTrue(prompt.endswith("<think:opensource></think:opensource>"), prompt[-80:])
        self.assertIn("reasoning_effort:no_think", prompt)

    def start_native(self, *, exe="strata", disk=False, vision=False, native="1", lock_busy=False,
                     launch_greedy=False, sampling=None, reasoning_effort=None, defer_promotion=False, diagnostics=False, vision_checkpoint=False):
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        cfg["arch"] = "hy4flash" if exe == "strata-hy4" else "hy4-flash"
        launcher = Path(cfg["exe"])
        if exe != "strata-hy4":
            copy = self.dir / (exe + launcher.suffix)
            copy.write_bytes(launcher.read_bytes())
            copy.chmod(0o700)
            cfg["exe"] = str(copy)
        model = self.dir / "test-native.gguf"
        model.write_bytes(b"x")
        log_dir = self.dir / "папка с пробелами"
        log_dir.mkdir(exist_ok=True)
        cfg["log"] = str(log_dir / "engine.log")
        cfg["args"] = ["--native", str(model), "--context", "8192",
                       "--script", str(self.script), "--record", str(self.record)]
        if launch_greedy:
            cfg["args"].append("--greedy")
        if defer_promotion:
            cfg["user_args"] = ["--draft", "dfly", "--draft-model", "draft.gguf", "--draft-max", "3",
                                "--dfly-defer-expert-promotion"]
        if sampling is not None:
            cfg["sampling"] = sampling
        if reasoning_effort is not None:
            cfg["reasoning_effort"] = reasoning_effort
        if disk:
            cfg["hy4_checkpoints"] = {"directory": str(self.dir / "checkpoints"), "max_mib": 32}
        if vision:
            cfg["args"] += ["--vision-shard", str(self.dir / "vision.gguf")]
        path = self.dir / "test-hy4-native.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        self.start([self.ids_of("Hi." + END)], f"native={native} vision={int(vision)} checkpoint={int(disk and not lock_busy)} defer_promotion={int(defer_promotion)} diagnostics={int(diagnostics)} vision_checkpoint={int(vision_checkpoint)}", path)
        return log_dir

    def test_native_checkpoint_diagnostics_are_request_local_and_sanitized(self):
        for disk, lock, expected in ((False, False, "unconfigured"), (True, False, "ready"), (True, True, "locked")):
            with self.subTest(disk=disk, lock=lock):
                self.start_native(disk=disk, lock_busy=lock, diagnostics=True)
                for cache in (True, False):
                    code, doc = self.call("/v1/chat/completions", {"messages": [{"role": "user", "content": "SENSITIVE_TEST_TEXT"}], "max_tokens": 25, "cache_prompt": cache})
                    self.assertEqual(code, 200, doc)
                self.stop()
                self.assertEqual(self.out.count("[strata] checkpoint reuse:"), 2, self.out)
                self.assertEqual(self.out.count("[strata] checkpoint save:"), 2, self.out)
                self.assertIn(f"disk_store={expected}", self.out)
                self.assertIn("policy=cache_prompt_off", self.out)
                self.assertNotIn("MOCK_SECRET", self.out)
                self.assertNotIn("source=locked", self.out)
                self.assertNotIn("SENSITIVE_TEST_TEXT", self.out)
        self.start_native(native="old")
        code, doc = self.call("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 25})
        self.assertEqual(code, 200, doc)
        self.stop()
        self.assertIn("checkpoint diagnostics unavailable", self.out)
        self.assertNotIn("[strata] checkpoint reuse:", self.out)

    def test_native_sampling_and_cache_flags_on_both_launchers(self):
        for exe, disk, native in (("strata", False, "1"), ("strata-hy4", False, "1"),
                                  ("strata", True, "1"), ("strata-hy4", True, "1"),
                                  ("strata-hy4", False, "old")):
            with self.subTest(exe=exe, disk=disk, native=native):
                self.start_native(exe=exe, disk=disk, native=native)
                req = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 25,
                       "temperature": 0, "top_p": 1, "cache_prompt": False, "strata_checkpoint": False}
                if native == "1":
                    req.update(min_p=0.1, repetition_penalty=1.2, frequency_penalty=0.9,
                               presence_penalty=-0.3, repeat_last_n=-1)
                for k in (0, 100):
                    status, data = self.call("/v1/chat/completions", {**req, "top_k": k})
                    self.assertEqual(status, 200, data)
                    fields = self.gens()[-1].split()
                    sent = dict(p.split("=") for p in fields[2:-1])
                    self.assertEqual((float(sent["temperature"]), float(sent["top_p"]), sent["top_k"],
                                      sent["cache_prompt"], sent["ckpt"]), (0, 1, str(k), "0", "0"))
                    self.assertNotIn("hck", sent)
                    if native == "1":
                        self.assertEqual({key: sent[key] for key in ("min_p", "penalty_repeat", "penalty_freq",
                                                                    "penalty_present", "penalty_last_n")}, {
                            "min_p": "0.1", "penalty_repeat": "1.2", "penalty_freq": "0.9",
                            "penalty_present": "-0.3", "penalty_last_n": "-1"})
                if native == "1":
                    status, data = self.call("/v1/chat/completions", {**req, "repeat_last_n": 0})
                    self.assertEqual(status, 200, data)
                    self.assertIn(" penalty_last_n=0 ", self.gens()[-1])
                if disk:
                    cached = {**req, "cache_prompt": True}
                    status, data = self.call("/v1/chat/completions", cached)
                    self.assertEqual(status, 200, data)
                    self.assertIn(" hck=read ", self.gens()[-1])

    def test_native_text_dialect_and_raw_completion_do_not_depend_on_the_executable(self):
        requests = []
        req = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 25,
               "temperature": 0, "top_p": 1, "cache_prompt": False}
        for exe in ("strata", "strata-hy4"):
            self.start_native(exe=exe)
            status, data = self.call("/v1/chat/completions", req)
            self.assertEqual(status, 200, data)
            requests.append(self.gens()[-1])
            status, data = self.call("/completion", {"prompt": "Hi", "n_predict": 25, "cache_prompt": False})
            self.assertEqual(status, 200, data)
            self.assertIn("cache_prompt=0 ignore_eos=0 ", self.gens()[-1])
        self.assertEqual(requests[0], requests[1])

    def test_native_launch_greedy_and_explicit_sampling_override(self):
        req = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 25}
        self.start_native(launch_greedy=True)
        status, data = self.call("/v1/chat/completions", req)
        self.assertEqual(status, 200, data)
        self.assertNotIn(" temperature=", self.gens()[-1])
        status, data = self.call("/v1/chat/completions", {**req, "temperature": .25})
        self.assertEqual(status, 200, data)
        self.assertIn(" temperature=0.25 ", self.gens()[-1])
        self.start_native(launch_greedy=True, sampling={"temperature": .4})
        status, data = self.call("/v1/chat/completions", req)
        self.assertEqual(status, 200, data)
        self.assertIn(" temperature=0.4 ", self.gens()[-1])

    def test_old_native_rejects_unsupported_defaults_before_sse_headers(self):
        self.start_native(native="old", sampling={"min_p": .2})
        for path, body in (
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 25}),
            ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 25}),
            ("/v1/completions", {"prompt": "Hi", "max_tokens": 25}),
            ("/v1/responses", {"input": "Hi", "max_output_tokens": 25}),
        ):
            with self.subTest(path=path):
                status, data = self.call(path, {**body, "stream": True})
                self.assertEqual(status, 400, data)
                self.assertIn("min_p", data)
                self.assertEqual(self.gens(), [])
        status, data = self.call("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}], "max_tokens": 25, "min_p": 0})
        self.assertEqual(status, 200, data)
        self.assertNotIn(" min_p=", self.gens()[-1])

    def test_native_sampling_config_and_shared_settings_keep_unlimited_and_wide_values(self):
        req = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 25}
        self.start_native(sampling={"top_k": -1, "repeat_last_n": -1, "presence_penalty": -.2})
        status, data = self.call("/v1/chat/completions", req)
        self.assertEqual(status, 200, data)
        self.assertIn(" top_k=0 ", self.gens()[-1])
        self.assertIn(" penalty_last_n=-1 ", self.gens()[-1])
        self.assertIn(" penalty_present=-0.2 ", self.gens()[-1])
        try:
            for k in (0, 100):
                defaults = {"top_k": k, "repeat_last_n": 0, "min_p": .2,
                            "repeat_penalty": 1.15, "frequency_penalty": -.4}
                status, data = self.call("/settings", {"defaults": defaults})
                self.assertEqual(status, 200, data)
                self.assertEqual(json.loads(data)["defaults"]["penalty_last_n"], 0)
                status, data = self.call("/v1/chat/completions", req)
                self.assertEqual(status, 200, data)
                for key, value in (("top_k", k), ("penalty_last_n", 0), ("min_p", .2),
                                   ("penalty_repeat", 1.15), ("penalty_freq", -.4)):
                    self.assertIn(f" {key}={value} ", self.gens()[-1])
            self.start_native()
            status, data = self.call("/v1/chat/completions", req)
            self.assertEqual(status, 200, data)
            self.assertIn(" top_k=100 ", self.gens()[-1])
            self.assertIn(" penalty_last_n=0 ", self.gens()[-1])
        finally:
            self.call("/settings", {"defaults": None})

    def test_native_legacy_config_max_and_shared_effort_are_preserved(self):
        for exe in ("strata-hy4", "strata"):
            with self.subTest(exe=exe):
                self.start_native(exe=exe, reasoning_effort="max")
                req = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 25,
                       "model": "hy4-flash"}
                status, data = self.call("/v1/chat/completions", req)
                self.assertEqual(status, 200, data)
                prompt = self.tk.decode([int(x) for x in self.gens()[-1].split()[-1].split(",")])
                self.assertIn("reasoning_effort:max", prompt)
                try:
                    status, data = self.call("/settings", {"defaults": {"reasoning_effort": "max"}})
                    self.assertEqual(status, 200, data)
                    self.assertEqual(json.loads(data)["defaults"]["reasoning_effort"], "max")
                    status, data = self.call("/v1/chat/completions", {**req, "reasoning_effort": "none"})
                    self.assertEqual(status, 200, data)
                    prompt = self.tk.decode([int(x) for x in self.gens()[-1].split()[-1].split(",")])
                    self.assertIn("reasoning_effort:no_think", prompt)
                    self.assertTrue(prompt.endswith("<think:opensource></think:opensource>"), prompt)
                    status, data = self.call("/v1/chat/completions", {**req, "experimental_speed_projection": True,
                                                                     "stream": True})
                    self.assertEqual(status, 400, data)
                finally:
                    self.call("/settings", {"defaults": None})

    def test_native_missing_tokenizer_recovers_companion_hf_files(self):
        from serve.server import _ensure_shape_tokenizer
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            model = base / "model.gguf"
            model.write_bytes(b"synthetic-not-an-embedded-tokenizer")
            (base / "tokenizer.json").write_text(json.dumps(tokenizer_json()), encoding="utf-8")
            (base / "chat_template.jinja").write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")
            cfg = {"exe": "component:strata-hy4", "args": ["--native", str(model)], "arch": "hy4flash"}
            self.assertTrue(_ensure_shape_tokenizer(cfg, base / "serve"))
            self.assertTrue((base / "serve" / "vocab.json").is_file())
            self.assertEqual((base / "serve" / "chat_template.jinja").read_text(), TEMPLATE.read_text())

    def test_native_cache_flags_when_another_worker_owns_the_disk_directory(self):
        self.start_native(disk=True, lock_busy=True)
        req = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 25,
               "cache_prompt": False, "strata_checkpoint": False}
        status, data = self.call("/v1/chat/completions", req)
        self.assertEqual(status, 200, data)
        sent = self.gens()[-1]
        self.assertIn(" cache_prompt=0 ckpt=0 ", sent)
        self.assertNotIn(" hck=", sent)

    def test_old_native_rejects_nondefault_sampler_before_the_worker(self):
        self.start_native(native="old")
        req = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 25, "stream": True}
        for values in ({"min_p": 0.1}, {"repetition_penalty": 1.1}, {"penalty_last_n": -1},
                       {"logprobs": True}, {"frequency_penalty": 0.5}, {"presence_penalty": 0.5}):
            with self.subTest(values=values):
                status, data = self.call("/v1/chat/completions", {**req, **values})
                self.assertEqual(status, 400, data)
        self.assertEqual(self.gens(), [])

    def test_native_image_bundle_uses_geni_including_spaces_and_unicode(self):
        from PIL import Image
        encoded = io.BytesIO()
        Image.new("RGB", (64, 64), "white").save(encoded, "PNG")
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," +
                                                   base64.b64encode(encoded.getvalue()).decode("ascii")}}
        for exe in ("strata", "strata-hy4"):
            with self.subTest(exe=exe):
                directory = self.start_native(exe=exe, disk=True, vision=True)
                req = {"messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}, image]}],
                       "max_tokens": 25, "temperature": 0, "cache_prompt": False}
                status, data = self.call("/v1/chat/completions", req)
                self.assertEqual(status, 200, data)
                fields = self.gens()[-1].split()
                self.assertEqual(fields[0], "GENI")
                self.assertNotIn(" hck=", self.gens()[-1])
                self.assertEqual(Path(bytes.fromhex(fields[-2].removeprefix("image_bundle_hex=")).decode()).parent,
                                 directory / "hy4-flash-pictures")
                self.assertEqual(list((directory / "hy4-flash-pictures").glob("*.dsi")), [])

    def test_native_vision_checkpoint_marks_after_expansion(self):
        from PIL import Image
        encoded=io.BytesIO()
        Image.new("RGB",(96,64),"white").save(encoded,"PNG")
        image={"type":"image_url","image_url":{"url":"data:image/png;base64,"+base64.b64encode(encoded.getvalue()).decode()}}
        msgs=[{"role":"system","content":"Stable instructions"},
              {"role":"user","content":[{"type":"text","text":"Describe this"},image]},
              {"role":"assistant","content":"A white image."},
              {"role":"user","content":"Continue"}]
        for exe in ("strata","strata-hy4"):
            with self.subTest(exe=exe):
                directory=self.start_native(exe=exe,disk=True,vision=True,vision_checkpoint=True,diagnostics=True)
                def call(messages,**options):
                    status,data=self.call("/v1/chat/completions",{"messages":messages,"max_tokens":20,**options})
                    self.assertEqual(status,200,data)
                    fields=self.gens()[-1].split()
                    self.assertEqual(fields[0],"GENI")
                    self.assertTrue(fields[-2].startswith("image_bundle_hex="))
                    ids=list(map(int,fields[-1].split(",")))
                    hck=next((x[4:] for x in fields[2:-2] if x.startswith("hck=")),None)
                    self.assertEqual(list((directory/"hy4-flash-pictures").glob("*.dsi")),[])
                    return hck,ids
                mk,ids=call(msgs);ds=list(map(int,mk.split(",")))
                self.assertEqual(ds[0],len(ids)-1)
                self.assertGreaterEqual(len(ds),3)
                # L is after the first actual expanded image and assistant.
                last_image=max(i for i,t in enumerate(ids) if t==self.pad_id)
                self.assertGreater(ds[1],last_image)
                edited=[*msgs[:-1],{"role":"user","content":"Replace latest user message"}]
                mk2,ids2=call(edited);ds2=list(map(int,mk2.split(",")))
                self.assertEqual(ds[1:],ds2[1:])
                self.assertEqual(ids[:ds[1]],ids2[:ds[1]])
                self.assertEqual(call(msgs,strata_checkpoint=False)[0],"read")
                self.assertIsNone(call(msgs,cache_prompt=False)[0])
                self.stop()
                self.assertEqual(self.out.count("[strata] checkpoint reuse:"),4,self.out)
                self.assertEqual(self.out.count("[strata] checkpoint save:"),4,self.out)
                self.assertIn(f"prompt={len(ids)} ",self.out)
                self.assertIn(f"recalc_planned={len(ids)} ",self.out)
                self.assertIn(f"image_rows={ids.count(self.pad_id)} ",self.out)
                self.assertIn("image_count=1 ",self.out)
                self.assertIn("projection=projection_prepared",self.out)
                self.assertNotIn("image_bundle_hex=",self.out)
                self.assertNotIn("MOCK_SECRET",self.out)

    def test_a_tool_call_in_hy4s_spelling(self):
        call = ("<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Tokyo</arg_value:opensource>"
                "<arg_key:opensource>days</arg_key:opensource><arg_value:opensource>3</arg_value:opensource></tool_call:opensource></tool_calls:opensource>")
        self.start([self.ids_of("I will look it up.</think:opensource>" + call + END)])
        tools = [{"type": "function", "function": {"name": "get_weather", "description": "d", "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "days": {"type": "integer"}}}}}]
        status, data = self.call("/v1/chat/completions", {"messages": [{"role": "user", "content": "weather in Tokyo"}], "tools": tools, "max_tokens": 300})
        self.assertEqual(status, 200, data)
        choice = json.loads(data)["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        fn = choice["message"]["tool_calls"][0]["function"]
        self.assertEqual(fn["name"], "get_weather")
        self.assertEqual(json.loads(fn["arguments"]), {"city": "Tokyo", "days": 3})
        # the prompt documents the tools the way Hy4 was trained
        prompt = self.tk.decode([int(x) for x in self.gens()[-1].split()[-1].split(",")])
        self.assertIn("<tools>\n{\"name\": \"get_weather\"", prompt)

    def test_a_tool_result_goes_back_in_hy4s_spelling(self):
        self.start([self.ids_of("It is sunny.</think:opensource>Sunny." + END)])
        msgs = [{"role": "user", "content": "weather?"},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Tokyo\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "sunny, 24C"}]
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
        status, data = self.call("/v1/chat/completions", {"messages": msgs, "tools": tools, "max_tokens": 100})
        self.assertEqual(status, 200, data)
        self.assertIn("Sunny.", json.loads(data)["choices"][0]["message"]["content"])
        prompt = self.tk.decode([int(x) for x in self.gens()[-1].split()[-1].split(",")])
        self.assertIn("<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Tokyo</arg_value:opensource>", prompt)
        self.assertIn("<tool_response:opensource>sunny, 24C</tool_response:opensource>", prompt.replace("\n", ""))

    def test_the_anthropic_route_and_streaming(self):
        self.start([self.ids_of("plan</think:opensource>Streamed answer." + END)])
        status, data = self.call("/v1/messages", {"model": "hy4-flash", "max_tokens": 100, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                                 {"anthropic-version": "2023-06-01"})
        self.assertEqual(status, 200, data)
        self.assertIn("event: message_start", data)
        deltas = [json.loads(x[6:])["delta"] for x in data.splitlines() if x.startswith("data: ") and '"content_block_delta"' in x]
        self.assertEqual("".join(d["text"] for d in deltas if d["type"] == "text_delta"), "Streamed answer.")
        self.assertEqual("".join(d["thinking"] for d in deltas if d["type"] == "thinking_delta"), "plan")
        self.assertIn("message_stop", data)
        self.assertNotIn("<think", data)

    def test_logprobs_are_refused_with_a_reason(self):
        self.start([self.ids_of("Hi." + END)])
        status, data = self.call("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5, "logprobs": True, "top_logprobs": 2})
        self.assertEqual(status, 400, data)
        self.assertIn("Hy4-Flash", data)

    def started_line(self) -> str:
        log = (self.dir / "engine.log").read_text(encoding="utf-8", errors="replace") if (self.dir / "engine.log").exists() else ""
        return [x for x in log.splitlines() if "engine started" in x][-1]

    def image_body(self, n: int = 1) -> dict:
        import base64
        part = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(PNG).decode()}}
        return {"messages": [{"role": "user", "content": [{"type": "text", "text": "what is this?"}] + [part] * n}], "max_tokens": 60}

    def test_an_engine_without_a_drafter_or_images_starts_without_them_with_one_line_each(self):
        self.start([self.ids_of("Hi." + END)], caps="")                      # a Hy4 config asks for the drafter (the default) and --vision
        line = self.started_line()
        self.assertNotIn("--draft", line)
        self.assertNotIn("--vision", line)
        self.stop()
        from serve import hy4_kind
        self.assertEqual(self.out.count(hy4_kind.NO_DRAFTER_NOTE), 1, self.out[-800:])
        self.assertEqual(self.out.count(hy4_kind.NO_IMAGES_NOTE), 1, self.out[-800:])

    def test_an_image_without_an_image_reader_is_a_plain_400(self):
        self.start([self.ids_of("Hi." + END)], caps="")
        status, data = self.call("/v1/chat/completions", self.image_body())
        self.assertEqual(status, 400, data)
        self.assertIn("does not read images yet", data)
        status, data = self.call("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5})
        self.assertEqual(status, 200, data)                                  # the engine was not disturbed

    def test_an_engine_that_has_both_gets_the_drafter_and_the_pictures(self):
        self.start([self.ids_of("A tiny picture.</think:opensource>It is a pixel." + END)], caps="drafter=dfly2 images=1")
        line = self.started_line()
        self.assertIn("--draft dfly2", line)
        self.assertIn("--vision", line)
        status, data = self.call("/v1/chat/completions", self.image_body(2))
        self.assertEqual(status, 200, data)
        self.assertIn("It is a pixel.", json.loads(data)["choices"][0]["message"]["content"])
        sent = self.gens()[-1].split()
        images = [p[len("image="):] for p in sent[2:-1] if p.startswith("image=")]
        self.assertEqual(len(images), 2)
        ids = [int(x) for x in sent[-1].split(",")]
        self.assertEqual(ids.count(self.pad_id), 2)                          # one placeholder per picture; the engine expands them
        from serve import hy4_kind
        for p in images:
            self.assertFalse(Path(hy4_kind.decode_path(p)).exists(), "the picture files are removed when the request is over")
        # /health, /v1/models, /props, and /v1/status must all advertise in-process vision when images=1
        st_h, body_h = self.get("/health")
        self.assertEqual(st_h, 200, body_h)
        self.assertTrue(json.loads(body_h)["images"], body_h)
        st_m, body_m = self.get("/v1/models")
        self.assertEqual(st_m, 200, body_m)
        self.assertIn("image", json.loads(body_m)["data"][0]["architecture"]["input_modalities"], body_m)
        st_p, body_p = self.get("/props")
        self.assertEqual(st_p, 200, body_p)
        self.assertTrue(json.loads(body_p)["modalities"]["vision"], body_p)

    def test_tool_result_image_reaches_hy4_engine_when_images_enabled(self):
        import base64
        self.start([self.ids_of("It is a red pixel.</think:opensource>Red pixel." + END)], caps="drafter=dfly2 images=1")
        data_url = "data:image/png;base64," + base64.b64encode(PNG).decode()
        msgs = [
            {"role": "user", "content": "read pixel.png"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_image", "arguments": "{\"path\":\"pixel.png\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "loaded"}, {"type": "image_url", "image_url": {"url": data_url}}]},
        ]
        tools = [{"type": "function", "function": {"name": "read_image", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
        status, data = self.call("/v1/chat/completions", {"messages": msgs, "tools": tools, "max_tokens": 60})
        self.assertEqual(status, 200, data)
        sent = self.gens()[-1].split()
        images = [p[len("image="):] for p in sent[2:-1] if p.startswith("image=")]
        self.assertEqual(len(images), 1, f"tool image must reach strata-hy4 as image=<path>, got {sent[:-1]}")
        prompt = self.tk.decode([int(x) for x in sent[-1].split(",")])
        self.assertNotIn("image omitted", prompt)

    def test_health_and_models_report_no_vision_when_images_disabled(self):
        self.start([self.ids_of("Hi." + END)], caps="")
        st_h, body_h = self.get("/health")
        self.assertEqual(st_h, 200, body_h)
        self.assertFalse(json.loads(body_h)["images"], body_h)
        st_m, body_m = self.get("/v1/models")
        self.assertEqual(st_m, 200, body_m)
        self.assertEqual(json.loads(body_m)["data"][0]["architecture"]["input_modalities"], ["text"], body_m)

    def test_max_thinking_and_unsupported_flash_next_gen_keys_are_stripped(self):
        self.start([self.ids_of("deep thought</think:opensource>42" + END)], caps="drafter=dfly2 images=1")
        status, data = self.call("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "answer 42"}],
            "max_tokens": 60,
            "reasoning_effort": "max",
            "experimental_speed_projection": True,
            "strata_checkpoint": False,
        })
        self.assertEqual(status, 200, data)
        self.assertEqual(json.loads(data)["choices"][0]["message"]["content"].strip(), "42")
        sent = self.gens()[-1].split()
        key_names = {p.split("=", 1)[0] for p in sent[2:-1]}
        for bad in ("cvec", "ckpt", "pin", "hold", "img_keys", "aux_cpus", "pipe", "pen_from"):
            self.assertNotIn(bad, key_names, f"strata-hy4 rejects {bad}=, got {sent[:-1]}")
        prompt = self.tk.decode([int(x) for x in sent[-1].split(",")])
        self.assertIn("reasoning_effort:max", prompt)

    def test_disk_semantic_request_marks_and_edit(self):
        old=self.cfg_path.read_text(encoding="utf-8")
        self.addCleanup(self.cfg_path.write_text,old,encoding="utf-8")
        cfg=json.loads(old)
        model=self.dir/"semantic-native.gguf";model.write_bytes(b"x")
        cfg["arch"]="hy4-flash";cfg["backend"]="cuda"
        cfg["args"]=["--native",str(model),"--context","8192","--script",str(self.script),"--record",str(self.record),"--vision-shard",str(self.dir/"vision.gguf")]
        self.cfg_path.write_text(json.dumps({**cfg,"hy4_checkpoints":{"directory": str(self.dir/"disk"),"max_mib":2048,"max_files":8}}))
        self.start([self.ids_of("Hi." + END)] * 4,caps="checkpoint=1 images=1 native=1 vision=1")
        self.assertIn("--hy4-checkpoint-mib 2048",self.started_line())
        msgs=[{"role":"system","content":"The stable instructions"},
              {"role":"user","content":"First user turn"},
              {"role":"assistant","content":"First assistant answer"},
              {"role":"user","content":"Second user question"}]
        def call(messages, **opts):
            status,data=self.call("/v1/chat/completions",{"messages":messages,"max_tokens":10,**opts})
            self.assertEqual(status,200,data)
            sent=self.gens()[-1].split()
            marks=next((x[4:] for x in sent if x.startswith("hck=")),None)
            ids=list(map(int,sent[-1].split(",")))
            return marks,ids
        mark,ids=call(msgs)
        self.assertIsNotNone(mark)
        ds=list(map(int,mark.split(",")))
        self.assertEqual(ds[0],len(ids)-1)
        self.assertGreaterEqual(len(ds),2)
        edited=[*msgs[:-1],{"role":"user","content":"Replaced second user question"}]
        mark2,ids2=call(edited)
        ds2=list(map(int,mark2.split(",")))
        self.assertGreater(ds[1],0)
        self.assertEqual(ds[1:],ds2[1:])
        self.assertEqual(ids[:ds[1]],ids2[:ds[1]])
        self.assertNotEqual(ids,ids2)
        self.assertEqual(call(msgs,strata_checkpoint=False)[0],"read")
        self.assertIsNone(call(msgs,cache_prompt=False)[0])
        self.assertIn("cache_prompt=0",self.gens()[-1])
        import base64
        from PIL import Image
        encoded=io.BytesIO()
        Image.new("RGB",(64,64),"white").save(encoded,"PNG")
        photo={"type":"image_url","image_url":{"url":"data:image/png;base64,"+base64.b64encode(encoded.getvalue()).decode()}}
        image_msgs=[*msgs[:-1],{"role":"user","content":[{"type":"text","text":"Describe"},photo]}]
        self.assertIsNone(call(image_msgs)[0])

    def test_dfly_deferred_promotion_opt_in_and_old_worker_rejection(self):
        for exe in ("strata", "strata-hy4"):
            directory = self.start_native(exe=exe, defer_promotion=True)
            log = (directory / "engine.log").read_text(encoding="utf-8", errors="replace")
            started = [line for line in log.splitlines() if "engine started" in line][-1]
            self.assertIn("--draft dfly --draft-model draft.gguf --draft-max 3 --dfly-defer-expert-promotion", started)
            status, data = self.get("/metrics")
            self.assertEqual(status, 200, data)
            self.assertEqual(json.loads(data)["engine"]["hy4_dfly_deferred_promotion"], 1)
        self.stop()
        config = self.dir / "test-hy4-native.json"
        result = subprocess.run([sys.executable, str(SERVER), "--engine", "strata", "--config", str(config),
                                 "--port", str(self.port)],
                                cwd=self.dir, env=clean_env({"HY4_MOCK_CAPS":"native=old"}), capture_output=True,
                                text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("did not enable deferred DFly expert promotion", result.stdout + result.stderr)

    def test_control_vector_startup_profile_and_rejected_request_toggle(self):
        old = self.cfg_path.read_text(encoding="utf-8")
        self.addCleanup(self.cfg_path.write_text, old, encoding="utf-8")
        cfg = json.loads(old)
        vector = self.dir / "test direction.gguf"
        self.cfg_path.write_text(json.dumps({**cfg, "sampling": {"experimental_speed_projection": False},
                                            "user_args": ["--cvec", str(vector), "--cvec-scale", "0.5",
                                                          "--cvec-layers", "2:39"]}), encoding="utf-8")
        self.start([self.ids_of("Hi." + END)], caps="cvec=1")
        self.assertIn(f"--cvec {vector} --cvec-scale 0.5 --cvec-layers 2:39", self.started_line())
        status, data = self.get("/metrics")
        self.assertEqual(status, 200, data)
        engine = json.loads(data)["engine"]
        self.assertFalse(engine.get("cvec"), "must not advertise a per-request toggle")
        self.assertEqual(engine["hy4_control_vector_active"], 1)
        self.assertEqual(engine["hy4_control_vector_layers"], "2:39")
        status, data = self.call("/settings", {"defaults": {"experimental_speed_projection": False, "temperature": 0.4}})
        self.assertEqual(status, 200, data)
        # Saving another setting with the fixed-profile Web UI omits the
        # legacy switch, but does not erase the existing shared value.
        status, data = self.call("/settings", {"defaults": {"temperature": 0.6}})
        self.assertEqual(status, 200, data)
        self.assertFalse(json.loads(data)["defaults"]["experimental_speed_projection"])
        self.assertEqual(json.loads(data)["defaults"]["temperature"], 0.6)
        body = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 10}
        status, data = self.call("/v1/chat/completions", {**body, "experimental_speed_projection": False})
        self.assertEqual(status, 400, data)
        self.assertIn("fixed for this worker", data)
        self.assertEqual(self.gens(), [])
        status, data = self.call("/v1/chat/completions", body)
        self.assertEqual(status, 200, data)
        self.assertEqual(len(self.gens()), 1)
        status, data = self.call("/settings", {"defaults": None})
        self.assertEqual(status, 200, data)
        self.assertEqual(json.loads(data)["defaults"], {})

    def test_unified_cuda_config_keeps_user_control_vector_flags(self):
        import shutil
        old = self.cfg_path.read_text(encoding="utf-8")
        self.addCleanup(self.cfg_path.write_text, old, encoding="utf-8")
        cfg = json.loads(old)
        exe = self.dir / ("strata.cmd" if os.name == "nt" else "strata")
        shutil.copy2(cfg["exe"], exe)
        model = self.dir / "Hy4.1-Flash-Q5_K_M.gguf"
        model.write_bytes(b"fixture")
        args = ["--native", str(model), "--context", "8192", "--script", str(self.script), "--record", str(self.record)]
        self.cfg_path.write_text(json.dumps({**cfg, "exe": str(exe), "arch": "hy4-flash", "backend": "cuda",
                                            "args": args, "gpu": [0], "user_args": ["--cvec", "test vector.gguf"]}),
                                 encoding="utf-8")
        self.start([self.ids_of("Hi." + END)], caps="cvec=1")
        self.assertIn("--cvec test vector.gguf", self.started_line())
        body = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 10}
        status, data = self.call("/v1/chat/completions", {**body, "experimental_speed_projection": False})
        self.assertEqual(status, 400, data)
        self.assertIn("fixed for this worker", data)
        self.assertEqual(self.gens(), [])
        status, data = self.call("/v1/chat/completions", body)
        self.assertEqual(status, 200, data)

    def test_control_vector_rejects_parallel_slots_before_start(self):
        self.stop()
        old = self.cfg_path.read_text(encoding="utf-8")
        self.addCleanup(self.cfg_path.write_text, old, encoding="utf-8")
        cfg = json.loads(old)
        for setting, flags, extra in (
            ({"parallel": 2}, [], []),
            ({}, ["--batch", "2"], []),
            ({}, ["--slots", "2"], []),
            ({}, [], ["--parallel", "2"]),
        ):
            with self.subTest(setting=setting, flags=flags, extra=extra):
                self.cfg_path.write_text(json.dumps({**cfg, **setting,
                    "user_args": ["--cvec", "test vector.gguf", *flags]}), encoding="utf-8")
                result = subprocess.run([sys.executable, str(SERVER), "--engine", "strata", "--config",
                                         str(self.cfg_path), "--port", str(self.port), *extra],
                                        cwd=self.dir, env=clean_env(), capture_output=True, text=True, timeout=30)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("one request slot per worker", result.stdout + result.stderr)

    def test_legacy_runner_may_not_silently_discard_control_vector(self):
        self.stop()
        old = self.cfg_path.read_text(encoding="utf-8")
        self.addCleanup(self.cfg_path.write_text, old, encoding="utf-8")
        cfg = json.loads(old)
        self.cfg_path.write_text(json.dumps({**cfg, "user_args": ["--cvec", "old-runner.gguf"]}), encoding="utf-8")
        result = subprocess.run([sys.executable, str(SERVER), "--engine", "strata", "--config", str(self.cfg_path),
                                 "--port", str(self.port)],
                                cwd=self.dir, env=clean_env(), capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("did not load the requested Hy4.1 control vector", result.stdout + result.stderr)

    def test_the_person_can_turn_the_drafter_off(self):
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.addCleanup(lambda: self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8"))
        self.cfg_path.write_text(json.dumps({**cfg, "drafting": "off"}), encoding="utf-8")
        self.start([self.ids_of("Hi." + END)], caps="drafter=dfly2 images=1")
        started = self.started_line()
        self.assertIn("--draft off", started)
        self.assertNotIn("--draft dfly2", started)

    def test_the_start_line_has_none_of_the_flash_next_flags(self):
        self.start([self.ids_of("Hi." + END)])
        log = (self.dir / "engine.log").read_text(encoding="utf-8", errors="replace") if (self.dir / "engine.log").exists() else ""
        line = next((x for x in log.splitlines() if "engine started" in x), "")
        self.assertIn("--serve --native", line)
        for flag in ("--vram-reserve-mib", "--pool-workers", "--resident-budget-gib", "--batch", "--mtp", "--draft"):
            self.assertNotIn(flag, line)


if __name__ == "__main__":
    unittest.main()
