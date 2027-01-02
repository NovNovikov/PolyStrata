"""The model registry (serve/models.py) and the switch between models, with engines that are not processes."""
import contextlib
import io
import json
import struct
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve import models as registry
from serve import server as S
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, ModelBusy, Service, SwitchFailed, serve


def gguf(path: Path, *, tensor_names=(), **meta) -> Path:
    """A GGUF with metadata and no tensors: what the registry reads of a model file."""
    def text(s):
        b = s.encode()
        return struct.pack("<Q", len(b)) + b
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensor_names), len(meta))
    for key, v in meta.items():
        key = key.replace("__", ".")
        if isinstance(v, bool):
            out += text(key) + struct.pack("<I?", 7, v)
        elif isinstance(v, int):
            out += text(key) + struct.pack("<II", 4, v)
        else:
            out += text(key) + struct.pack("<I", 8) + text(v)
    for i, name in enumerate(tensor_names):
        out += text(name) + struct.pack("<IQIQ", 1, 1, 0, 32 * i)
    out += b"\0" * ((-len(out)) % 32 + 32 * len(tensor_names))
    path.write_bytes(out)
    return path


def install(root: Path, name: str, arch: str, file: str, **more) -> Path:
    """A model as setup leaves it: its file, its tokenizer directory and its run config."""
    model = gguf(root / file, general__architecture=arch, general__name=name.title(),
                 general__size_label="35B-A3B", **{arch + "__context_length": 262144, **more})
    tok = root / (name + "-tok")
    tok.mkdir()
    (tok / "vocab.json").write_text("{}")
    exe = root / "engine"
    exe.write_text("")
    cfg = root / f"strata-{name}.json"
    cfg.write_text(json.dumps({"exe": str(exe), "args": ["--model", str(model), "--max-context", "8192"],
                               "cwd": str(root), "tokenizer": str(tok), "model_name": name}))
    return cfg


@contextlib.contextmanager
def unchanged_stat(path):
    """Deterministically simulate a same-size in-place overwrite with unchanged file identity/stamps."""
    original = Path.stat
    stats = {}

    def frozen(p, *args, **kwargs):
        now = original(p, *args, **kwargs)
        if p == path:
            return stats.setdefault(now.st_size, now)
        return now

    with mock.patch.object(Path, "stat", frozen):
        yield


class Stopped(MockEngine):
    """An engine that can be stopped and started again, and counts both."""
    def __init__(self, tok, say="Hello."):
        super().__init__(tok, say, max_context=4096)
        self.running, self.stops, self.starts = True, 0, 0

    def alive(self):
        return self.running

    def unload(self):
        self.running = False
        self.stops += 1

    def restart(self):
        self.running = True
        self.starts += 1

    def close(self):
        self.running = False


class Registry(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        install(self.root, "qwen36", "qwen35moe", "Qwen3.6-35B-A3B-UD-Q3_K_M.gguf", qwen35moe__nextn_predict_layers=1)
        install(self.root, "gemma", "gemma4", "gemma-4-26B-A4B-it-UD-Q3_K_M.gguf")
        registry._seen.clear()

    def tearDown(self):
        self.dir.cleanup()

    def test_a_model_is_what_its_file_says(self):
        q = registry.find(registry.discover(self.root), "qwen36")
        self.assertEqual((q["backend"], q["mtp"], q["context"], q["status"]), ("qwen35moe", True, 8192, "available"))
        self.assertEqual((q["params_total"], q["params_active"], q["quantization"]), ("35B", "3B", "UD-Q3_K_M"))
        self.assertEqual(q["display_name"], "Qwen36")
        g = registry.find(registry.discover(self.root), "gemma")
        self.assertEqual((g["backend"], g["mtp"]), ("gemma4", False))

    def test_the_name_setup_gave_comes_before_the_files(self):
        cfg = self.root / "strata-gemma.json"
        cfg.write_text(json.dumps({**json.loads(cfg.read_text()), "display_name": "Gemma 4 26B-A4B UD-Q3_K_M"}))
        g = registry.find(registry.discover(self.root), "gemma")
        self.assertEqual(g["display_name"], "Gemma 4 26B-A4B UD-Q3_K_M")

    def test_what_cannot_run_says_why(self):
        install(self.root, "other", "llama", "other.gguf")
        cfg = install(self.root, "gone", "gemma4", "gone.gguf")
        (self.root / "gone.gguf").unlink()
        by = {e["id"]: e for e in registry.discover(self.root)}
        self.assertEqual(by["other"]["status"], "unavailable")
        self.assertIn("'llama'", by["other"]["problem"])
        self.assertIn("missing", by["gone"]["problem"])
        self.assertEqual(Path(by["gone"]["config"]), cfg)

    def test_models_json_adds_and_corrects(self):
        (self.root / "models.json").write_text(json.dumps({"gemma": {"display_name": "Gemma 4", "status": "x"}}))
        g = registry.find(registry.discover(self.root), "gemma")
        self.assertEqual((g["display_name"], g["status"]), ("Gemma 4", "available"))

    def test_mimo_dflash_sidecar_is_distinct_from_mtp(self):
        cfg = install(self.root, "mimo", "mimo2", "mimo.gguf", mimo2__nextn_predict_layers=3)
        base = json.loads(cfg.read_text())
        sidecar = gguf(self.root / "draft.gguf", general__architecture="dflash")
        gguf(self.root / "mtp.gguf", general__architecture="mimo2")

        def describe(*extra):
            cfg.write_text(json.dumps({**base, "args": base["args"] + list(extra)}))
            return registry.describe(cfg)

        args = ("--mimo-dflash", sidecar.name, "--window", "8")
        info = describe(*args)
        self.assertEqual((info["status"], info["mtp"], info["drafting"]), ("available", False, "DFlash"))
        self.assertIn("DFlash", registry.line(info))
        for extra in (("--no-draft",), ("--window", "1"), ("--read-chunk", "1"),
                      ("--draft-model", "mtp.gguf"), ("--mimo-dflash", "mtp.gguf"),
                      ("--mimo-dflash", "missing.gguf")):
            with self.subTest(extra=extra):
                self.assertEqual(describe(*args, *extra)["status"], "unavailable")
        self.assertNotIn("drafting", describe())
        for extra in (("--batch", "2"), ("--compact-graphs",), ("--skip-weight", "0.01"), ("--kv", "q8_0")):
            with self.subTest(extra=extra):
                self.assertEqual(describe(*args, *extra)["status"], "unavailable")
        for options in ({"parallel": 2}, {"gpu": [0, 1]}, {"env": {"STRATA_ROUTE_TAIL_SKIP": "3"}}):
            cfg.write_text(json.dumps({**base, **options, "args": base["args"] + list(args)}))
            with self.subTest(options=options):
                self.assertEqual(registry.describe(cfg)["status"], "unavailable")


    def test_mimo_registry_checks_target_and_draft_shards_and_effective_enable(self):
        target = self.root / "MiMo-00001-of-00002.gguf"
        later = self.root / "MiMo-00002-of-00002.gguf"
        draft = self.root / "draft-00001-of-00002.gguf"
        draft_later = self.root / "draft-00002-of-00002.gguf"
        cfg = install(self.root, "mimo", "mimo2", target.name, split__count=2, split__no=0,
                      mimo2__block_count=51, mimo2__nextn_predict_layers=3)
        base = json.loads(cfg.read_text())
        def check(extra, status, mtp, problem=None):
            cfg.write_text(json.dumps({**base, "args": base["args"] + extra}))
            found = registry.describe(cfg)
            self.assertEqual((found["backend"], found["status"], found["mtp"]), ("mimo2", status, mtp))
            if problem is not None:
                self.assertIn(problem, found["problem"])

        check(["--draft-model", draft.name], "unavailable", False, "MiMo-00002")
        gguf(later, split__count=2, split__no=1)
        check(["--draft-model", draft.name], "unavailable", False, "missing draft model")
        check(["--draft-model", draft.name, "--no-draft"], "available", False)
        check(["--draft-model", draft.name, "--window", "3", "--window", "1"], "available", False)
        check(["--draft-model", draft.name, "--prompt-batch", "1"], "available", False)
        check([], "available", False)  # three embedded layers do not enable this one-layer engine
        gguf(draft, general__architecture="mimo2", split__count=2, split__no=0)
        check(["--draft-model", draft.name], "unavailable", False, "draft-00002")
        with unchanged_stat(draft_later):
            gguf(draft_later, split__count=2, split__no=0)
            check(["--draft-model", draft.name], "unavailable", False, "split metadata")
            gguf(draft_later, split__count=2, split__no=1)
            check(["--draft-model", draft.name], "unavailable", False, "blk.48.nextn.eh_proj.weight")
        gguf(draft_later, split__count=2, split__no=1, tensor_names=["blk.48.nextn.eh_proj.weight"])
        check(["--draft-model", draft.name], "available", True)
        gguf(draft_later, split__count=2, split__no=1, tensor_names=["blk.48.nextn.eh_proj.weight",
                                                                   "blk.48.nextn.embed_tokens.weight"])
        check(["--draft-model", draft.name], "available", False)

    def test_cached_metadata_refusal_retries_while_healthy_listings_reuse_headers(self):
        from gguf_reader import GGUFFile
        target = self.root / "MiMo-00001-of-00002.gguf"
        tail = self.root / "MiMo-00002-of-00002.gguf"
        cfg = install(self.root, "mimo", "mimo2", target.name, split__count=2, split__no=0)
        with unchanged_stat(tail), mock.patch("gguf_reader.GGUFFile", wraps=GGUFFile) as parse:
            gguf(tail, split__count=2, split__no=0)
            self.assertIn("split metadata", registry.describe(cfg)["problem"])
            gguf(tail, split__count=2, split__no=1)
            self.assertEqual(registry.describe(cfg)["status"], "available")
            self.assertEqual([call.args[0] for call in parse.call_args_list], [target, tail, tail])
            reads = parse.call_count
            self.assertEqual(registry.describe(cfg)["status"], "available")
            self.assertEqual(parse.call_count, reads)

    def test_same_size_mtp_projection_repair_is_visible_and_disabled_draft_is_ignored(self):
        target = self.root / "mimo.gguf"
        draft = self.root / "draft.gguf"
        cfg = install(self.root, "mimo", "mimo2", target.name,
                      mimo2__block_count=51, mimo2__nextn_predict_layers=3)
        base = json.loads(cfg.read_text())
        cfg.write_text(json.dumps({**base, "args": base["args"] + ["--draft-model", draft.name]}))
        with unchanged_stat(draft):
            gguf(draft, general__architecture="mimo2", tensor_names=["blk.48.nextn.xx_proj.weight"])
            self.assertIn("blk.48.nextn.eh_proj.weight", registry.describe(cfg)["problem"])
            cfg.write_text(json.dumps({**base, "args": base["args"] + ["--draft-model", draft.name, "--no-draft"]}))
            disabled = registry.describe(cfg, fresh=True)
            self.assertEqual((disabled["status"], disabled["mtp"]), ("available", False))
            cfg.write_text(json.dumps({**base, "args": base["args"] + ["--draft-model", draft.name]}))
            gguf(draft, general__architecture="mimo2", tensor_names=["blk.48.nextn.eh_proj.weight"])
            corrected = registry.describe(cfg)
            self.assertEqual((corrected["status"], corrected["mtp"]), ("available", True))

    def test_same_size_dflash_architecture_repair_rereads_only_the_sidecar(self):
        from gguf_reader import GGUFFile
        target = self.root / "mimo.gguf"
        sidecar = self.root / "draft.gguf"
        cfg = install(self.root, "mimo", "mimo2", target.name)
        base = json.loads(cfg.read_text())
        cfg.write_text(json.dumps({**base, "args": base["args"] + ["--mimo-dflash", sidecar.name]}))
        with unchanged_stat(sidecar), mock.patch("gguf_reader.GGUFFile", wraps=GGUFFile) as parse:
            gguf(sidecar, general__architecture="wrongx")
            self.assertIn("expects a DFlash GGUF", registry.describe(cfg)["problem"])
            gguf(sidecar, general__architecture="dflash")
            corrected = registry.describe(cfg)
            self.assertEqual((corrected["status"], corrected["drafting"]), ("available", "DFlash"))
            self.assertEqual([call.args[0] for call in parse.call_args_list], [target, sidecar, sidecar])

    def test_same_stat_missing_shard_count_repair_and_unsupported_architecture(self):
        target = self.root / "MiMo-00001-of-00002.gguf"
        cfg = install(self.root, "mimo", "mimo2", target.name, split__count=2, split__no=0)
        with unchanged_stat(target):
            self.assertIn("missing shard 2", registry.describe(cfg)["problem"])
            # Preserve the header size, including fields not used for this model.
            gguf(target, general__architecture="mimo2", general__name="Mimo", general__size_label="35B-A3B",
                 mimo2__context_length=262144, split__count=1, split__no=0)
            self.assertEqual(registry.describe(cfg)["status"], "available")

        other = self.root / "arch.gguf"
        cfg = install(self.root, "other", "wrong", other.name)
        with unchanged_stat(other):
            bad = registry.describe(cfg)
            self.assertEqual((bad["status"], bad["problem"]),
                             ("unavailable", "no engine here runs a 'wrong' model"))
            gguf(other, general__architecture="mimo2", general__name="Other", general__size_label="35B-A3B",
                 wrong__context_length=262144)
            fixed = registry.describe(cfg)
            self.assertEqual((fixed["status"], fixed["backend"]), ("available", "mimo2"))

    def test_concurrent_old_miss_cannot_republish_after_refresh_and_other_file_can_read(self):
        from gguf_reader import GGUFFile
        shard = self.root / "shard.gguf"
        other = self.root / "other-file.gguf"
        gguf(shard, split__no=0)
        gguf(other, split__no=0)
        old_captured, release, fresh_started, fresh_done = (threading.Event() for _ in range(4))
        result, errors = {}, []
        threads = []

        def parser(path):
            g = GGUFFile(path)
            if path == shard and threading.current_thread().name == "old-miss":
                old_captured.set()
                if not release.wait(5):
                    raise RuntimeError("old parser timed out")
            return g

        def read(name, path, fresh=False):
            try:
                if fresh:
                    fresh_started.set()
                result[name] = registry._gguf(path, fresh=fresh)["split_no"]
            except BaseException as e:
                errors.append(e)
            finally:
                if fresh:
                    fresh_done.set()

        def start(name, path, fresh=False):
            t = threading.Thread(target=read, args=(name, path, fresh), name=name, daemon=True)
            threads.append(t)
            t.start()
            return t

        with unchanged_stat(shard), mock.patch("gguf_reader.GGUFFile", side_effect=parser):
            try:
                start("old-miss", shard)
                self.assertTrue(old_captured.wait(5))
                gguf(shard, split__no=1)
                start("fresh", shard, True)
                self.assertTrue(fresh_started.wait(5))
                self.assertFalse(fresh_done.wait(0.05), "same-file fresh read must wait for the old miss")
                independent = start("other", other)
                independent.join(2)
                self.assertFalse(independent.is_alive(), "unrelated file must not wait behind a parse")
            finally:
                release.set()
                for t in threads:
                    t.join(5)
            self.assertFalse(any(t.is_alive() for t in threads))
            self.assertEqual(errors, [])
            self.assertEqual(result, {"old-miss": 0, "fresh": 1, "other": 0})
            self.assertEqual(registry._gguf(shard)["split_no"], 1)

    def test_concurrent_list_retries_share_one_refresh_after_cooldown(self):
        from gguf_reader import GGUFFile
        target = self.root / "MiMo-00001-of-00002.gguf"
        tail = self.root / "MiMo-00002-of-00002.gguf"
        cfg = install(self.root, "mimo", "mimo2", target.name, split__count=2, split__no=0)
        gguf(tail, split__count=2, split__no=0)
        now = [10.0]
        barrier = threading.Barrier(2)
        original = registry._gguf
        outcomes, errors = [], []

        def read(path, **kw):
            value = original(path, **kw)
            if path == tail and not kw.get("fresh"):
                # Both callers must have obtained the old cached refusal before either may retry.
                barrier.wait(5)
            return value

        def listing():
            try:
                outcomes.append(registry.describe(cfg, retry_after=registry.LIST_RETRY_SECONDS))
            except BaseException as e:
                errors.append(e)

        with unchanged_stat(tail), mock.patch.object(registry, "_clock", lambda: now[0]):
            self.assertIn("split metadata", registry.describe(cfg)["problem"])
            now[0] += registry.LIST_RETRY_SECONDS + 0.1
            with mock.patch.object(registry, "_gguf", side_effect=read), mock.patch("gguf_reader.GGUFFile", wraps=GGUFFile) as parse:
                threads = [threading.Thread(target=listing, daemon=True) for _ in range(2)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(6)
                self.assertFalse(any(t.is_alive() for t in threads))
                self.assertEqual(errors, [])
                self.assertEqual(len(outcomes), 2)
                self.assertTrue(all("split metadata" in result["problem"] for result in outcomes))
                # A persistent tail mismatch now checks the first header too. Each file is
                # physically re-read only once across both simultaneous list calls.
                self.assertEqual([call.args[0] for call in parse.call_args_list], [tail, target])

    def test_cached_hit_during_failed_refresh_then_negative_snapshot(self):
        from gguf_reader import GGUFFile
        path = self.root / "changing.gguf"
        gguf(path, split__no=0)
        entered, release, hit_done = threading.Event(), threading.Event(), threading.Event()
        results = {}

        def parser(p):
            if threading.current_thread().name == "fresh":
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("refresh timed out")
            return GGUFFile(p)

        def fresh():
            try:
                results["fresh"] = registry._gguf(path, fresh=True)
            except Exception as err:
                results["fresh_error"] = err

        def hit():
            try:
                results["hit"] = registry._gguf(path)
            finally:
                hit_done.set()

        with unchanged_stat(path):
            self.assertEqual(registry._gguf(path)["split_no"], 0)
            path.write_bytes(b"X" + path.read_bytes()[1:])
            a = threading.Thread(target=fresh, name="fresh", daemon=True)
            b = threading.Thread(target=hit, name="hit", daemon=True)
            with mock.patch("gguf_reader.GGUFFile", side_effect=parser):
                try:
                    a.start()
                    self.assertTrue(entered.wait(5))
                    b.start()
                    self.assertTrue(hit_done.wait(2), "cached hit waited behind the refresh")
                    self.assertEqual(results["hit"]["split_no"], 0)
                finally:
                    release.set()
                    a.join(5)
                    if b.ident is not None:
                        b.join(5)
                self.assertFalse(a.is_alive())
                self.assertFalse(b.is_alive())
                self.assertIsInstance(results.get("fresh_error"), ValueError)
                with mock.patch("gguf_reader.GGUFFile", wraps=GGUFFile) as parse:
                    with self.assertRaisesRegex(ValueError, "not a GGUF"):
                        registry._gguf(path)
                    parse.assert_not_called()

    def test_cache_hit_is_a_single_get_not_contains_then_index(self):
        class NoContains(dict):
            def __contains__(self, key):
                # Deleting after contains is the old fresh-pop race; the cache hit should not use it.
                super().pop(key, None)
                return True

        path = self.root / "atomic.gguf"
        gguf(path, split__no=0)
        registry._gguf(path)
        with mock.patch.object(registry, "_seen", NoContains(registry._seen)):
            self.assertEqual(registry._gguf(path)["split_no"], 0)

    def test_malformed_tail_can_be_removed_by_same_stat_first_header_correction(self):
        target = self.root / "MiMo-00001-of-00002.gguf"
        tail = self.root / "MiMo-00002-of-00002.gguf"
        cfg = install(self.root, "mimo", "mimo2", target.name, split__count=2, split__no=0)
        tail.write_bytes(b"X" * 96)
        with unchanged_stat(target):
            self.assertIn("not a GGUF", registry.describe(cfg)["problem"])
            gguf(target, general__architecture="mimo2", general__name="Mimo", general__size_label="35B-A3B",
                 mimo2__context_length=262144, split__count=1, split__no=0)
            self.assertEqual(registry.describe(cfg)["status"], "available")

    def test_stable_access_failure_preserves_message_and_can_be_rechecked(self):
        from gguf_reader import GGUFFile
        cfg = self.root / "strata-gemma.json"
        path = self.root / "gemma-4-26B-A4B-it-UD-Q3_K_M.gguf"
        denied = PermissionError(13, "Permission denied", str(path))
        expected = f"the model file cannot be read ({denied})"
        with mock.patch("gguf_reader.GGUFFile", side_effect=denied) as parse:
            self.assertEqual(registry.describe(cfg, fresh=True)["problem"], expected)
            self.assertEqual(registry.describe(cfg, retry_after=None)["problem"], expected)
            self.assertEqual(parse.call_count, 1)
        with mock.patch("gguf_reader.GGUFFile", wraps=GGUFFile) as parse:
            self.assertEqual(registry.describe(cfg, fresh=True)["status"], "available")
            self.assertEqual(parse.call_count, 1)

    def test_changed_stat_during_parse_does_not_publish_stale_failure_or_success(self):
        from gguf_reader import GGUFFile
        path = self.root / "changing.gguf"
        gguf(path, split__no=0)
        old = registry._gguf(path)
        key = registry._file_key(path, registry.os.path.normcase(registry.os.path.abspath(path)))
        self.assertIs(registry._seen[key], old)

        def changed(p):
            snapshot = GGUFFile(p)
            gguf(p, split__no=1, tensor_names=["blk.48.nextn.eh_proj.weight"])
            return snapshot

        with mock.patch("gguf_reader.GGUFFile", side_effect=changed):
            with self.assertRaisesRegex(OSError, "model changed during preflight"):
                registry._gguf(path, fresh=True)
        self.assertNotIn(key, registry._seen)
        new = registry._gguf(path)
        self.assertEqual(new["split_no"], 1)
        self.assertIn("blk.48.nextn.eh_proj.weight", new["draft_tensors"])

    def test_a_failed_fresh_header_parse_discards_the_old_success(self):
        cfg = self.root / "strata-gemma.json"
        path = self.root / "gemma-4-26B-A4B-it-UD-Q3_K_M.gguf"
        with unchanged_stat(path):
            self.assertEqual(registry.describe(cfg)["status"], "available")
            path.write_bytes(b"X" + path.read_bytes()[1:])
            self.assertEqual(registry.describe(cfg, fresh=True)["status"], "unavailable")
            self.assertEqual(registry.describe(cfg)["status"], "unavailable")

    def test_find_takes_a_name_a_file_or_the_one_match(self):
        models = registry.discover(self.root)
        self.assertEqual(registry.find(models, "strata-gemma.json")["id"], "gemma")
        self.assertEqual(registry.find(models, "QWEN")["id"], "qwen36")
        self.assertIsNone(registry.find(models, "e"))       # in neither name alone
        self.assertIsNone(registry.find(models, "glm"))

    def test_resolve_takes_a_whole_name_only(self):
        """#38: the name a request sends: the model's, an alias or a config file's, exactly - never a part of one."""
        cfg = self.root / "strata-gemma.json"
        cfg.write_text(json.dumps({**json.loads(cfg.read_text()), "aliases": "g4, local-gemma"}))
        models = registry.discover(self.root)
        self.assertEqual(registry.find(models, "gemma")["aliases"], ["g4", "local-gemma"])
        for name in ("gemma", "GEMMA", "g4", "Local-Gemma", "strata-gemma.json", "strata-gemma"):
            self.assertEqual(registry.resolve(models, name)["id"], "gemma", name)
        for name in ("QWEN", "gem", "g", "", None, 5):
            self.assertIsNone(registry.resolve(models, name), name)


class Switch(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        self.a = install(self.root, "alpha", "qwen35moe", "alpha.gguf")
        self.b = install(self.root, "beta", "gemma4", "beta.gguf")
        registry._seen.clear()
        self.tok = ByteTokenizer()
        self.old = Stopped(self.tok)
        self.svc = Service(self.old, self.tok, ChatTemplate(S.ROOT / "serve/chat_template.jinja"), model_name="alpha")
        self.svc.config_path, self.svc.models_root = str(self.a), self.root
        self.new = Stopped(self.tok, "Hi.")
        patches = [mock.patch.object(S, "load_tokenizer", lambda p: self.tok),
                   mock.patch.object(S, "start_model", lambda cfg, tok, lazy=False: (self.new, None, {"top_k": 5}, None, []))]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        self.dir.cleanup()

    def test_the_old_model_stops_before_the_new_one_answers(self):
        e = self.svc.switch_model("beta")
        self.assertEqual((e["id"], e["status"], e["current"]), ("beta", "loaded", True))
        self.assertEqual((self.old.stops, self.old.running), (1, False))
        self.assertIs(self.svc.engine, self.new)
        self.assertEqual((self.svc.model, self.svc.sampling_defaults), ("beta", {"top_k": 5}))
        self.assertEqual([m["id"] for m in self.svc.models() if m["current"]], ["beta"])

    def test_a_model_that_does_not_start_leaves_the_old_one_loaded(self):
        def fails(cfg, tok, lazy=False):
            raise RuntimeError("no VRAM")
        with mock.patch.object(S, "start_model", fails):
            with self.assertRaisesRegex(SwitchFailed, "no VRAM.*alpha is loaded again"):
                self.svc.switch_model("beta")
        self.assertIs(self.svc.engine, self.old)
        self.assertEqual((self.old.stops, self.old.starts, self.old.running, self.svc.model), (1, 1, True, "alpha"))

    def test_no_switch_under_a_request_and_none_to_a_model_that_cannot_run(self):
        with self.svc.status_lock:
            self.svc.status["busy"] = True
        with self.assertRaises(ModelBusy):
            self.svc.switch_model("beta")
        self.assertEqual(self.old.stops, 0)
        with self.svc.status_lock:
            self.svc.status["busy"] = False
        (self.root / "beta.gguf").unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            self.svc.switch_model("beta")
        with self.assertRaises(KeyError):
            self.svc.switch_model("gamma")
        self.assertEqual(self.old.stops, 0)

    def configure(self, cfg_path, **keys):
        """Keys added to a model's run config, as a user writes them (None: the key taken out again)."""
        cfg = json.loads(cfg_path.read_text())
        cfg.update(keys)
        cfg_path.write_text(json.dumps({k: v for k, v in cfg.items() if v is not None}))

    def fresh_engines(self):
        """start_model() gives a new engine at every start, and the configs it was given are kept."""
        started = []

        def start(cfg, tok, lazy=False):
            started.append(cfg)
            return Stopped(tok, "Hi."), None, S.sampling_defaults_from_config(cfg), None, []
        p = mock.patch.object(S, "start_model", start)
        p.start()
        self.addCleanup(p.stop)
        return started

    def test_the_new_model_brings_its_own_settings(self):
        """#37: a switch used to keep the first model's settings except sampling, aliases and effort_position."""
        self.fresh_engines()
        self.configure(self.b, drop_oldest=True, truncate_middle=True, preserve_thinking=True, reasoning_effort="low",
                       reasoning_budget_tokens=512, anthropic_thinking="on_request", tool_call_recovery=True,
                       repeat_stop_tokens=9, reasoning_loop_recovery="stop", min_free_vram_mib=1000,
                       before_load=["true"], aliases=["b2"], sampling={"temperature": 0.3})
        self.svc.switch_model("beta")
        s = self.svc
        self.assertEqual((s.drop_oldest, s.truncate_middle, s.preserve_thinking, s.config_effort, s.reasoning_budget_tokens,
                          s.anthropic_think_unasked, s.tool_call_recovery, s.repeat_stop_tokens,
                          s.reasoning_loop_recovery, s.min_free_vram_mib, s.before_load, s.aliases,
                          s.sampling_defaults),
                         (True, True, True, "low", 512, False, True, 9, "stop", 1000, ["true"], ["b2"],
                          {"temperature": 0.3}))
        self.svc.switch_model("alpha")                    # alpha's config sets none of them: each one's default again
        self.assertEqual((s.drop_oldest, s.truncate_middle, s.preserve_thinking, s.config_effort, s.reasoning_budget_tokens,
                          s.anthropic_think_unasked, s.tool_call_recovery, s.repeat_stop_tokens,
                          s.reasoning_loop_recovery, s.min_free_vram_mib, s.before_load, s.aliases,
                          s.sampling_defaults),
                         (False, False, False, None, 0, True, False, S.REPEAT_STOP_TOKENS, False, 0, None, [], {}))
        self.assertEqual(s.reasoning_budget({}), None)

    def test_command_line_options_stay_for_every_model(self):
        started = self.fresh_engines()
        self.svc.overrides = {"fit_max_tokens": True, "idle_unload_s": None, "min_free_vram_mib": 77, "before_load": None}
        self.svc.cfg_overrides = {"gpu": 1}
        self.configure(self.b, min_free_vram_mib=5000, fit_max_tokens=False, before_load="true")
        self.svc.switch_model("beta")
        self.assertEqual((self.svc.min_free_vram_mib, self.svc.fit_max_tokens, self.svc.before_load), (77, True, "true"))
        self.assertEqual((started[-1]["gpu"], self.svc.gpu_indices, self.svc.gpu_index), (1, [1], 1))

    def test_a_bad_setting_is_refused_before_the_old_model_stops(self):
        for key, value, words in (("repeat_stop_tokens", -1, "repeat_stop_tokens"),
                                  ("reasoning_effort", "extreme", "reasoning_effort"),
                                  ("aliases", 5, "aliases"), ("idle_unload_s", "soon", "idle_unload_s")):
            with self.subTest(key=key):
                self.configure(self.b, **{key: value})
                with self.assertRaisesRegex(ValueError, f"beta cannot be loaded: its config: .*{words}"):
                    self.svc.switch_model("beta")
                self.assertEqual((self.old.stops, self.svc.model), (0, "alpha"))
                self.configure(self.b, **{key: None})

    def test_switch_rereads_selected_shards_before_stopping_live_model(self):
        target = self.root / "MiMo-00001-of-00002.gguf"
        tail = self.root / "MiMo-00002-of-00002.gguf"
        cfg = install(self.root, "mimo", "mimo2", target.name, split__count=2, split__no=0)
        with unchanged_stat(tail):
            gguf(tail, split__count=2, split__no=1)
            self.assertEqual(registry.describe(cfg)["status"], "available")
            gguf(tail, split__count=2, split__no=0)
            # The cached positive listing may not see the rewrite until the selected model is validated.
            self.assertEqual(registry.describe(cfg)["status"], "available")
            with self.assertRaisesRegex(ValueError, "split metadata does not match shard 2"):
                self.svc.switch_model("mimo")
            self.assertEqual((self.old.stops, self.old.starts, self.svc.model), (0, 0, "alpha"))
            self.assertEqual(registry.describe(cfg)["status"], "unavailable")
            gguf(tail, split__count=2, split__no=1)
            self.assertEqual(self.svc.switch_model("mimo")["status"], "loaded")

    def test_fresh_switch_rejects_config_without_required_args_before_stopping(self):
        target = registry.find(self.svc.models(), "beta")
        cfg = json.loads(self.b.read_text())
        cfg.pop("args")
        self.b.write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, "needs an exe and args list"):
            self.svc._switch_to(target)
        self.assertEqual((self.old.stops, self.old.starts, self.svc.model), (0, 0, "alpha"))

    def test_dflash_native_preflight_preserves_live_model_on_bad_sidecar(self):
        from types import SimpleNamespace
        cfg = install(self.root, "mimo", "mimo2", "mimo.gguf")
        gguf(self.root / "draft.gguf", general__architecture="dflash")
        body = json.loads(cfg.read_text())
        body["args"] += ["--mimo-dflash", "draft.gguf"]
        cfg.write_text(json.dumps(body))
        self.svc._auto_last = marker = object()
        self.assertEqual(registry.describe(cfg)["status"], "available")
        failure = SimpleNamespace(returncode=1, stderr="strata-poly: MiMo DFlash: wrong target taps", stdout="")
        with mock.patch.object(S.subprocess, "run", return_value=failure) as probe:
            with self.assertRaisesRegex(ValueError, "wrong target taps"):
                self.svc.switch_model("mimo")
        self.assertIn("--mimo-dflash-preflight", probe.call_args.args[0])
        self.assertIs(self.svc._auto_last, marker)
        self.assertEqual((self.old.stops, self.old.starts, self.svc.model), (0, 0, "alpha"))

    def test_dflash_effective_cli_gpu_override_refused_before_switch(self):
        cfg = install(self.root, "mimo", "mimo2", "mimo.gguf")
        gguf(self.root / "draft.gguf", general__architecture="dflash")
        body = json.loads(cfg.read_text())
        body["args"] += ["--mimo-dflash", "draft.gguf"]
        cfg.write_text(json.dumps(body))
        self.svc.cfg_overrides = {"gpu": [0, 1]}
        with mock.patch.object(S.subprocess, "run") as probe:
            with self.assertRaisesRegex(ValueError, "one GPU"):
                self.svc.switch_model("mimo")
        probe.assert_not_called()
        self.assertEqual((self.old.stops, self.old.starts, self.svc.model), (0, 0, "alpha"))

    def test_a_switch_reads_the_config_as_the_start_does(self):
        """0.1.45's start splits an option written as one entry of "args" (#2267) and lifts "--reasoning-effort" out of
        them (#1641); a switch read the file with json.loads only, so the engine got "--max-context 8192" as one
        argument and did not start."""
        started = self.fresh_engines()
        cfg = json.loads(self.b.read_text())
        self.configure(self.b, args=[cfg["args"][0], cfg["args"][1], "--max-context 8192", "--reasoning-effort=low"])
        self.svc.switch_model("beta")
        self.assertEqual(started[-1]["args"][2:], ["--max-context", "8192"])
        self.assertEqual(self.svc.config_effort, "low")

    def test_a_config_that_is_not_json_is_refused_with_its_place(self):
        target = registry.find(self.svc.models(), "beta")
        self.b.write_text(self.b.read_text().replace('"args"', '"args",'))      # a stray comma, as a hand edit leaves
        with self.assertRaisesRegex(ValueError, r"^beta cannot be loaded: .*strata-beta\.json is not valid JSON: .* line 1"):
            self.svc.model_config(target)
        self.assertEqual((self.old.stops, self.svc.model), (0, "alpha"))

    def test_a_model_that_does_not_start_keeps_the_old_settings(self):
        self.svc.drop_oldest, self.svc.config_effort = True, "high"
        self.configure(self.b, drop_oldest=False, reasoning_effort="none")

        def fails(cfg, tok, lazy=False):
            raise RuntimeError("no VRAM")
        with mock.patch.object(S, "start_model", fails):
            with self.assertRaises(SwitchFailed):
                self.svc.switch_model("beta")
        self.assertEqual((self.svc.model, self.svc.drop_oldest, self.svc.config_effort), ("alpha", True, "high"))

    def test_the_shared_chat_settings_follow_the_model(self):
        self.fresh_engines()
        Path(str(self.b.with_suffix("")) + ".shared-settings.json").write_text(json.dumps({"top_k": 9}))
        self.svc.read_shared(self.a)
        self.assertEqual(self.svc.shared, {})
        self.svc.switch_model("beta")
        self.assertEqual((self.svc.shared, Path(self.svc.shared_path).name), ({"top_k": 9}, "strata-beta.shared-settings.json"))
        self.svc.set_shared({"top_k": 3})                 # POST /settings saves it for the model in use
        self.svc.switch_model("alpha")
        self.assertEqual(self.svc.shared, {})
        self.svc.switch_model("beta")
        self.assertEqual(self.svc.shared, {"top_k": 3})

    def test_what_belonged_to_the_old_model_is_left_behind(self):
        self.fresh_engines()
        saved = self.root / "image-job.session"
        saved.write_bytes(b"alpha's conversation")
        self.svc.restore_after_load, self.svc.vision_held, self.svc.warm_ids = str(saved), True, [1, 2, 3]
        self.svc.switch_model("beta")
        self.assertEqual((self.svc.restore_after_load, self.svc.vision_held, self.svc.warm_ids), (None, False, None))
        self.assertFalse(saved.exists())

    def test_idle_unload_starts_with_the_first_model_that_has_it(self):
        self.fresh_engines()
        self.svc.start_idle_unload()                     # alpha has none: no thread
        self.assertIsNone(self.svc.idle_thread)
        self.configure(self.b, idle_unload_s=600)
        self.svc.switch_model("beta")
        thread = self.svc.idle_thread
        self.assertTrue(thread is not None and thread.is_alive())
        self.assertEqual(self.svc.idle_unload_s, 600)
        self.svc.switch_model("alpha")                    # alpha stays loaded: 0 again, the one thread waits
        self.assertEqual((self.svc.idle_unload_s, self.svc.idle_thread), (0, thread))

    def test_shutdown_ends_the_engine_that_runs_now(self):
        """#37: Ctrl+C after a switch closed the engine the server started with, which had already stopped."""
        self.fresh_engines()
        self.svc.switch_model("beta")
        now, httpd = self.svc.engine, mock.Mock()
        self.assertIsNot(now, self.old)
        S.shutdown(self.svc, httpd)
        httpd.shutdown.assert_called_once_with()
        self.assertFalse(now.running)

    def test_the_routes(self):
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def call(path, body=None):
            req = urllib.request.Request(base + path, None if body is None else json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    return r.status, json.load(r)
            except urllib.error.HTTPError as e:
                return e.code, json.load(e)

        code, listing = call("/api/models")
        self.assertEqual((code, listing["current"], [m["id"] for m in listing["models"]]), (200, "alpha", ["alpha", "beta"]))
        self.assertEqual(call("/api/models/load", {"model": "gamma"})[0], 404)
        code, out = call("/api/models/load", {"model": "beta"})
        self.assertEqual((code, out["model"]["id"]), (200, "beta"))
        code, cur = call("/api/models/current")
        self.assertEqual((cur["model"]["id"], cur["loaded"], cur["name"]), ("beta", True, "beta"))
        self.assertEqual(call("/api/models/unload", {}), (200, {"status": "unloaded"}))
        self.assertEqual(call("/api/models/current")[1]["loaded"], False)


class Wide(ByteTokenizer):
    """Another model's tokenizer: two ids for every byte of text (encode() and the prompt encoder's encode_marked())."""
    def encode_marked(self, text, parse_special=False, plain=()):
        ids, marks = super().encode_marked(text, parse_special, plain)
        length = [0]                                    # the wide length after each of the narrow ids
        for x in ids:
            length.append(length[-1] + (2 if x < 256 else 1))
        return [t for x in ids for t in ((x, x) if x < 256 else (x,))], [(i, length[n]) for i, n in marks]


class OnRequest(unittest.TestCase):
    """#38: "switch_on_request" - every installed model in /v1/models, and a request naming one loads it."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        self.a = install(self.root, "alpha", "qwen35moe", "alpha.gguf")
        self.b = install(self.root, "beta", "gemma4", "beta.gguf")
        self.b.write_text(json.dumps({**json.loads(self.b.read_text()), "aliases": ["b2"]}))
        install(self.root, "gone", "gemma4", "gone.gguf")
        (self.root / "gone.gguf").unlink()
        registry._seen.clear()
        self.tok = ByteTokenizer()
        self.first = Stopped(self.tok, "x</think>\n\nI am alpha.")
        self.svc = Service(self.first, self.tok, ChatTemplate(S.ROOT / "serve/chat_template.jinja"), model_name="alpha")
        self.svc.config_path, self.svc.models_root = str(self.a), self.root
        self.svc.set_aliases(["a1"])
        self.started = []                          # (model, when) for every engine start_model() gave
        self.fails = set()

        def start(cfg, tok, lazy=False):
            if cfg["model_name"] in self.fails:
                raise RuntimeError("no VRAM")
            self.started.append((cfg["model_name"], time.time()))
            return Stopped(tok, f"x</think>\n\nI am {cfg['model_name']}."), None, {}, None, []
        for p in (mock.patch.object(S, "load_tokenizer", lambda p: self.tok), mock.patch.object(S, "start_model", start)):
            p.start()
            self.addCleanup(p.stop)
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)              # after shutdown: its hardware sampler ends too
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(self, path, body=None):
        req = urllib.request.Request(self.base + path, None if body is None else json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.load(e)

    def chat(self, model, **more):
        code, body = self.call("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": "hi"}],
                                                         **more})
        return code, (body["model"], body["choices"][0]["message"]["content"]) if code == 200 else body

    def test_off_everything_is_as_before(self):
        """Without the key: the same /v1/models bytes as 0.1.44.1-poly.6, any name answered by the loaded model."""
        loaded = {"object": "list", "data": [
            {"id": "alpha", "object": "model", "status": {"value": "loaded"}, "meta": {"n_ctx": 4096},
             "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]}, "aliases": ["a1"]},
            {"id": "a1", "object": "model", "status": {"value": "loaded"}, "meta": {"n_ctx": 4096},
             "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]}, "aliases": ["a1"],
             "alias_of": "alpha"}]}
        self.assertEqual(self.call("/v1/models"), (200, loaded))
        self.assertEqual(self.chat("beta"), (200, ("alpha", "I am alpha.")))
        self.assertEqual(self.call("/v1/load", {"model": "beta"})[0], 404)
        self.assertEqual(self.started, [])
        self.first.unload()                             # an engine that stopped: listed only when it loads on use
        self.assertEqual(self.call("/v1/models"), (200, {"object": "list", "data": []}))
        self.svc.idle_unload_s = 60
        unloaded = json.loads(json.dumps(loaded).replace('"loaded"', '"unloaded"'))
        self.assertEqual(self.call("/v1/models"), (200, unloaded))

    def test_every_installed_model_is_listed(self):
        self.svc.switch_on_request = True
        code, body = self.call("/v1/models")
        self.assertEqual([(m["id"], m["status"]["value"], m.get("alias_of")) for m in body["data"]],
                         [("alpha", "loaded", None), ("a1", "loaded", "alpha"),
                          ("beta", "unloaded", None), ("b2", "unloaded", "beta")])   # "gone" cannot run: left out
        beta = body["data"][2]
        self.assertEqual((beta["meta"], beta["aliases"]), ({"n_ctx": 8192}, ["b2"]))

    def test_a_request_naming_another_model_loads_it(self):
        self.svc.switch_on_request = True
        self.assertEqual(self.chat("beta"), (200, ("beta", "I am beta.")))
        self.assertEqual((self.first.running, [m for m, _ in self.started]), (False, ["beta"]))
        self.assertEqual(self.call("/api/models")[1]["current"], "beta")
        self.assertEqual(self.chat("beta"), (200, ("beta", "I am beta.")))     # loaded: no second start
        self.assertEqual(self.chat("alpha"), (200, ("alpha", "I am alpha.")))
        self.assertEqual([m for m, _ in self.started], ["beta", "alpha"])

    def test_current_model_requests_keep_healthy_registry_cache(self):
        from gguf_reader import GGUFFile
        self.svc.switch_on_request = True
        self.assertEqual(self.call("/v1/models")[0], 200)
        with mock.patch("gguf_reader.GGUFFile", wraps=GGUFFile) as parse:
            for _ in range(2):
                self.assertEqual(self.chat("alpha"), (200, ("alpha", "I am alpha.")))
                self.assertEqual(self.call("/v1/models")[0], 200)
            parse.assert_not_called()
        self.assertEqual((self.first.stops, self.started), (0, []))

    def test_auto_switch_refuses_same_stat_rewritten_shard_without_stopping_live_model(self):
        target = self.root / "MiMo-00001-of-00002.gguf"
        tail = self.root / "MiMo-00002-of-00002.gguf"
        install(self.root, "mimo", "mimo2", target.name, split__count=2, split__no=0)
        self.svc.switch_on_request = True
        with unchanged_stat(tail), mock.patch.object(registry, "_clock", lambda: 10.0):
            gguf(tail, split__count=2, split__no=1)
            self.assertIn("mimo", [e["id"] for e in self.call("/v1/models")[1]["data"]])
            gguf(tail, split__count=2, split__no=0)
            code, body = self.chat("mimo")
            self.assertEqual(code, 400)
            self.assertIn("split metadata does not match shard 2", body["error"]["message"])
            self.assertEqual((self.first.stops, self.started, self.svc.model), (0, [], "alpha"))
            self.assertNotIn("mimo", [e["id"] for e in self.call("/v1/models")[1]["data"]])
            gguf(tail, split__count=2, split__no=1)
            self.assertNotIn("mimo", [e["id"] for e in self.call("/v1/models")[1]["data"]])
            self.assertEqual(self.chat("mimo"), (200, ("mimo", "I am mimo.")))
            self.assertIn("mimo", [e["id"] for e in self.call("/v1/models")[1]["data"]])
            self.assertEqual([name for name, _ in self.started], ["mimo"])

    def test_unrelated_invalid_draft_does_not_reparse_on_current_requests_and_listing_retry_is_bounded(self):
        from gguf_reader import GGUFFile
        target = self.root / "mimo.gguf"
        draft = self.root / "draft.gguf"
        cfg = install(self.root, "mimo", "mimo2", target.name,
                      mimo2__block_count=51, mimo2__nextn_predict_layers=3)
        base = json.loads(cfg.read_text())
        cfg.write_text(json.dumps({**base, "args": base["args"] + ["--draft-model", draft.name]}))
        gguf(draft, general__architecture="mimo2", tensor_names=["blk.48.nextn.xx_proj.weight"])
        self.svc.switch_on_request = True
        now = [10.0]
        with unchanged_stat(draft), mock.patch.object(registry, "_clock", lambda: now[0]):
            self.assertNotIn("mimo", [e["id"] for e in self.call("/v1/models")[1]["data"]])
            with mock.patch("gguf_reader.GGUFFile", wraps=GGUFFile) as parse:
                # The invalid configuration is present for every discovery. Even after the listing retry
                # window passes, unrelated normal requests never re-read its cached headers.
                now[0] += 10.0
                for _ in range(3):
                    self.assertEqual(self.chat("alpha"), (200, ("alpha", "I am alpha.")))
                parse.assert_not_called()
                self.assertNotIn("mimo", [e["id"] for e in self.call("/v1/models")[1]["data"]])
                self.assertCountEqual([c.args[0] for c in parse.call_args_list], [target, draft])
                parse.reset_mock()
                for _ in range(3):
                    self.assertNotIn("mimo", [e["id"] for e in self.call("/v1/models")[1]["data"]])
                parse.assert_not_called()
                gguf(draft, general__architecture="mimo2", tensor_names=["blk.48.nextn.eh_proj.weight"])
                now[0] += registry.LIST_RETRY_SECONDS + 0.1
                self.assertIn("mimo", [e["id"] for e in self.call("/v1/models")[1]["data"]])
                self.assertCountEqual([c.args[0] for c in parse.call_args_list], [target, draft])
            self.assertEqual((self.first.stops, self.started), (0, []))

    def test_active_request_does_not_wait_for_unrelated_explicit_list_refresh(self):
        from gguf_reader import GGUFFile
        target = self.root / "MiMo-00001-of-00002.gguf"
        tail = self.root / "MiMo-00002-of-00002.gguf"
        install(self.root, "mimo", "mimo2", target.name, split__count=2, split__no=0)
        gguf(tail, split__count=2, split__no=0)
        self.svc.switch_on_request = True
        now = [10.0]
        entered, release, answer_done = threading.Event(), threading.Event(), threading.Event()
        results, reads = {}, []

        def parser(path):
            reads.append(path)
            if path == tail:
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("list refresh timed out")
            return GGUFFile(path)

        def answer():
            try:
                results["answer"] = self.chat("alpha")
            finally:
                answer_done.set()

        with unchanged_stat(tail), mock.patch.object(registry, "_clock", lambda: now[0]):
            self.assertNotIn("mimo", [e["id"] for e in self.call("/v1/models")[1]["data"]])
            now[0] += registry.LIST_RETRY_SECONDS + 0.1
            listing = threading.Thread(target=lambda: results.update(listing=self.call("/v1/models")), daemon=True)
            chat = threading.Thread(target=answer, daemon=True)
            with mock.patch("gguf_reader.GGUFFile", side_effect=parser):
                try:
                    listing.start()
                    self.assertTrue(entered.wait(5), "explicit list did not begin its stale-tail refresh")
                    chat.start()
                    self.assertTrue(answer_done.wait(2), "unrelated list refresh blocked the active model")
                    self.assertEqual(results["answer"], (200, ("alpha", "I am alpha.")))
                    self.assertTrue(listing.is_alive(), "fresh header parse was not held while alpha answered")
                    self.assertEqual(reads, [tail])
                finally:
                    release.set()
                    listing.join(5)
                    if chat.ident is not None:
                        chat.join(5)
                self.assertFalse(listing.is_alive())
                self.assertFalse(chat.is_alive())
                self.assertEqual(results["listing"][0], 200)
                self.assertNotIn("mimo", [e["id"] for e in results["listing"][1]["data"]])
            self.assertEqual((self.first.stops, self.started), (0, []))

    def test_malformed_same_stat_negative_is_cached_then_a_selected_repair_is_fresh(self):
        from gguf_reader import GGUFFile
        target = self.root / "mimo.gguf"
        install(self.root, "mimo", "mimo2", target.name)
        original = target.read_bytes()
        self.svc.switch_on_request = True
        now = [10.0]
        with unchanged_stat(target), mock.patch.object(registry, "_clock", lambda: now[0]):
            self.assertIn("mimo", [e["id"] for e in self.call("/v1/models")[1]["data"]])
            target.write_bytes(b"X" + original[1:])
            code, body = self.chat("mimo")
            self.assertEqual(code, 400)
            self.assertIn("not a GGUF", body["error"]["message"])
            self.assertEqual((self.first.stops, self.started), (0, []))
            with mock.patch("gguf_reader.GGUFFile", wraps=GGUFFile) as parse:
                now[0] += 10.0
                for _ in range(3):
                    self.assertEqual(self.chat("alpha"), (200, ("alpha", "I am alpha.")))
                parse.assert_not_called()
                self.assertNotIn("mimo", [e["id"] for e in self.call("/v1/models")[1]["data"]])
                self.assertEqual([c.args[0] for c in parse.call_args_list], [target])
                parse.reset_mock()
                self.assertNotIn("mimo", [e["id"] for e in self.call("/v1/models")[1]["data"]])
                parse.assert_not_called()
                target.write_bytes(original)
                # Repaired within the listing cooldown: explicit selection must still recover at once.
                self.assertEqual(self.chat("mimo"), (200, ("mimo", "I am mimo.")))
                self.assertEqual([c.args[0] for c in parse.call_args_list], [target, target])
                self.assertIn("mimo", [e["id"] for e in self.call("/v1/models")[1]["data"]])

    def test_malformed_first_parse_cached_and_repaired_by_bounded_list_retry(self):
        from gguf_reader import GGUFFile
        target = self.root / "mimo.gguf"
        install(self.root, "mimo", "mimo2", target.name)
        original = target.read_bytes()
        target.write_bytes(b"X" + original[1:])
        self.svc.switch_on_request = True
        now = [10.0]
        with unchanged_stat(target), mock.patch.object(registry, "_clock", lambda: now[0]):
            self.assertNotIn("mimo", [e["id"] for e in self.call("/v1/models")[1]["data"]])
            with mock.patch("gguf_reader.GGUFFile", wraps=GGUFFile) as parse:
                self.assertEqual(self.chat("alpha"), (200, ("alpha", "I am alpha.")))
                parse.assert_not_called()
                target.write_bytes(original)
                self.assertNotIn("mimo", [e["id"] for e in self.call("/v1/models")[1]["data"]])
                parse.assert_not_called()
                now[0] += registry.LIST_RETRY_SECONDS + 0.1
                self.assertIn("mimo", [e["id"] for e in self.call("/v1/models")[1]["data"]])
                self.assertEqual([c.args[0] for c in parse.call_args_list], [target])
            self.assertEqual((self.first.stops, self.started), (0, []))

    def test_tail_refusal_retries_first_header_if_split_count_was_corrected(self):
        from gguf_reader import GGUFFile
        target = self.root / "MiMo-00001-of-00002.gguf"
        tail = self.root / "MiMo-00002-of-00002.gguf"
        cfg = install(self.root, "mimo", "mimo2", target.name, split__count=2, split__no=0)
        now = [10.0]
        self.svc.switch_on_request = True
        with unchanged_stat(target), mock.patch.object(registry, "_clock", lambda: now[0]):
            gguf(tail, split__count=2, split__no=0)
            self.assertNotIn("mimo", [e["id"] for e in self.call("/v1/models")[1]["data"]])
            gguf(target, general__architecture="mimo2", general__name="Mimo", general__size_label="35B-A3B",
                 mimo2__context_length=262144, split__count=1, split__no=0)
            with mock.patch("gguf_reader.GGUFFile", wraps=GGUFFile) as parse:
                self.assertEqual(self.chat("alpha"), (200, ("alpha", "I am alpha.")))
                self.assertNotIn("mimo", [e["id"] for e in self.call("/v1/models")[1]["data"]])
                parse.assert_not_called()
                now[0] += registry.LIST_RETRY_SECONDS + 0.1
                self.assertIn("mimo", [e["id"] for e in self.call("/v1/models")[1]["data"]])
                self.assertEqual([c.args[0] for c in parse.call_args_list], [tail, target])
                parse.reset_mock()
                self.assertIn("mimo", [e["id"] for e in self.call("/v1/models")[1]["data"]])
                parse.assert_not_called()
            self.assertEqual((self.first.stops, self.started), (0, []))

    def test_selected_unavailable_architecture_and_missing_shard_recover_without_waiting_for_listing(self):
        target = self.root / "arch.gguf"
        cfg = install(self.root, "arch", "wrong", target.name)
        shard = self.root / "MiMo-00001-of-00002.gguf"
        install(self.root, "split", "mimo2", shard.name, split__count=2, split__no=0)
        self.svc.switch_on_request = True
        with unchanged_stat(target), unchanged_stat(shard), mock.patch.object(registry, "_clock", lambda: 10.0):
            names = [e["id"] for e in self.call("/v1/models")[1]["data"]]
            self.assertNotIn("arch", names)
            self.assertNotIn("split", names)
            code, body = self.chat("split")
            self.assertEqual(code, 400)
            self.assertIn("missing shard 2", body["error"]["message"])
            self.assertEqual((self.first.stops, self.started), (0, []))
            gguf(target, general__architecture="mimo2", general__name="Arch", general__size_label="35B-A3B",
                 wrong__context_length=262144)
            gguf(shard, general__architecture="mimo2", general__name="Split", general__size_label="35B-A3B",
                 mimo2__context_length=262144, split__count=1, split__no=0)
            # Neither explicit selection depends on another list refresh or a sleep.
            self.assertEqual(self.chat("arch"), (200, ("arch", "I am arch.")))
            code, body = self.call("/api/models/load", {"model": "split"})
            self.assertEqual((code, body["model"]["id"]), (200, "split"))
            self.assertEqual([name for name, _ in self.started], ["arch", "split"])
            self.assertEqual(self.first.stops, 1)

    def test_concurrent_old_shard_parse_cannot_admit_bad_model_on_switch(self):
        from gguf_reader import GGUFFile
        target = self.root / "MiMo-00001-of-00002.gguf"
        tail = self.root / "MiMo-00002-of-00002.gguf"
        cfg = install(self.root, "mimo", "mimo2", target.name, split__count=2, split__no=0)
        gguf(tail, split__count=2, split__no=1)
        self.svc.switch_on_request = True
        captured, release, selected = threading.Event(), threading.Event(), threading.Event()
        results = {}

        def parser(path):
            g = GGUFFile(path)
            if path == tail and threading.current_thread().name == "old-list":
                captured.set()
                if not release.wait(5):
                    raise RuntimeError("old list timed out")
            return g

        def select():
            selected.set()
            results["chat"] = self.chat("mimo")

        old = threading.Thread(target=lambda: results.update(old=registry.describe(cfg)),
                               name="old-list", daemon=True)
        request = threading.Thread(target=select, name="select-model", daemon=True)
        with unchanged_stat(tail), mock.patch("gguf_reader.GGUFFile", side_effect=parser):
            try:
                old.start()
                self.assertTrue(captured.wait(5))
                gguf(tail, split__count=2, split__no=0)
                request.start()
                self.assertTrue(selected.wait(5))
            finally:
                release.set()
                old.join(5)
                if request.ident is not None:
                    request.join(10)
            self.assertFalse(old.is_alive())
            self.assertFalse(request.is_alive())
            self.assertEqual(results["old"]["status"], "available")
            code, body = results["chat"]
            self.assertEqual(code, 400)
            self.assertIn("split metadata does not match shard 2", body["error"]["message"])
            self.assertEqual((self.first.stops, self.started, self.svc.model), (0, [], "alpha"))
            self.assertNotIn("mimo", [e["id"] for e in self.call("/v1/models")[1]["data"]])

    def test_aliases_and_file_names_switch_and_other_names_do_not(self):
        self.svc.switch_on_request = True
        self.assertEqual(self.chat("b2"), (200, ("b2", "I am beta.")))         # answered under the alias (#297)
        self.assertEqual(self.chat("strata-alpha.json")[1][1], "I am alpha.")
        for name in ("bet", "gpt-4o", "", None):                                # a part of a name, another, none
            self.assertEqual(self.chat(name)[1][1], "I am alpha.", name)
        self.assertEqual([m for m, _ in self.started], ["beta", "alpha"])

    def test_a_model_that_cannot_run_is_a_400_and_one_that_does_not_start_a_503(self):
        self.svc.switch_on_request = True
        code, body = self.chat("gone")
        self.assertEqual(code, 400)
        self.assertIn("gone cannot be loaded: the model file is missing", body["error"]["message"])
        self.fails.add("beta")
        code, body = self.chat("beta")
        self.assertEqual(code, 503)
        self.assertIn("alpha is loaded again", body["error"]["message"])
        self.assertEqual(self.chat("alpha"), (200, ("alpha", "I am alpha.")))
        code, body = self.call("/v1/responses", {"model": "beta", "input": "hi"})
        self.assertEqual((code, body["error"]["type"]), (503, "server_error"))   # in the Responses API's form

    def test_a_request_for_another_model_waits_for_the_one_running(self):
        self.svc.switch_on_request = True
        self.first.delay = 0.02                       # alpha writes for about a second
        self.first.scripts = [self.tok.encode("x</think>\n\n" + "a" * 50, parse_special=True)
                              + self.tok.encode(S.IM_END, parse_special=True)]
        self.first.script = self.first.scripts[0]
        done = {}

        def alpha():
            done["alpha"] = self.chat("alpha", max_tokens=200)
            done["alpha at"] = time.time()
        t = threading.Thread(target=alpha)
        t.start()
        self.assertTrue(until(lambda: self.svc.status.get("busy")))
        self.assertEqual(self.chat("beta"), (200, ("beta", "I am beta.")))
        t.join(30)
        self.assertEqual(done["alpha"], (200, ("alpha", "a" * 50)))            # whole, on alpha
        self.assertGreaterEqual(self.started[0][1], done["alpha at"] - 0.5)   # beta started after alpha's answer

    def test_a_request_for_the_loaded_model_behind_a_switch_gets_it_back(self):
        """alpha runs; a request for beta waits; then one naming alpha, the loaded model when it came: it waits behind
        beta's and is answered by alpha, switched back (found on hardware: it had no model to switch back to)."""
        self.svc.switch_on_request = True
        self.first.delay = 0.02
        self.first.scripts = [self.tok.encode("x</think>\n\n" + "a" * 50, parse_special=True)
                              + self.tok.encode(S.IM_END, parse_special=True)]
        self.first.script = self.first.scripts[0]
        got = {}

        def ask(key, model):
            got[key] = self.chat(model, max_tokens=200)
        threads = [threading.Thread(target=ask, args=("a1", "alpha"))]
        threads[0].start()
        self.assertTrue(until(lambda: self.svc.gate.users == 1))
        for key, model in (("b", "beta"), ("a2", "alpha")):
            threads.append(threading.Thread(target=ask, args=(key, model)))
            threads[-1].start()
            self.assertTrue(until(lambda n=len(threads) - 1: len(self.svc.gate._queue) == n))
        for t in threads:
            t.join(30)
        self.assertEqual((got["a1"][1][0], got["b"], got["a2"][0], got["a2"][1][0]),
                         ("alpha", (200, ("beta", "I am beta.")), 200, "alpha"))
        self.assertEqual([m for m, _ in self.started], ["beta", "alpha"])

    def test_a_switch_from_the_web_page_waits_for_the_answer_being_written(self):
        """#38 with the key off too: a request holds its model from its prompt to its answer, so the web page's switch
        (POST /api/models/load) waits for it instead of coming in between."""
        self.first.delay = 0.02
        self.first.scripts = [self.tok.encode("x</think>\n\n" + "a" * 50, parse_special=True)
                              + self.tok.encode(S.IM_END, parse_special=True)]
        self.first.script = self.first.scripts[0]
        done = {}

        def alpha():
            done["alpha"] = self.chat("alpha", max_tokens=200)
            done["alpha at"] = time.time()
        t = threading.Thread(target=alpha)
        t.start()
        self.assertTrue(until(lambda: self.svc.gate.users == 1))
        code, body = self.call("/api/models/load", {"model": "beta"})
        t.join(30)
        self.assertEqual((code, body["model"]["id"]), (200, "beta"))
        self.assertEqual(done["alpha"], (200, ("alpha", "a" * 50)))
        self.assertGreaterEqual(self.started[0][1], done["alpha at"] - 0.5)

    def test_messages_and_responses_go_through_the_same_switch(self):
        self.svc.switch_on_request = True
        code, body = self.call("/v1/messages", {"model": "beta", "max_tokens": 64,
                                                "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual((code, body["content"][-1]["text"]), (200, "I am beta."))
        code, body = self.call("/v1/responses", {"model": "alpha", "input": "hi"})
        self.assertEqual((code, body["output"][-1]["content"][0]["text"]), (200, "I am alpha."))
        self.assertEqual([m for m, _ in self.started], ["beta", "alpha"])

    def test_count_tokens_uses_the_named_models_tokenizer_without_loading_it(self):
        self.svc.switch_on_request = True
        body = {"messages": [{"role": "user", "content": "how many tokens is this?"}]}
        mine = self.call("/v1/messages/count_tokens", {**body, "model": "alpha"})[1]["input_tokens"]
        with mock.patch.object(S, "load_tokenizer", lambda p: Wide() if "beta" in str(p) else self.tok):
            other = self.call("/v1/messages/count_tokens", {**body, "model": "beta"})[1]["input_tokens"]
            kept = self.svc.counter
            self.call("/v1/messages/count_tokens", {**body, "model": "b2"})
            self.assertIs(self.svc.counter, kept)                              # the same one, not read again
        self.assertGreater(other, mine)
        self.assertEqual((self.started, self.svc.model), ([], "alpha"))        # beta's engine never started
        self.assertEqual((self.svc.prompts.entries, kept[1].prompts.entries), ([], []))   # a count keeps no prompt
        self.chat("beta")
        self.assertIsNone(self.svc.counter)                                    # dropped at the switch

    def test_v1_load_and_unload_take_another_installed_model(self):
        self.svc.switch_on_request = True
        code, body = self.call("/v1/unload", {"model": "beta"})
        self.assertEqual((code, body["status"]), (200, "not loaded"))
        code, body = self.call("/v1/load", {"model": "beta"})
        self.assertEqual((code, body["status"], body["model"]), (200, "loaded", "beta"))
        self.assertEqual(self.call("/v1/load", {"model": "nothing"})[0], 404)

    def test_the_settings_view_lists_the_key(self):
        from serve import runconfig
        self.assertIn("switch_on_request", [k["key"] for k in runconfig.view({}, self.a)["keys"]])


def until(cond, t=10.0):
    end = time.time() + t
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return cond()


class Start(unittest.TestCase):
    """main() with --engine strata as far as "ready": 0.1.42's line for the replicas' cards read `groups`, a name of
    start_model()'s, and every start of a real engine ended in a NameError."""

    def start(self, keys=None, argv=()):
        """main() for a run config with `keys`, stopped at once (Ctrl+C): (its output, the Service it served)."""
        real_sleep = time.sleep

        def sleep(s):                       # Ctrl+C in main()'s wait, real sleeps in the server's threads
            if threading.current_thread() is threading.main_thread():
                raise KeyboardInterrupt
            real_sleep(s)
        served = []
        real_serve = S.serve

        def serve_it(svc, host="127.0.0.1", port=0):
            served.append(svc)
            return real_serve(svc, host=host, port=port)
        with tempfile.TemporaryDirectory() as d:
            cfg = install(Path(d), "alpha", "qwen35moe", "a.gguf")
            cfg.write_text(json.dumps({**json.loads(cfg.read_text()), **(keys or {})}))
            tok = ByteTokenizer()
            out = io.StringIO()
            with mock.patch.object(sys, "argv", ["server.py", "--engine", "strata", "--config", str(cfg), "--port", "0",
                                                 *argv]), \
                    mock.patch.object(S, "load_tokenizer", lambda p: tok), \
                    mock.patch.object(S, "start_model", lambda cfg, tok, lazy=False:
                                      (Stopped(tok), None, S.sampling_defaults_from_config(cfg), None, None)), \
                    mock.patch.object(S, "serve", serve_it), \
                    mock.patch.object(S.time, "sleep", sleep), mock.patch.object(S.signal, "signal"), \
                    contextlib.redirect_stdout(out):
                self.assertEqual(S.main(), 0)
        return out.getvalue(), served[0]

    def test_main_reaches_ready(self):
        out, _ = self.start()
        self.assertIn("ready: http://127.0.0.1:0/v1", out)

    def test_the_config_settings_are_as_before(self):
        """#37 moved the model's settings into model_settings(): main() sets what it set before (0.1.44.1-poly.6)."""
        keys = {"drop_oldest": True, "truncate_middle": True, "preserve_thinking": True,
                "reasoning_close_retry": True, "fit_max_tokens": True,
                "reasoning_effort": "low", "codex_thread_titles": True, "codex_compaction_cache": True,
                "aliases": ["a1", "a2"], "anthropic_thinking": "on_request", "tool_call_recovery": True,
                "warm_start": True, "repeat_stop_tokens": 7, "reasoning_budget_tokens": 512,
                "reasoning_loop_recovery": True, "idle_unload_s": 60, "min_free_vram_mib": 1000, "before_load": "true",
                "before_load_timeout_s": 5, "before_load_ignore_failure": True, "before_load_strict": True,
                "memory_debug": True, "gpu": 0, "backend": "cuda", "sampling": {"temperature": 0.7}}
        out, svc = self.start(keys)
        got = {k: getattr(svc, k) for k in (
            "aliases", "anthropic_think_unasked", "backend", "before_load", "before_load_ignore_failure",
            "before_load_strict", "before_load_timeout_s", "codex_compaction_cache", "codex_thread_titles",
            "config_effort", "drop_oldest", "truncate_middle", "fit_max_tokens", "gpu_index", "gpu_indices", "idle_unload_s",
            "memory_debug", "min_free_vram_mib", "preserve_thinking", "reasoning_budget_tokens", "reasoning_close_retry",
            "reasoning_loop_recovery", "repeat_stop_tokens", "sampling_defaults", "tool_call_recovery", "warm_start")}
        self.assertEqual(got, {
            "aliases": ["a1", "a2"], "anthropic_think_unasked": False, "backend": "cuda", "before_load": "true",
            "before_load_ignore_failure": True, "before_load_strict": True, "before_load_timeout_s": 5.0,
            "codex_compaction_cache": True, "codex_thread_titles": True, "config_effort": "low", "drop_oldest": True,
            "truncate_middle": True,
            "fit_max_tokens": True, "gpu_index": 0, "gpu_indices": [0], "idle_unload_s": 60.0, "memory_debug": True,
            "min_free_vram_mib": 1000, "preserve_thinking": True, "reasoning_budget_tokens": 512,
            "reasoning_close_retry": True, "reasoning_loop_recovery": "recover", "repeat_stop_tokens": 7,
            "sampling_defaults": {"temperature": 0.7}, "tool_call_recovery": True, "warm_start": True})
        for line in ("[strata] thinking level: low", "[strata] model aliases: a1, a2",
                     "[strata] thinking budget: 512 tokens", "[strata] the model unloads after 60.0 s"):
            self.assertIn(line, out)

    def test_the_command_line_wins_and_is_kept_for_a_switch(self):
        out, svc = self.start({"idle_unload_s": 60, "min_free_vram_mib": 5},
                              ["--idle-unload", "5", "--fit-max-tokens", "--min-free-vram-mib", "77",
                               "--before-load", "echo hi", "--gpu", "1"])
        self.assertEqual((svc.idle_unload_s, svc.fit_max_tokens, svc.min_free_vram_mib, svc.before_load),
                         (5.0, True, 77, "echo hi"))
        self.assertEqual(svc.overrides, {"fit_max_tokens": True, "idle_unload_s": 5.0, "min_free_vram_mib": 77,
                                         "before_load": "echo hi"})
        self.assertEqual(svc.cfg_overrides, {"gpu": 1})

    def test_switch_on_request_from_the_config_or_the_command_line(self):
        """#38: off by default; the config's key or --switch-on-request turns it on, and the start says so."""
        out, svc = self.start()
        self.assertFalse(svc.switch_on_request)
        self.assertNotIn("switch_on_request", out)
        for keys, argv in (({"switch_on_request": True}, ()), ({}, ("--switch-on-request",))):
            out, svc = self.start(keys, argv)
            self.assertTrue(svc.switch_on_request)
            self.assertIn("[strata] switch_on_request: a request naming another installed model loads it (1 in "
                          "/v1/models: alpha)", out)
        with self.assertRaisesRegex(SystemExit, '"switch_on_request" must be true or false'):
            self.start({"switch_on_request": "yes"})

    def test_a_bad_value_still_stops_the_start(self):
        for keys, words in (({"repeat_stop_tokens": -1}, '"repeat_stop_tokens" must be a whole number'),
                            ({"idle_unload_s": "abc"}, '"idle_unload_s" must be a number of seconds')):
            with self.subTest(keys=keys), self.assertRaisesRegex(SystemExit, r"^\[strata\] config " + words):
                self.start(keys)


if __name__ == "__main__":
    unittest.main()
