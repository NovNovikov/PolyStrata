from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import os

import pytest

from serve.server_parts import http_api
from strata_control import engine_component as ec, hy4_flash, shape_engine as shape

GGUF = b"HY4_FLASH_EXPERT_HOST mode="
POLY = GGUF + b" HY4_FLASH_RESIDENT storage=full-ram"


def package(root, version, marker, *, dedicated=False, backend="cuda", reader=False):
    component = shape.component_id(shape.HY4_SHAPE) if dedicated else ec.COMPONENT_ID
    root = shape.root(shape.HY4_SHAPE, root) if dedicated else root
    folder = root / "engine" / f"{version}-{ec.host_platform()}-{backend}"
    folder.mkdir(parents=True)
    name = "strata.exe" if os.name == "nt" else "strata"
    exe = folder / name
    exe.write_bytes(marker)
    exe.chmod(0o755)
    info = {"schema_version": 1, "id": component, "version": version,
            "platform": ec.host_platform(), "backend": backend, "entrypoint": name,
            "files": [{"path": name, "bytes": len(marker), "sha256": hashlib.sha256(marker).hexdigest()}]}
    if reader:
        reader_file = folder / ("strata-vision.exe" if os.name == "nt" else "strata-vision")
        reader_file.write_bytes(b"vision")
        reader_file.chmod(0o755)
        info["files"].append({"path": reader_file.name, "bytes": 6, "sha256": hashlib.sha256(b"vision").hexdigest()})
    if dedicated:
        info["shape"] = shape.HY4_SHAPE
    (folder / ec.MANIFEST).write_text(json.dumps(info), encoding="utf-8")
    return exe


@pytest.fixture
def components(tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("an engine lookup tried to access the network")
    monkeypatch.setattr(ec, "detect_backend", lambda: ("cuda", "test"))
    monkeypatch.setattr(ec, "cuda_archs_present", lambda: ["sm_89"])
    monkeypatch.setattr(ec, "nvidia_driver_version", lambda: "599.1")
    monkeypatch.setattr(ec, "components_dir", lambda: tmp_path)
    monkeypatch.setattr("strata_control.updater.open_feed", no_network)
    monkeypatch.setattr("socket.create_connection", no_network)
    monkeypatch.delenv(ec.ENV_REQUIRE_SIGNED, raising=False)
    return tmp_path


def test_frozen_engine_status_ignores_new_stock_and_reuses_old_dedicated_package(components):
    package(components, "0.1.98", GGUF, dedicated=True)
    ctx = SimpleNamespace(components=components, hardware={"backend": "cuda"})
    feed = SimpleNamespace(shape_engines=[])
    for before in [None, "0.1.96"]:
        if before:
            installed = package(components, before, POLY, dedicated=True)
        else:
            installed = None
        status = "current" if before else "none-installed"
        decision = shape.decide_one(feed, ctx, shape.HY4_SHAPE)
        assert decision["status"] == status and decision["installed"] == before
        assert decision["offered"] is None and decision["download_bytes"] == 0
        applied = shape.update_one(ctx, feed, shape.HY4_SHAPE)
        assert applied["status"] == status and applied["installed_before"] == before and not applied["changed"]
        updated = shape.refresh(shape.HY4_SHAPE, "unused", components=components, hardware=ctx.hardware)
        assert updated["ok"] is bool(before) and updated["status"] == status and updated["version"] == before
        assert shape.ensure(shape.HY4_SHAPE, "unused", components=components, hardware=ctx.hardware, emit=lambda s: None) == installed
        assert shape.choose(feed, shape.HY4_SHAPE, ctx.hardware) == (None, [shape.HY4_FROZEN_NOTE])
        assert hy4_flash.installed_engine() == installed


@pytest.mark.parametrize("dedicated", [False, True])
def test_saved_component_config_filters_before_pin_or_version_selection(components, dedicated, capsys):
    stock = package(components, "0.1.98", GGUF, dedicated=dedicated)
    component = shape.component_id(shape.HY4_SHAPE) if dedicated else ec.COMPONENT_ID
    cfg = {"arch": "hy4-flash", "exe": f"component:{component}", "args": ["--native", "model.gguf"], "backend": "cuda"}
    with pytest.raises(SystemExit) as exc:
        http_api.with_component_engine(cfg)
    assert exc.value.code == 5
    assert "--engine-path" in capsys.readouterr().err
    assert http_api.with_component_engine({**cfg, "exe": str(stock)})["exe"] == str(stock)
    poly = package(components, "0.1.96", POLY, dedicated=dedicated)
    root = shape.root(shape.HY4_SHAPE, components) if dedicated else components
    if dedicated:
        state = root / ec.UPDATE_STATE
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(json.dumps({"engine": {"pinned": stock.parent.name}}), encoding="utf-8")
        assert ec.pinned_folder(root) == stock.parent.name
    assert http_api.with_component_engine(cfg)["exe"] == str(poly)
    from tools import calibrate
    from strata_control import calibration
    assert ec.expand(cfg["exe"], cfg) == str(poly)
    assert calibrate._resolve_exe(cfg["exe"], cfg) == str(poly)
    assert calibration._resolved(cfg["exe"], cfg, components / "run.json") == poly
    assert hy4_flash.installed_engine() == poly
    # Ordinary non-Hy4 launches still choose the newest generic engine.
    if not dedicated:
        assert http_api.with_component_engine({**cfg, "arch": "glimmer"})["exe"] == str(stock)


def test_stock_source_never_takes_precedence_over_a_retained_package(components, monkeypatch):
    terminal = components / "checkout" / "terminal"
    stock = terminal.parent / "engine" / "build" / ("strata.exe" if os.name == "nt" else "strata")
    stock.parent.mkdir(parents=True)
    stock.write_bytes(GGUF)
    stock.chmod(0o755)
    monkeypatch.delenv("STRATA_BIN", raising=False)
    assert hy4_flash.find_engine(SimpleNamespace(engine_path=""), terminal) is None
    poly = package(components, "0.1.96", POLY)
    assert hy4_flash.find_engine(SimpleNamespace(engine_path=""), terminal) == poly.resolve()
    assert hy4_flash.find_engine(SimpleNamespace(engine_path=str(stock)), terminal) == stock.resolve()
    stock.write_bytes(POLY)
    assert hy4_flash.find_engine(SimpleNamespace(engine_path=""), terminal) == stock.resolve()


def test_legacy_backend_packages_not_replaced_by_stock_and_need_the_correct_backend(components):
    package(components, "0.1.97", GGUF, dedicated=True)
    hip = package(components, "0.1.96", b"legacy Hy4.0", dedicated=True, backend="hip")
    assert shape.find(shape.HY4_SHAPE, components, backend="hip").exe == hip
    cfg = {"arch": "hy4flash", "exe": f"component:{shape.component_id(shape.HY4_SHAPE)}",
           "args": ["--native", "model.strata"], "backend": "hip"}
    assert http_api.with_component_engine(cfg)["exe"] == str(hip)
    with pytest.raises(shape.ShapeEngineMissing):
        shape.find(shape.HY4_SHAPE, components, backend="cuda")
    with pytest.raises(shape.ShapeEngineMissing):
        shape.find(shape.HY4_SHAPE, components, backend="hip", require_gguf=True)


def test_previous_stock_cuda_dedicated_version_cannot_shadow_our_cuda(components):
    stock = package(components, "0.1.96", GGUF, dedicated=True)
    poly = package(components, "0.1.96", POLY)
    assert hy4_flash.installed_engine() == poly
    cfg = {"arch": "hy4-flash", "exe": f"component:{shape.component_id(shape.HY4_SHAPE)}",
           "args": ["--native", "model.gguf", "--resident-experts-full-ram", "--cvec", "a.gguf"], "backend": "cuda"}
    with pytest.raises(SystemExit) as exc:
        http_api.with_component_engine(cfg)
    assert exc.value.code == 5
    cfg["exe"] = "component:strata-engine"
    assert http_api.with_component_engine(cfg)["exe"] == str(poly)
    cfg.update(exe=f"component:{shape.component_id(shape.HY4_SHAPE)}", arch="hy4flash", args=["--native", "model.strata"])
    assert http_api.with_component_engine(cfg)["exe"] == str(stock)


def test_stock_vision_helper_is_not_filtered_as_the_main_hy4_engine(components):
    stock = package(components, "0.1.98", GGUF, reader=True)
    poly = package(components, "0.1.96", POLY)
    reader = "component:strata-engine/strata-vision"
    cfg = {"arch": "hy4-flash", "exe": "component:strata-engine", "args": ["--native", "model.gguf"],
           "backend": "cuda", "vision": {"exe": reader}}
    assert ec.expand(cfg["exe"], cfg) == str(poly)
    assert ec.expand(reader, cfg) == str(ec.program_path(stock, "strata-vision"))
