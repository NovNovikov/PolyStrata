"""The former Hy4 freeze must not block current stock or local builds."""
from strata_control import hy4_flash, shape_engine

def test_upstream_gguf_is_eligible(monkeypatch):
    monkeypatch.setattr(hy4_flash, "runtime_capabilities", lambda _ : {"gguf"})
    assert hy4_flash.retained_component_engine("strata")

def test_missing_gguf_refused(monkeypatch):
    monkeypatch.setattr(hy4_flash, "runtime_capabilities", lambda _ : set())
    assert not hy4_flash.retained_component_engine("strata")
    assert hy4_flash.retained_component_engine("strata", require_gguf=False)

def test_old_auto_env_does_not_override_new_native_defaults(monkeypatch):
    cfg={"hy4_flash_runtime_defaults":{"WINDOW":"0","GRAPH":"1","EXPLICIT":"1"},"user_env":["EXPLICIT"]}
    env={"WINDOW":"0","GRAPH":"0","EXPLICIT":"1"}
    monkeypatch.delenv("WINDOW",raising=False)
    hy4_flash.repair_stale_dfly_window_environment(cfg,env)
    assert "WINDOW" not in env and env["GRAPH"]=="0" and env["EXPLICIT"]=="1"

def test_windows_explicit_dfly_window_graph_opt_out_reaches_child_env(monkeypatch):
    key="STRATA_HY4_FLASH_WINDOW_GRAPH"
    cfg={"hy4_flash_runtime_defaults":{key:"0"},"user_env":[key]}
    env={key:"0"}
    hy4_flash.repair_stale_dfly_window_environment(cfg,env)
    assert env[key]=="0"
    monkeypatch.setenv(key,"0")
    env={key:"1"}
    cfg={"hy4_flash_runtime_defaults":{key:"1"}}
    hy4_flash.repair_stale_dfly_window_environment(cfg,env)
    assert env[key]=="0"
