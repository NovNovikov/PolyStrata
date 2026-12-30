import argparse
import shlex
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from strata_cli.launch import cmd, settings


@pytest.mark.parametrize("family,model", [("qwen", "Qwen4"), ("qwen4-35b-a3b", "Compact"), ("nemochonk", "Compact")])
@pytest.mark.parametrize("resident,grow", [(4096, True), (0, False), (None, None)])
def test_copyable_non_hy4_command_round_trips_kv_memory_controls(family, model, resident, grow):
    ap = argparse.ArgumentParser()
    cmd.add_parsers(ap.add_subparsers(dest="cmd"))
    selected = settings.LaunchSettings(family=family, model=model, kv_resident=resident, kv_grow=grow)
    args = ap.parse_args(shlex.split(settings.flags_text(selected))[1:])
    assert args.kv_resident == resident
    assert args.kv_grow is grow


def test_retained_hy4_does_not_advertise_unsupported_kv_memory_controls():
    selected = settings.LaunchSettings(family="hy4-flash", model="Q4_K_M", kv_resident=0, kv_grow=False)
    text = settings.flags_text(selected)
    assert "--kv-resident" not in text and "--no-kv-grow" not in text
    catalog = Mock()
    catalog.computer.return_value = SimpleNamespace(raw={})
    with pytest.raises(ValueError, match="not available for the retained Hy4.1"):
        cmd.apply_defaults(selected, catalog)
