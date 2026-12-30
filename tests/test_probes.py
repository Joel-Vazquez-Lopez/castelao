import json
import shutil
from pathlib import Path

import pytest

from layermap.probes import ProbeItem, load_probes

FIX = Path(__file__).parent / "fixtures" / "probes"
from layermap.probes import CANARY_ID as CANARY


def _copy(tmp_path):
    d = tmp_path / "p"
    shutil.copytree(FIX, d)
    return d


def _append(path, **item):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


def test_loads_fixture():
    probes = load_probes(str(FIX))
    assert set(probes) == {"gl_lang", "es_lang"}
    for items in probes.values():
        assert {i.role for i in items} == {"skill", "contrast"}
        assert all(isinstance(i, ProbeItem) for i in items)


def test_rejects_empty_target(tmp_path):
    d = _copy(tmp_path)
    _append(d / "gl_lang.jsonl", id="bad-1", skill="gl_lang", role="skill", prompt="x", target="   ")
    with pytest.raises(ValueError, match="bad-1"):
        load_probes(str(d))


def test_rejects_missing_role_half(tmp_path):
    d = tmp_path / "p"
    d.mkdir()
    _append(d / "solo.jsonl", id="s1", skill="solo", role="skill", prompt="", target="abc")
    with pytest.raises(ValueError, match="solo"):
        load_probes(str(d))


def test_rejects_canary(tmp_path):
    d = _copy(tmp_path)
    _append(d / "gl_lang.jsonl", id="can-1", skill="gl_lang", role="skill", prompt="", target=f"text {CANARY}")
    with pytest.raises(ValueError, match="can-1"):
        load_probes(str(d))


def test_rejects_duplicate_ids(tmp_path):
    d = _copy(tmp_path)
    _append(d / "es_lang.jsonl", id="gl_lang-s0", skill="es_lang", role="skill", prompt="", target="abc")
    with pytest.raises(ValueError, match="gl_lang-s0"):
        load_probes(str(d))
