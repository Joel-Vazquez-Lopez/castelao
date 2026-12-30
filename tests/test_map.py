import numpy as np
import pytest

from layermap.map import LayerMap, select_targets
from layermap.report import load_map, save_map

PARTS = [(0, "attn"), (0, "mlp"), (1, "attn"), (1, "mlp")]


def make_map(**over):
    abl = {"gl_lang": np.array([1.0, 0.7, 0.1, 0.0]), "facts": np.array([1.0, 0.0, 0.1, 0.9])}
    kw = dict(model_id="org/model", revision="0123456789abcdef0123456789abcdef01234567", parts=PARTS,
              skills=["gl_lang", "facts"], ablation=abl,
              ablation_relative={k: v / 2 for k, v in abl.items()},
              ci_low={k: v - 0.1 for k, v in abl.items()}, ci_high={k: v + 0.1 for k, v in abl.items()},
              gradient={"gl_lang": np.array([2.0, 1.5, 1.0, 0.8]), "facts": np.array([1.0, 1.0, 1.1, 1.9])},
              stability={"gl_lang": 0.9, "facts": 0.3}, agreement={"gl_lang": 0.8, "facts": float("nan")},
              n_items={"gl_lang": 200, "facts": 200})
    kw.update(over)
    return LayerMap(**kw)


def test_select_targets_prefers_specific():
    # part (0,attn) is high on gl_lang AND on facts; (0,mlp) moderately high on gl_lang only.
    assert select_targets(make_map(), "gl_lang", 1) == [(0, "mlp")]
    assert select_targets(make_map(), "facts", 1) == [(1, "mlp")]


def test_unknown_skill_raises():
    with pytest.raises(ValueError, match="reasoning"):
        select_targets(make_map(), "reasoning", 2)


def test_json_roundtrip(tmp_path):
    m = make_map()
    back = load_map(save_map(m, tmp_path)["json"])
    assert (back.model_id, back.revision, back.parts, back.skills) == (m.model_id, m.revision, m.parts, m.skills)
    for field in ("ablation", "ablation_relative", "ci_low", "ci_high", "gradient"):
        for s in m.skills:
            assert np.allclose(getattr(back, field)[s], getattr(m, field)[s])
    assert back.stability == m.stability and back.n_items == m.n_items
    assert np.isnan(back.agreement["facts"])


def test_filename_has_revision(tmp_path):
    paths = save_map(make_map(), tmp_path)
    assert paths["json"].name == "org__model@0123456789ab.json"


def test_png_and_md_written(tmp_path):
    paths = save_map(make_map(), tmp_path)
    assert paths["png"].stat().st_size > 0
    md = paths["md"].read_text()
    assert "gl_lang" in md and "unstable: add items" in md


def test_no_gradient_map_saves(tmp_path):
    m = make_map(gradient={}, agreement={"gl_lang": float("nan"), "facts": float("nan")})
    assert load_map(save_map(m, tmp_path)["json"]).gradient == {}
