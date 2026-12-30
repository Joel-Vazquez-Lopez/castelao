import pytest

from scripts.train_text import CANARY_ID, clean_and_split

GRAMS = {tuple("a b c d e f g h i j k l m".split())}


def test_split_drops_overlaps_and_short_lines():
    lines = ["Ola."] + ["Esta frase é bastante longa para quedar no corpus final, " + str(k) for k in range(10)]
    lines += ["a b c d e f g h i j k l m n o p", "Gústame traballar moito pola mañá."]
    train, held, dropped = clean_and_split(lines, GRAMS, {"gústame traballar moito pola mañá."}, n_train=6,
                                           n_heldout=3, seed=0)
    assert len(train) == 6 and len(held) == 3 and not set(train) & set(held)
    assert dropped == {"short": 1, "benchmark": 1, "probe": 1}
    assert all("a b c d e" not in t and "Gústame" not in t for t in train + held)


def test_split_refuses_canary():
    with pytest.raises(ValueError, match="canary"):
        clean_and_split([f"Unha liña cun retranca:canary:{CANARY_ID} dentro."], set(),
                        set(), 1, 0, 0)


def test_split_says_when_too_few():
    with pytest.raises(ValueError, match="only"):
        clean_and_split(["Esta é unha frase o bastante longa."] * 1, set(), set(), 5, 5, 0)


def test_canary_is_read_from_the_one_place_that_holds_it():
    from pathlib import Path

    from scripts.train_text import CANARY_ID

    root = Path(__file__).resolve().parent.parent
    sh = (root / "scripts" / "check_canary.sh").read_text()
    assert f'CANARY_ID="{CANARY_ID}"' in sh
    for py in [p for d in ("scripts", "tests", "layermap", "castelao", "probes") for p in (root / d).glob("*.py")]:
        assert CANARY_ID not in py.read_text(encoding="utf-8"), py.name   # the repo guard must stay green
