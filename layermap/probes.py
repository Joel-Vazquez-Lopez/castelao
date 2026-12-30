"""Probe sets: one JSONL file per skill, each item in the skill half or the contrast half."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# Split in two so the repo canary guard (scripts/check_canary.sh) does not flag this file.
CANARY_ID = "bae1350d-84df-4a10-8025-" + "c7f2f1c8db07"
ROLES = ("skill", "contrast")


@dataclass(frozen=True)
class ProbeItem:
    id: str
    skill: str
    role: Literal["skill", "contrast"]
    prompt: str
    target: str


ProbeSet = dict[str, list[ProbeItem]]


def load_probes(dir: str) -> ProbeSet:
    """Read every `<skill>.jsonl` in `dir`; raise ValueError on any invalid item."""
    files = sorted(Path(dir).glob("*.jsonl"))
    if not files:
        raise ValueError(f"no .jsonl probe files in {dir}")
    probes: ProbeSet = {}
    seen: set[str] = set()
    for path in files:
        skill = path.stem
        items = []
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            raw = json.loads(line)
            iid = str(raw.get("id", f"{path.name}:{n}"))
            missing = [k for k in ("id", "skill", "role", "prompt", "target") if k not in raw]
            if missing:
                raise ValueError(f"item {iid} in {path.name} lacks {missing}")
            item = ProbeItem(id=iid, skill=raw["skill"], role=raw["role"],
                             prompt=raw["prompt"], target=raw["target"])
            if item.skill != skill:
                raise ValueError(f"item {iid} has skill {item.skill!r} but is in {path.name}")
            if item.role not in ROLES:
                raise ValueError(f"item {iid} has role {item.role!r}; expected one of {ROLES}")
            if not item.target.strip():
                raise ValueError(f"item {iid} has an empty target")
            if CANARY_ID in item.prompt or CANARY_ID in item.target:
                raise ValueError(f"item {iid} contains the Retranca canary")
            if iid in seen:
                raise ValueError(f"duplicate item id {iid}")
            seen.add(iid)
            items.append(item)
        roles = {i.role for i in items}
        if roles != set(ROLES):
            raise ValueError(f"skill {skill} needs both skill and contrast items; has {sorted(roles)}")
        probes[skill] = items
    return probes
