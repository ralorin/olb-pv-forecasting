from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

PKG = Path(__file__).resolve().parent.parent
CONFIG = PKG / "configs" / "data.yaml"

_VAR = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


def _expand(value: str) -> str:
    value = _VAR.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), value)
    return os.path.expanduser(value)


@lru_cache
def load(path: str | None = None) -> dict:
    cfg = yaml.safe_load(Path(path or os.environ.get("PVF_CONFIG", CONFIG)).read_text())
    p = cfg["paths"]
    p["data"] = Path(_expand(p["data"]))
    p["results"] = Path(_expand(p["results"]))
    p["plants"] = PKG / "configs" / "plants.json"
    return cfg


def data_dir(*parts) -> Path:
    return load()["paths"]["data"].joinpath(*map(str, parts))


def results_dir(*parts) -> Path:
    return load()["paths"]["results"].joinpath(*map(str, parts))


def folds(include_long: bool = False) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    ev = load()["evaluation"]
    out = [(f"f{i}", pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")) for i, (a, b) in enumerate(ev["folds"])]
    if include_long:
        a, b = ev["long_block"]
        out.append(("long", pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")))
    return out


def regime(name: str) -> dict:
    return dict(load()["regimes"][name], name=name)
