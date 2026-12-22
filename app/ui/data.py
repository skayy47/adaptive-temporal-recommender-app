"""Cached readers of the frozen results (the app never recomputes official numbers)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "results" / "metrics"


def mdir(dataset: str) -> Path:
    return METRICS / dataset


def has_run(dataset: str) -> bool:
    return (mdir(dataset) / "run_info.json").exists()


@st.cache_data(show_spinner=False)
def run_info(dataset: str) -> dict:
    return json.loads((mdir(dataset) / "run_info.json").read_text(encoding="utf8"))


@st.cache_data(show_spinner=False)
def csv(dataset: str, name: str) -> pd.DataFrame:
    f = mdir(dataset) / name
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def table(name: str) -> pd.DataFrame:
    f = ROOT / "results" / "tables" / name
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


@st.cache_data(show_spinner=False)
def extra_json(dataset: str, name: str) -> dict:
    f = mdir(dataset) / "extra" / name
    return json.loads(f.read_text(encoding="utf8")) if f.exists() else {}


def grid_with_params(df: pd.DataFrame) -> pd.DataFrame:
    """Expand the JSON `params` column into separate columns."""
    if df.empty:
        return df
    p = pd.json_normalize(df["params"].map(json.loads).tolist())
    return pd.concat([df.reset_index(drop=True), p], axis=1)
