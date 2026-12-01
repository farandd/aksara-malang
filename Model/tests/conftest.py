"""Konfigurasi pytest: tambahkan src/ ke sys.path dan helper impor modul berawalan angka."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))


def load_module(filename: str):
    spec = importlib.util.spec_from_file_location(filename.replace(".py", "").replace("0", "m0", 1), SRC / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def std():
    return load_module("01_standardize.py")


@pytest.fixture(scope="session")
def split_mod():
    return load_module("03_dedup_split.py")
