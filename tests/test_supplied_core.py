"""The supplied file must stay exactly as it was handed out."""

import hashlib
from pathlib import Path

SUPPLIED_SHA256 = "35e05284eb554b818345b8683769913d7921302636efbdabadbc6a6c59867d4d"


def test_lab08_core_is_unchanged():
    data = (Path(__file__).resolve().parents[1] / "lab08_core.py").read_bytes()
    assert hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() == SUPPLIED_SHA256
