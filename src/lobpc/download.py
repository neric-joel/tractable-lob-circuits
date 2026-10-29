"""Download the FI-2010 files used by the experiments (NoAuction, DecPre, CF_7 setup).

Only the four files needed are fetched (about 0.95 GB unpacked) instead of the full
31.8 GB archive. Usage: ``python -m lobpc.download --out data/raw``.
"""

from __future__ import annotations

import argparse
import io
import shutil
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from .data import TEST_FILES, TRAIN_FILE

KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/ulfricirons/fi-2010/"
PREFIX = "BenchmarkDatasets/NoAuction/3.NoAuction_DecPre/"


def remote_path(name: str) -> str:
    sub = "NoAuction_DecPre_Training" if name.startswith("Train") else "NoAuction_DecPre_Testing"
    return f"{PREFIX}{sub}/{name}"


def fetch(name: str, out_dir: Path) -> Path:
    target = out_dir / name
    if target.exists() and target.stat().st_size > 0:
        print(f"[skip] {name}")
        return target
    url = KAGGLE + urllib.parse.quote(remote_path(name), safe="")
    print(f"[get ] {name}")
    with urllib.request.urlopen(url, timeout=600) as resp:
        payload = resp.read()
    if payload[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            member = next(m for m in zf.namelist() if m.endswith(name))
            with zf.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
    else:
        target.write_bytes(payload)
    return target


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in (TRAIN_FILE, *TEST_FILES):
        p = fetch(name, out)
        print(f"       {p} ({p.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
