"""Wrapper 1-perintah di root folder proyek (memanggil kode/main.py)."""
from __future__ import annotations

import sys
from pathlib import Path

KODE_DIR = Path(__file__).resolve().parent / "kode"
if str(KODE_DIR) not in sys.path:
    sys.path.insert(0, str(KODE_DIR))

from main import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
