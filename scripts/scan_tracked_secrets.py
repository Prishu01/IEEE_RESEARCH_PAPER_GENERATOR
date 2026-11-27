"""
Repository Hygiene & Secret Scanner
────────────────────────────────────
Checks every git-tracked file for accidental API keys (`gsk_`, `AIza`, `sk-`),
MongoDB credentials (`mongodb+srv://`), or untracked-intended result/env files.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SECRET_PATTERNS = [
    ("gsk_", re.compile(r"gsk_[A-Za-z0-9_\-]*")),
    ("AIza", re.compile(r"AIza[0-9A-Za-z_\-]*")),
    ("sk-", re.compile(r"\bsk-[A-Za-z0-9_\-]+")),
    ("mongodb+srv://", re.compile(r"mongodb\+srv://[^\s'\"`)]+")),
]
SUSPICIOUS_FILES = re.compile(r"(?:^\.env$|\.log$|_audit\.json$|_results\.json$|calibration_scores\.json$|live_eval_.*\.json$)")


def main() -> int:
    tracked = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    suspicious = [f for f in tracked if SUSPICIOUS_FILES.search(Path(f).name)]
    print(f"Scanned {len(tracked)} git-tracked files:")
    print(f"Suspicious tracked files matching .env/.log/audit/results: {suspicious}")

    hits = 0
    for rel in tracked:
        p = ROOT / rel
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            for label, rx in SECRET_PATTERNS:
                for m in rx.finditer(line):
                    val = m.group(0)
                    masked = val[:10] + ("..." + val[-4:] if len(val) > 14 else "")
                    print(f"  {rel}:{lineno} [{label}] len={len(val)} {masked}")
                    hits += 1
    print(f"Total pattern matches across tracked files: {hits}")
    return 1 if suspicious else 0


if __name__ == "__main__":
    raise SystemExit(main())
