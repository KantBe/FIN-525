from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run_step(script: Path) -> None:
    if not script.exists():
        raise FileNotFoundError(f"Missing script: {script}")

    print(f"\n[PIPELINE] Running: {script.name}")
    subprocess.run([sys.executable, str(script)], check=True, cwd=str(PROJDIR))


def pick_make_results_script(projdir: Path) -> Path:
    # Prefer make_results_mt.py if present, else fallback to make_results_mt_2.py
    candidates = [
        projdir / "make_results_mt.py",
        projdir / "make_results_mt_2.py",
        projdir / "make_results.py",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "Could not find a make_results script. Looked for: make_results_mt.py, make_results_mt_2.py, make_results.py"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo mode: use make_results_demo.py instead of the full make_results script.",
    )
    args = parser.parse_args()

    PROJDIR = Path(__file__).resolve().parent

    if args.demo:
        make_results = PROJDIR / "make_results_demo.py"
    else:
        make_results = pick_make_results_script(PROJDIR)

    steps = [
        make_results,
        PROJDIR / "simple_strat.py",
        PROJDIR / "pair_dislocation.py",
        PROJDIR / "pair_dislocation_advanced.py",
    ]

    print("[PIPELINE] Steps:")
    for s in steps:
        print("  -", s.name)
    print(f"[PIPELINE] Demo mode: {args.demo}")

    for s in steps:
        run_step(s)

    print("\n[PIPELINE] Done.")
