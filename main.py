#!/usr/bin/env python3
"""One-click entry point: run N-best edit voting / filtering on the stored CoEdIT beams.

Run from PyCharm (right-click -> Run 'main') or from a shell:

    .venv/bin/python main.py                              # all 3 datasets, tau=0.5, T=0.1
    .venv/bin/python main.py --sets conll14 --taus 0.4 0.5 0.6 --temperatures 0.1 0.3
    .venv/bin/python main.py --fast                       # whitespace tokens, no spaCy (smoke test only)

Outputs go to runs/main/<dataset>/ so the historical files in results/outputs/ are never overwritten.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SETS = ["bea19dev", "conll14", "jfleg"]


def run_dataset(name: str, args: argparse.Namespace, out_dir: Path) -> None:
    cmd = [sys.executable, str(ROOT / "experiments" / "run_voting_filtering.py"),
           "--set", name, "--mode", args.mode, "--out-dir", str(out_dir),
           "--taus", *map(str, args.taus), "--temperatures", *map(str, args.temperatures)]
    if args.uniform:
        cmd.append("--uniform")
    if args.fast:
        cmd += ["--whitespace", "--no-features"]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "implementation")}
    subprocess.run(cmd, check=True, cwd=ROOT, env=env)


def summarise(name: str, out_dir: Path, examples: int) -> None:
    info = json.loads((out_dir / "voting_filtering_run.json").read_text(encoding="utf-8"))
    print(f"\n=== {name}: {info['size']} sentences ===")
    print(f"{'config':<34}{'changed':>9}{'ms/sent':>10}")
    for c in info["configurations"]:
        print(f"{c['config']:<34}{c['sentences_changed']:>9}{c['ms_per_sentence']:>10.2f}")

    if examples <= 0 or not info["configurations"]:
        return
    first = info["configurations"][0]["config"]
    shown = 0
    print(f"\nExamples from {first}:")
    with (out_dir / f"{first}.edits.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if not rec["kept"]:
                continue
            print(f"  SRC: {rec['source']}")
            print(f"  OUT: {rec['output']}")
            for e in rec["kept"]:
                print(f"       {' '.join(e['original']) or '∅'} -> {' '.join(e['replacement']) or '∅'}"
                      f"  (support {e['support']:.2f})")
            shown += 1
            if shown >= examples:
                break


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="+", choices=SETS, default=SETS)
    p.add_argument("--mode", choices=["vote", "filter", "both"], default="both")
    p.add_argument("--taus", nargs="+", type=float, default=[0.5])
    p.add_argument("--temperatures", nargs="+", type=float, default=[0.1])
    p.add_argument("--uniform", action="store_true", help="also run uniform beam weights")
    p.add_argument("--fast", action="store_true", help="whitespace tokens, no spaCy; NOT benchmark-comparable")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "main", help="output root (default runs/main)")
    p.add_argument("--examples", type=int, default=3, help="example sentences to print per dataset")
    args = p.parse_args()

    for name in args.sets:
        out_dir = args.out / name
        print(f"\n>>> Running {name} -> {out_dir}")
        run_dataset(name, args, out_dir)
        summarise(name, out_dir, args.examples)
    print(f"\nDone. Outputs in {args.out}")


if __name__ == "__main__":
    main()
