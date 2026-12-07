#!/usr/bin/env python3
"""One-click entry point for N-best edit voting / filtering with CoEdIT.

Run from PyCharm (right-click -> Run 'main') or from a shell.

Interactive correction (default): type any word or sentence, CoEdIT produces 4 beams, the beams vote
on edits and the corrected text is printed. Needs torch + transformers; the model
grammarly/coedit-large (~3 GB) is downloaded on first use.

    .venv/bin/python main.py                              # interactive: type text, empty line / Ctrl-D quits
    .venv/bin/python main.py --text "She go to school yesterday ."
    .venv/bin/python main.py --mode filter --tau 0.6      # filtering instead of voting, stricter threshold

Benchmark replay on the stored beams (no model needed):

    .venv/bin/python main.py --benchmark                  # all 3 datasets, tau=0.5, T=0.1
    .venv/bin/python main.py --benchmark --sets conll14 --taus 0.4 0.5 0.6 --temperatures 0.1 0.3
    .venv/bin/python main.py --benchmark --fast           # whitespace tokens, no spaCy (smoke test only)

Benchmark outputs go to runs/main/<dataset>/ so the historical files in results/outputs/ are never overwritten.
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
MODEL_ID = "grammarly/coedit-large"
NO_SPACE_BEFORE = {".", ",", "!", "?", ";", ":", ")", "]", "}", "%", "'s", "'re", "'ve", "'ll", "'d", "'m", "n't"}
NO_SPACE_AFTER = {"(", "[", "{", "$"}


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


# ------------------------------------------------------------------------------- interactive correction


def detokenize(tokens: list[str], known: dict[tuple[str, ...], str]) -> str:
    """Text for a token list: the exact input/beam string when the result equals one of them, else a join."""
    if tuple(tokens) in known:
        return known[tuple(tokens)]
    out = ""
    for i, tok in enumerate(tokens):
        if i and tok not in NO_SPACE_BEFORE and tokens[i - 1] not in NO_SPACE_AFTER:
            out += " "
        out += tok
    return out


class Corrector:
    """CoEdIT beams -> edit voting/filtering -> corrected text, for arbitrary input."""

    def __init__(self, tau: float, temperature: float, mode: str, beams: int) -> None:
        for sub in ("implementation", "experiments"):
            if str(ROOT / sub) not in sys.path:
                sys.path.insert(0, str(ROOT / sub))
        try:
            from model_inference.seq2seq_backend import Seq2SeqBackend
            import torch  # noqa: F401
        except ImportError as exc:
            sys.exit(f"Interactive mode needs torch and transformers ({exc}). Install them with:\n"
                     "  .venv/bin/python -m pip install torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu\n"
                     "  .venv/bin/python -m pip install transformers==5.20.2 sentencepiece==0.2.2\n"
                     "or replay the stored beams with: main.py --benchmark")
        from common import featurize, tokenize
        from gecalgo.voting import consensus_correction, hypothesis_weights

        self.tokenize, self.featurize = tokenize, featurize
        self.vote, self.weights = consensus_correction, hypothesis_weights
        self.tau, self.temperature, self.mode, self.beams = tau, temperature, mode, beams
        print(f"Loading {MODEL_ID} (first run downloads ~3 GB) ...", flush=True)
        self.backend = Seq2SeqBackend(MODEL_ID, prompt_style="coedit")
        print(f"Model ready in {self.backend.load_s:.0f}s.", flush=True)

    def correct(self, text: str, show_beams: bool = True) -> str:
        nb = self.backend.nbest([text], num_beams=self.beams, num_return=self.beams)[0]
        src_tok, *hyp_tok = self.tokenize([text, *nb.hypotheses])
        feats = self.featurize([src_tok, *hyp_tok])
        res = self.vote(feats[0], feats[1:], nb.scores, tau=self.tau, temperature=self.temperature,
                        restrict_to_top1=(self.mode == "filter"))
        known = {tuple(t): h for t, h in zip(hyp_tok, nb.hypotheses)}
        known[tuple(src_tok)] = text
        output = detokenize(res.tokens, known)

        if show_beams:
            print(f"  beams (weight = softmax(score / T), T={self.temperature:g}):")
            for k, (h, w) in enumerate(zip(nb.hypotheses, self.weights(nb.scores, self.temperature)), 1):
                print(f"    {k}. w={w:.2f}  {h}")
            print(f"  edits (keep if support >= tau={self.tau:g}, mode={self.mode}):")
            if not res.support:
                print("    (no beam proposed any change)")
            for key, sup in sorted(res.support.items(), key=lambda kv: -kv[1]):
                e = res.candidates[key]
                mark = "KEEP" if e in res.kept else "drop"
                print(f"    {mark} {sup:.2f}  {' '.join(e.orig) or '∅'} -> {' '.join(e.cor) or '∅'}")
        return output


def interactive(args: argparse.Namespace) -> None:
    corrector = Corrector(args.tau, args.temperature, args.mode, args.beams)
    if args.text:
        for text in args.text:
            print(f"\nINPUT : {text}")
            print(f"OUTPUT: {corrector.correct(text, show_beams=not args.quiet)}")
        return
    print("\nType a word or sentence to correct (empty line or Ctrl-D to quit).")
    while True:
        try:
            text = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            break
        print(f"OUTPUT: {corrector.correct(text, show_beams=not args.quiet)}")


# ------------------------------------------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--benchmark", action="store_true", help="replay stored beams on the datasets instead of interactive mode")
    p.add_argument("--mode", choices=["vote", "filter", "both"], default=None,
                   help="interactive: vote (default) or filter; benchmark: vote, filter or both (default)")

    g = p.add_argument_group("interactive correction")
    g.add_argument("--text", nargs="+", help="correct these texts and exit instead of prompting")
    g.add_argument("--tau", type=float, default=0.5, help="support threshold (default 0.5)")
    g.add_argument("--temperature", type=float, default=0.1, help="softmax temperature for beam weights (default 0.1)")
    g.add_argument("--beams", type=int, default=4, help="beam size = number of voting hypotheses (default 4)")
    g.add_argument("--quiet", action="store_true", help="print only the corrected text, not beams and edits")

    b = p.add_argument_group("benchmark replay (--benchmark)")
    b.add_argument("--sets", nargs="+", choices=SETS, default=SETS)
    b.add_argument("--taus", nargs="+", type=float, default=[0.5])
    b.add_argument("--temperatures", nargs="+", type=float, default=[0.1])
    b.add_argument("--uniform", action="store_true", help="also run uniform beam weights")
    b.add_argument("--fast", action="store_true", help="whitespace tokens, no spaCy; NOT benchmark-comparable")
    b.add_argument("--out", type=Path, default=ROOT / "runs" / "main", help="output root (default runs/main)")
    b.add_argument("--examples", type=int, default=3, help="example sentences to print per dataset")
    args = p.parse_args()

    if not args.benchmark:
        if args.mode == "both":
            p.error("--mode both is only for --benchmark; use vote or filter")
        args.mode = args.mode or "vote"
        interactive(args)
        return

    args.mode = args.mode or "both"
    for name in args.sets:
        out_dir = args.out / name
        print(f"\n>>> Running {name} -> {out_dir}")
        run_dataset(name, args, out_dir)
        summarise(name, out_dir, args.examples)
    print(f"\nDone. Outputs in {args.out}")


if __name__ == "__main__":
    main()
