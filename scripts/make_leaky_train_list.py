#!/usr/bin/env python3
"""Build the list of TRAINING complexes whose protein also sits in the test set.

Needs MMseqs2 on PATH. No GPU, no model; runs in a couple of minutes.

Usage::

    python scripts/make_leaky_train_list.py
    python scripts/make_leaky_train_list.py --min-identity 0.70   # sensitivity
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import sys
import tempfile

import pandas as pd

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
SPLITS = PROJECT_ROOT / "data" / "splits"
OUT = PROJECT_ROOT / "results" / "tables"

# Reuse the search and fasta helpers rather than reimplementing them: the point
# is that this runs the *same* search as the Q1 check, in the other direction.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from check_test_families import easy_search, best_per_query, read_fasta  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-identity", type=float, default=0.90,
                        help="a train complex is a leak source at or above this")
    # These four match check_test_families.py and should not be changed without
    # changing them there too; see the module docstring.
    parser.add_argument("--coverage", type=float, default=0.8)
    parser.add_argument("--sensitivity", type=float, default=7.5)
    parser.add_argument("--evalue", type=float, default=10.0)
    parser.add_argument("--mmseqs", default="mmseqs")
    parser.add_argument("--target-split", default="test", choices=["test", "val"])
    parser.add_argument(
        "--forward-table", type=pathlib.Path, default=None,
        help="the test->train table to cross-check against "
             "(default: results/tables/check_<target-split>_vs_train_identity.csv)",
    )
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    if shutil.which(args.mmseqs) is None:
        print(
            f"error: '{args.mmseqs}' not on PATH.\n"
            "  conda install -c bioconda mmseqs2    (local)\n"
            "  apt-get install -y mmseqs2           (Colab)",
            file=sys.stderr,
        )
        return 1

    train_path = SPLITS / "train_seqs.fasta"
    target_path = SPLITS / f"{args.target_split}_seqs.fasta"
    for path in (train_path, target_path):
        if not path.exists():
            print(f"error: missing {path}", file=sys.stderr)
            return 1

    train_ids = list(read_fasta(train_path))
    target_ids = list(read_fasta(target_path))
    print(f"query : train ({len(train_ids)} sequences)")
    print(f"target: {args.target_split} ({len(target_ids)} sequences)")
    print(f"cutoff: fident >= {args.min_identity:.2f}\n")

    with tempfile.TemporaryDirectory() as tmpdir:
        hits = easy_search(
            args.mmseqs, train_path, target_path, pathlib.Path(tmpdir) / "rev",
            args.sensitivity, args.coverage, args.evalue,
        )

    # One row per TRAINING complex, zero-filled where there is no hit at all.
    best = best_per_query(hits, train_ids).rename(
        columns={"query": "train_id", "target": "target_hit"}
    )
    leaky = best[best.fident >= args.min_identity].sort_values(
        "fident", ascending=False
    )

    # ---- the distribution, so the empty band can be re-checked from this side
    print("=" * 72)
    print("best identity of each TRAINING sequence to the target split")
    print("=" * 72)
    bands = [(0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]
    no_hit = int((best.fident == 0).sum())
    print(f"  no hit at -c {args.coverage}      : {no_hit}")
    for low, high in bands:
        n = int(((best.fident > max(low, 1e-9)) & (best.fident < high)).sum())
        # The 70-90% band is empty from the test side (2026-12-23), which is what
        # makes the cutoff insensitive. From the train side it is nearly empty,
        # so a few entries here are expected and only a large count would mean
        # the threshold is doing real work.
        flag = "   <-- near-empty band, check" if (low, high) == (0.7, 0.9) and n else ""
        print(f"  {low:.0%}-{high if high <= 1 else 1:.0%}{'':>14}: {n}{flag}")
    print(f"\n  leak sources (>= {args.min_identity:.0%}): {len(leaky)} / {len(best)}")

    # ---- cross-checks against the forward table -------------------------
    forward_path = args.forward_table or (
        OUT / f"check_{args.target_split}_vs_train_identity.csv"
    )
    if forward_path.exists():
        forward = pd.read_csv(forward_path)
        fwd_leaked = forward[forward.fident >= args.min_identity]
        fwd_targets = set(fwd_leaked["target"]) - {"(no hit)"}
        fwd_queries = set(fwd_leaked["query"])

        print("\n" + "=" * 72)
        print(f"cross-check against {forward_path.name}")
        print("=" * 72)

        # 1. every best-hit winner from the forward search must be in the set
        missing_winners = sorted(fwd_targets - set(leaky.train_id))
        print(f"  forward best-hit train ids      : {len(fwd_targets)}")
        print(f"  ... of those, absent from drop set: {len(missing_winners)}"
              f"{'  ' + ', '.join(missing_winners) if missing_winners else '  OK'}")

        # 2. every leaked target complex must be reachable from the drop set.
        # This has to read the FULL hit list, not leaky["target_hit"]: that
        # column is one best hit per training complex, so 99 rows can name at
        # most 99 test complexes and many name the same one. Checking against it
        # reports a spurious shortfall -- the same best-hit collapse this whole
        # script exists to undo, made a second time on the other axis.
        reached = (
            set(hits[hits.fident >= args.min_identity]["target"])
            if not hits.empty else set()
        )
        unreached = sorted(fwd_queries - reached)
        print(f"  leaked {args.target_split} complexes          : {len(fwd_queries)}")
        print(f"  ... not hit by any dropped train : {len(unreached)}"
              f"{'  ' + ', '.join(unreached[:10]) if unreached else '  OK'}")
        if unreached:
            print("    (alignment is not perfectly symmetric under query/target\n"
                  "     swap; investigate before trusting the set)")

        # 3. the drop set must be bigger than the forward table implies
        if len(leaky) <= len(fwd_targets):
            print(f"\n  WARNING: drop set ({len(leaky)}) is no larger than the "
                  f"forward best-hit count ({len(fwd_targets)}).\n"
                  "    That is the failure mode this script exists to avoid -- "
                  "check the query/target order.")
    else:
        print(f"\n  note: {forward_path} not found, cross-checks skipped")

    # ---- write -----------------------------------------------------------
    OUT.mkdir(parents=True, exist_ok=True)
    SPLITS.mkdir(parents=True, exist_ok=True)
    out_path = args.out or (SPLITS / f"leaky_train_vs_{args.target_split}_id30.csv")
    leaky.to_csv(out_path, index=False)

    hits_path = OUT / f"leaky_train_vs_{args.target_split}_all_hits.csv"
    if not hits.empty:
        audit = hits[hits.fident >= args.min_identity]
        audit.to_csv(hits_path, index=False)
    else:
        pd.DataFrame(columns=hits.columns).to_csv(hits_path, index=False)

    print(f"\nWrote {out_path.relative_to(PROJECT_ROOT)}  ({len(leaky)} train ids)")
    print(f"Wrote {hits_path.relative_to(PROJECT_ROOT)}  (audit trail, all hits)")
    print("\nFeed the first file to train_gvp.py --drop-train once that flag exists.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
