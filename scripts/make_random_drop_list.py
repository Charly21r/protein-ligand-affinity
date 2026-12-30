#!/usr/bin/env python3
"""Size-matched random drop list: the control arm for the leakage ablation.

Removing the leak sources from the training set changes two things at once --
the leakage *and* the training set size. Without a control, a drop in test r is
uninterpretable: it could be the memorisation going away, which is the finding,
or just less data, which is nothing. This script writes a list of the same
number of training complexes chosen at random, so a third arm can separate them.

Reading the result: the real-drop arm minus the random-drop arm is the leakage
effect; the random-drop arm minus the baseline is the data-volume effect. If the
random arm moves as much as the real one, the experiment says nothing about
leakage and the notebook should say so.

**Stratification.** By default the sample is stratified by affinity decile, so
the control cannot accidentally remove the easy or hard tail and manufacture a
difference the real drop set does not have. ``--uniform`` turns that off; at
~75/3507 (2%) uniform sampling is defensible, but the stratified version costs
nothing and removes the argument.

The seed is fixed and the output is meant to be committed. A control you cannot
regenerate is not a control.

Usage::

    python scripts/make_random_drop_list.py --match data/splits/leaky_train_vs_test_id30.csv
    python scripts/make_random_drop_list.py --n 100 --seed 1
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

SPLITS = PROJECT_ROOT / "data" / "splits"

from lba.data.lba import DEFAULT_CACHE, DEFAULT_RAW, load_records  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--match", type=pathlib.Path, default=None,
        help="the real drop list whose size to match (reads its row count)",
    )
    parser.add_argument("--n", type=int, default=None,
                        help="explicit size, instead of --match")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--uniform", action="store_true",
                        help="plain uniform sample instead of affinity-stratified")
    parser.add_argument("--deciles", type=int, default=10)
    parser.add_argument("--identity", type=int, default=30, choices=[30, 60])
    parser.add_argument("--root", type=pathlib.Path, default=DEFAULT_RAW)
    parser.add_argument("--cache-dir", type=pathlib.Path, default=DEFAULT_CACHE)
    parser.add_argument(
        "--exclude", type=pathlib.Path, default=None,
        help="ids to keep OUT of the control, normally the real drop list, so "
             "the two arms remove disjoint complexes",
    )
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    if (args.match is None) == (args.n is None):
        print("error: pass exactly one of --match or --n", file=sys.stderr)
        return 1

    def read_ids(path: pathlib.Path) -> list[str]:
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        frame = pd.read_csv(path)
        column = next(
            (c for c in ("train_id", "pdb_id", "id") if c in frame.columns), None
        )
        if column is None:
            raise SystemExit(
                f"error: {path} has no 'train_id'/'pdb_id'/'id' column "
                f"(found {list(frame.columns)})"
            )
        return frame[column].astype(str).tolist()

    if args.match is not None:
        matched_ids = read_ids(args.match)
        n = len(matched_ids)
        print(f"matching {args.match} : {n} ids")
    else:
        matched_ids = []
        n = args.n

    # Affinities come from the same loader the training script uses, so the
    # deciles are the deciles of the actual training distribution.
    # load_records returns LigandRecord dataclasses (pdb_id, smiles, label), and
    # it drops complexes with no SMILES -- so this pool is very slightly smaller
    # than the set of built graphs. That is harmless here: the control only needs
    # to be a random sample of training complexes, not of exactly the same list.
    records = load_records(
        "train", root=args.root, identity=args.identity, cache_dir=args.cache_dir
    )
    label_column = "label"
    frame = pd.DataFrame(
        [{"pdb_id": str(r.pdb_id), label_column: float(r.label)} for r in records]
    )

    excluded = set(matched_ids)
    if args.exclude is not None:
        excluded |= set(read_ids(args.exclude))
    pool = frame[~frame["pdb_id"].isin(excluded)]
    print(f"train complexes: {len(frame)}   eligible pool: {len(pool)} "
          f"(excluded {len(frame) - len(pool)})")

    if n > len(pool):
        print(f"error: asked for {n} ids from a pool of {len(pool)}", file=sys.stderr)
        return 1

    rng = np.random.default_rng(args.seed)

    if args.uniform:
        chosen = pool.sample(n=n, random_state=args.seed)
        strategy = "uniform"
    else:
        # Proportional allocation across affinity deciles, with the remainder
        # handed to the largest strata so the total is exactly n.
        pool = pool.assign(
            decile=pd.qcut(pool[label_column], args.deciles, labels=False, duplicates="drop")
        )
        sizes = pool.groupby("decile").size()
        exact = sizes / sizes.sum() * n
        take = np.floor(exact).astype(int)
        remainder = n - int(take.sum())
        if remainder:
            order = (exact - take).sort_values(ascending=False).index[:remainder]
            take.loc[order] += 1
        parts = [
            group.sample(n=int(take.loc[decile]), random_state=int(rng.integers(1 << 31)))
            for decile, group in pool.groupby("decile")
            if take.loc[decile] > 0
        ]
        chosen = pd.concat(parts)
        strategy = f"stratified by {args.deciles} affinity deciles"

    chosen = chosen.sort_values("pdb_id")
    print(f"\nsampling: {strategy}, seed {args.seed}  -> {len(chosen)} ids")
    print(f"  affinity mean  control {chosen[label_column].mean():.3f}  "
          f"vs train {frame[label_column].mean():.3f}")
    print(f"  affinity sd    control {chosen[label_column].std():.3f}  "
          f"vs train {frame[label_column].std():.3f}")

    if matched_ids:
        overlap = set(chosen["pdb_id"]) & set(matched_ids)
        print(f"  overlap with the real drop set: {len(overlap)}"
              f"{'  OK' if not overlap else '  <-- should be 0'}")

    out_path = args.out or (SPLITS / f"random_drop_n{n}_seed{args.seed}.csv")
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    chosen.rename(columns={"pdb_id": "train_id"})[["train_id", label_column]].to_csv(
        out_path, index=False
    )

    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(json.dumps(
        {
            "n": n,
            "seed": args.seed,
            "strategy": strategy,
            "matched_against": str(args.match) if args.match else None,
            "identity": args.identity,
        },
        indent=2,
    ))

    print(f"\nWrote {out_path.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {meta_path.relative_to(PROJECT_ROOT)}")
    print("\nCommit both: a control you cannot regenerate is not a control.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
