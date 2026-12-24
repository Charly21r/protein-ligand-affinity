#!/usr/bin/env python3
"""Re-score existing GVP runs on slices of the test set defined by protein leakage.

The split-integrity check of 2026-12-23 found that 19% of LBA-30 test complexes
have a >= 90% identical protein in the training set (26 of them byte-identical).
Suppressing family identity should *help* where the protein is genuinely unseen
and *hurt* where it was memorisable, so pooling both populations can hide an
effect that acts in opposite directions on each. This splits them.

No GPU and no retraining: every per-complex prediction already exists on disk.

    .venv/bin/python scripts/stratify_by_identity.py

Writes ``results/tables/identity_strata_r_id30.csv`` (per run per slice) and
``identity_strata_paired_id30.csv`` (each arm vs the baseline, within slice).
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

from lba.eval.stats import paired_bootstrap_delta, pearson_ci  # noqa: E402

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
TABLES = PROJECT_ROOT / "results" / "tables"

# (name, low, high] on best identity to any training sequence. A test complex
# with no MMseqs2 hit at all is recorded as 0.0 by check_test_families.py, so it
# lands in 'clean' - which is the honest place for it.
SLICES = (
    ("clean", -0.01, 0.30),
    ("homolog", 0.30, 0.90),
    ("leaked", 0.90, 1.01),
)


def load_identity(path: pathlib.Path) -> pd.Series:
    """Best identity to train, per test pdb_id."""
    frame = pd.read_csv(path)
    return pd.Series(frame["fident"].to_numpy(), index=frame["query"], name="fident")


def load_run(run: str, identity: int) -> pd.DataFrame:
    """y_true and the seed-mean prediction column for one run."""
    path = TABLES / f"{run}_predictions_id{identity}.csv"
    if not path.exists():
        raise SystemExit(f"missing {path.relative_to(PROJECT_ROOT)}")
    frame = pd.read_csv(path)
    column = f"{run}_complex"
    if column not in frame.columns:
        raise SystemExit(f"{path.name} has no column {column!r}")
    return frame[["pdb_id", "y_true", column]].rename(columns={column: run})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identity", type=int, default=30, choices=[30, 60])
    parser.add_argument("--n-boot", type=int, default=3000)
    parser.add_argument(
        "--baseline", default="gvp", help="run name the arms are compared against"
    )
    parser.add_argument(
        "--runs", nargs="+",
        default=["gvp_adv0.1", "gvp_adv0.3", "gvp_adv1"],
        help="adversarial arms to compare against --baseline",
    )
    parser.add_argument(
        "--identity-table", type=pathlib.Path,
        default=TABLES / "check_test_vs_train_identity.csv",
    )
    parser.add_argument("--suffix", default="", help="appended to the output names")
    args = parser.parse_args()

    fident = load_identity(args.identity_table)

    runs = [args.baseline, *args.runs]
    merged = load_run(runs[0], args.identity)
    for run in runs[1:]:
        other = load_run(run, args.identity)
        merged = merged.merge(other.drop(columns="y_true"), on="pdb_id", how="inner")
    merged["fident"] = merged["pdb_id"].map(fident)

    missing = int(merged["fident"].isna().sum())
    if missing:
        print(f"  warning: {missing} test complexes absent from the identity table")
        merged = merged.dropna(subset=["fident"])

    print(f"{len(merged)} test complexes with predictions for all {len(runs)} runs")

    # ---------------------------------------------------- per-slice per-run r
    rows = []
    for name, low, high in SLICES:
        mask = (merged["fident"] > low) & (merged["fident"] <= high)
        subset = merged[mask]
        if subset.empty:
            continue
        for run in runs:
            ci = pearson_ci(subset["y_true"], subset[run])
            rows.append({
                "slice": name, "id_low": max(low, 0.0), "id_high": high,
                "n": len(subset), "run": run,
                "r": ci["r"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                "label_sd": float(subset["y_true"].std()),
            })
    per_slice = pd.DataFrame(rows)

    # -------------------------------------------- each arm vs baseline, paired
    paired_rows = []
    for name, low, high in SLICES:
        mask = (merged["fident"] > low) & (merged["fident"] <= high)
        subset = merged[mask]
        if len(subset) < 2:
            continue
        for run in args.runs:
            delta = paired_bootstrap_delta(
                subset["y_true"], subset[args.baseline], subset[run],
                metric="pearson_r", n_boot=args.n_boot,
            )
            paired_rows.append({
                "slice": name, "n": len(subset),
                "baseline": args.baseline, "arm": run, **delta,
            })
    paired = pd.DataFrame(paired_rows)

    # ------------------------------------- is this the ligand cut in disguise?
    tanimoto_path = TABLES / "analysis_predictions.csv"
    if tanimoto_path.exists():
        tan = pd.read_csv(tanimoto_path)[["pdb_id", "max_tanimoto_to_train"]]
        joined = merged.merge(tan, on="pdb_id", how="inner")
        if len(joined) > 2:
            rho = float(
                joined[["fident", "max_tanimoto_to_train"]].corr(method="spearman")
                .iloc[0, 1]
            )
            print(
                f"\nProtein identity vs ligand Tanimoto to train: "
                f"Spearman rho = {rho:+.3f} over {len(joined)} complexes"
            )
            print(
                "  (|rho| well below 0.3 means the protein and ligand leakage axes "
                "are\n   largely independent, so the existing "
                "analysis_*_stratified.csv tables\n   were not measuring protein "
                "leakage in disguise)"
            )

    print(f"\n{'=' * 78}\nTest r by best protein identity to train\n{'=' * 78}")
    print(
        per_slice.pivot(index="run", columns="slice", values="r")
        .reindex(runs).round(3).to_string()
    )
    print("\nslice sizes: " + ", ".join(
        f"{r['slice']} n={r['n']}" for _, r in per_slice.drop_duplicates("slice").iterrows()
    ))

    if not paired.empty:
        print(f"\n{'=' * 78}\nArm minus baseline, paired bootstrap within slice\n{'=' * 78}")
        for _, row in paired.iterrows():
            star = "*" if row["significant"] else " "
            print(
                f"  {row['slice']:<8} {row['arm']:<12} "
                f"delta r {row['delta']:+.3f} "
                f"[{row['ci_low']:+.3f}, {row['ci_high']:+.3f}] {star}"
            )
        print("\n  * = 95% CI excludes zero")

    TABLES.mkdir(parents=True, exist_ok=True)
    a = TABLES / f"identity_strata_r_id{args.identity}{args.suffix}.csv"
    b = TABLES / f"identity_strata_paired_id{args.identity}{args.suffix}.csv"
    per_slice.to_csv(a, index=False)
    paired.to_csv(b, index=False)
    print(f"\nWrote {a.relative_to(PROJECT_ROOT)}\n      {b.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
