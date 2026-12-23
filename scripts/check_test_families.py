#!/usr/bin/env python3
"""Check whether test complexes join training clusters?

Two *different* questions hide behind it

**Q1 - split integrity.** Is any test sequence >= 30% identical to any training
sequence? ATOM3D's LBA-30 split says no, by construction. If hits appear, the
honest reading is usually not "the split is broken" but "sequence identity
depends on how you compute it" - MMseqs2's alignment identity with a coverage
cutoff is not the same quantity ATOM3D clustered on. So this reports the
*distribution* of each test sequence's best identity to the training set, not a
pass/fail, and a handful of borderline hits is a caveat to document rather than
a result to panic about.

**Q2 - the Phase 5 blocker.** Do any test complexes map into the 20 labelled
families? The discriminator is trained on training-set family labels only. If no
test complex belongs to one of those 20 families, then the per-family error
breakdown planned for Phase 5 *cannot* use this grouping on the test set and
needs a different one. That is a planning fact worth knowing before the analysis
is written, which is why it was flagged as blocking.

Needs MMseqs2 on PATH (``conda install -c bioconda mmseqs2``, or on Colab
``apt-get install -y mmseqs2``). Nothing here touches the GPU or the model, so
it runs anywhere in a couple of minutes.

Usage::

    python scripts/check_test_families.py
    python scripts/check_test_families.py --query-split val   # same check for val
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
SPLITS = PROJECT_ROOT / "data" / "splits"
OUT = PROJECT_ROOT / "results" / "tables"

# mmseqs writes tabular hits; these are the fields the two questions need.
FORMAT = "query,target,fident,alnlen,qcov,tcov,evalue,bits"
COLUMNS = FORMAT.split(",")


def read_fasta(path: pathlib.Path) -> dict[str, str]:
    """``{id: sequence}``. Ids are taken up to the first whitespace."""
    records: dict[str, str] = {}
    key = None
    chunks: list[str] = []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if key is not None:
                records[key] = "".join(chunks)
            key = line[1:].split()[0]
            chunks = []
        elif line.strip():
            chunks.append(line.strip())
    if key is not None:
        records[key] = "".join(chunks)
    return records


def write_fasta(records: dict[str, str], path: pathlib.Path) -> None:
    with path.open("w") as handle:
        for key, sequence in records.items():
            handle.write(f">{key}\n{sequence}\n")


def easy_search(
    mmseqs: str,
    query: pathlib.Path,
    target: pathlib.Path,
    tmp: pathlib.Path,
    sensitivity: float,
    coverage: float,
    evalue: float,
) -> pd.DataFrame:
    """All hits, unfiltered by identity - the filtering happens in pandas.

    ``--min-seq-id`` is deliberately *not* passed: thresholding inside mmseqs
    would throw away exactly the near-30% hits whose distribution is the point
    of Q1. A permissive e-value and max sensitivity are used for the same
    reason, since a 30%-identity match is a weak hit that a default search
    would miss.
    """
    # mmseqs does not create its tmp directory's parents, so make them here.
    tmp.mkdir(parents=True, exist_ok=True)
    out = tmp / "hits.m8"
    command = [
        mmseqs, "easy-search", str(query), str(target), str(out), str(tmp / "work"),
        "--format-output", FORMAT,
        "-s", str(sensitivity),
        "-c", str(coverage),
        "--cov-mode", "0",
        "-e", str(evalue),
        "--max-seqs", "5000",
        "--threads", "4",
        "-v", "1",
    ]
    subprocess.run(command, check=True)
    if not out.exists() or out.stat().st_size == 0:
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(out, sep="\t", names=COLUMNS)


def best_per_query(hits: pd.DataFrame, queries: list[str]) -> pd.DataFrame:
    """One row per query sequence with its best identity, zero-filled if no hit.

    Zero-filling matters: a query with no hit at all is evidence *for* the split
    holding, and dropping it would bias the reported distribution upward.
    """
    if hits.empty:
        best = pd.DataFrame({"query": [], "fident": [], "target": []})
    else:
        best = hits.loc[hits.groupby("query")["fident"].idxmax()][
            ["query", "fident", "target", "qcov", "alnlen"]
        ]
    frame = pd.DataFrame({"query": queries}).merge(best, on="query", how="left")
    frame["fident"] = frame["fident"].fillna(0.0)
    frame["target"] = frame["target"].fillna("(no hit)")
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-split", default="test", choices=["test", "val"])
    parser.add_argument("--identity", type=float, default=0.30,
                        help="the split's identity threshold, for reporting")
    parser.add_argument("--coverage", type=float, default=0.8,
                        help="-c for mmseqs; alignment must cover this fraction")
    parser.add_argument("--sensitivity", type=float, default=7.5)
    parser.add_argument("--evalue", type=float, default=10.0)
    parser.add_argument("--labels", type=pathlib.Path,
                        default=SPLITS / "train_families.csv")
    parser.add_argument("--mmseqs", default="mmseqs")
    args = parser.parse_args()

    if shutil.which(args.mmseqs) is None:
        print(
            f"error: '{args.mmseqs}' not on PATH.\n"
            "  conda install -c bioconda mmseqs2    (local)\n"
            "  apt-get install -y mmseqs2           (Colab)",
            file=sys.stderr,
        )
        return 1

    query_path = SPLITS / f"{args.query_split}_seqs.fasta"
    train_path = SPLITS / "train_seqs.fasta"
    for path in (query_path, train_path, args.labels):
        if not path.exists():
            print(f"error: missing {path}", file=sys.stderr)
            return 1

    queries = list(read_fasta(query_path))
    labels = pd.read_csv(args.labels)
    labelled = labels[labels.family_id >= 0]
    # One representative per family; make_family_labels.py guarantees 20 of them.
    family_of_rep = (
        labelled[["cluster_rep", "family_id"]].drop_duplicates()
        .set_index("cluster_rep")["family_id"].to_dict()
    )

    print(f"query: {args.query_split} ({len(queries)} sequences)")
    print(f"train: {len(read_fasta(train_path))} sequences")
    print(f"families: {len(family_of_rep)} representatives\n")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)

        # ---- Q1: split integrity, against every training sequence ----
        print("=" * 72)
        print(f"Q1  best identity of each {args.query_split} sequence to the TRAIN set")
        print("=" * 72)
        q1_hits = easy_search(
            args.mmseqs, query_path, train_path, tmp / "q1",
            args.sensitivity, args.coverage, args.evalue,
        )
        q1 = best_per_query(q1_hits, queries)
        over = q1[q1.fident >= args.identity]
        print(f"  sequences with any hit at all : {(q1.fident > 0).sum()} / {len(q1)}")
        print(f"  sequences >= {args.identity:.0%} identity    : {len(over)} / {len(q1)}")
        print("  best-identity distribution:")
        print(q1.fident.describe(percentiles=[0.5, 0.9, 0.99]).to_string())
        if len(over):
            print(f"\n  the {min(len(over), 10)} highest:")
            print(over.nlargest(10, "fident").to_string(index=False))
            print(
                "\n  NOTE: these are MMseqs2 alignment identities at "
                f"-c {args.coverage}, not the quantity ATOM3D clustered on. "
                "Document as a caveat; do not conclude the split is broken."
            )

        # ---- Q2: do query complexes map into the 20 labelled families? ----
        print("\n" + "=" * 72)
        print(f"Q2  do {args.query_split} complexes fall into the 20 labelled families?")
        print("=" * 72)
        train_seqs = read_fasta(train_path)
        missing = [r for r in family_of_rep if r not in train_seqs]
        if missing:
            print(f"  warning: {len(missing)} representatives absent from the train fasta")
        reps_path = tmp / "family_reps.fasta"
        write_fasta(
            {r: train_seqs[r] for r in family_of_rep if r in train_seqs}, reps_path
        )
        q2_hits = easy_search(
            args.mmseqs, query_path, reps_path, tmp / "q2",
            args.sensitivity, args.coverage, args.evalue,
        )
        q2 = best_per_query(q2_hits, queries)
        assigned = q2[q2.fident >= args.identity].copy()
        print(f"  sequences mapping into a labelled family: {len(assigned)} / {len(q2)}")
        if len(assigned):
            assigned["family_id"] = assigned["target"].map(family_of_rep)
            print("\n  per-family counts:")
            print(assigned.family_id.value_counts().sort_index().to_string())
            print(
                f"\n  => Phase 5 CAN group {len(assigned)} {args.query_split} complexes "
                "by training family. The rest need a separate bucket."
            )
        else:
            print(
                "\n  => no overlap, as the 30% split predicts. Phase 5's per-family\n"
                "     breakdown needs a DIFFERENT grouping for the test set: cluster\n"
                "     the test proteins among themselves, or group by a split-\n"
                "     independent label (EC number, Pfam, ligand scaffold)."
            )

    OUT.mkdir(parents=True, exist_ok=True)
    q1_out = OUT / f"check_{args.query_split}_vs_train_identity.csv"
    q2_out = OUT / f"check_{args.query_split}_vs_families.csv"
    q1.to_csv(q1_out, index=False)
    q2.to_csv(q2_out, index=False)
    print(f"\nWrote {q1_out.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {q2_out.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
