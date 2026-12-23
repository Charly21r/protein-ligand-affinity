#!/usr/bin/env python3
"""Post-hoc family probe on a frozen encoder.

Answers the question training-time ``disc_acc`` cannot: is protein-family
information still *present* in the encoder, or was it only hidden from the one
discriminator the encoder trained against? Each selected checkpoint is frozen,
the pooled embedding ``z`` is extracted for every labelled training complex, and
a fresh classifier is cross-validated on it (see
``lba.eval.probes.family_probe``). The protocol and the pass threshold are fixed
in notebook.md under "Post-hoc family probe" - read that before interpreting
anything this prints.

The baseline encoder is the reference, not chance. Pocket geometry is largely
determined by the family, so a GVP trained with no adversary decodes family well
above the null; the adversary's job is to lower that.

Run the baseline first, then each sweep value::

    .venv/bin/python scripts/probe_families.py \\
        --checkpoint-dir results/checkpoints/gvp_e120_p30 --tag baseline
    .venv/bin/python scripts/probe_families.py \\
        --checkpoint-dir results/checkpoints/gvp_adv0.3 --tag adv0.3

Each call appends to ``results/tables/family_probe_id30.csv``, keyed on the tag,
so the comparison table accumulates across runs instead of being overwritten.

Architecture flags mirror ``train_gvp.py`` and only have to match the saved
state dict; ``load_state_dict`` is strict, so a mismatch raises rather than
quietly loading a different model.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd
import torch

SCRIPTS = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS.parent / "src"))

from lba.data.families import DEFAULT_LABELS, MASK, load_family_labels  # noqa: E402
from lba.data.graph import build_split_graphs  # noqa: E402
from lba.data.lba import DEFAULT_CACHE, DEFAULT_RAW  # noqa: E402
from lba.eval.probes import family_probe  # noqa: E402
from train_gvp import make_model  # noqa: E402

PROJECT_ROOT = SCRIPTS.parent
OUT = PROJECT_ROOT / "results" / "tables"

# The split the labels exist for. Family labels are train-only by construction:
# the 30% identity split means no test protein joins a training cluster, so
# there is no test-set counterpart to this probe. See notebook.md.
PROBE_SPLIT = "train"


@torch.no_grad()
def extract_embeddings(model, loader, device) -> tuple[np.ndarray, list[str]]:
    """Pooled graph embeddings for one split, with their ``pdb_id``s.

    ``model.eval()`` matters here beyond the usual reason: with dropout active
    the embedding of a complex is a random variable, and the probe would be
    measuring the noise as much as the representation. The loader must not
    shuffle, so the rows line up with the ids - though the ids are returned and
    joined on anyway rather than trusted positionally.
    """
    model.eval()
    embeddings, ids = [], []
    for batch in loader:
        batch = batch.to(device)
        _, z = model(batch, return_z=True)
        embeddings.append(z.float().cpu().numpy())
        ids.extend(batch.pdb_id)
    return np.concatenate(embeddings), [str(i) for i in ids]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=pathlib.Path,
        required=True,
        help="directory holding seed<N>/best.pt, e.g. results/checkpoints/gvp_adv0.3",
    )
    parser.add_argument(
        "--tag",
        required=True,
        help="label for this encoder in the output table, e.g. 'baseline' or 'adv0.3'",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--classifiers",
        nargs="+",
        default=["logistic", "mlp"],
        choices=["logistic", "mlp"],
        help="both by default: linear decodability and decodability at all",
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--family-labels", type=pathlib.Path, default=DEFAULT_LABELS)
    parser.add_argument("--identity", type=int, default=30, choices=[30, 60])
    parser.add_argument("--root", type=pathlib.Path, default=DEFAULT_RAW)
    parser.add_argument("--cache-dir", type=pathlib.Path, default=DEFAULT_CACHE)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--hidden-scalar", type=int, default=100)
    parser.add_argument("--hidden-vector", type=int, default=16)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--pocket-cutoff", type=float, default=8.0)
    parser.add_argument("--edge-cutoff", type=float, default=5.0)
    parser.add_argument("--n-rbf", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--size-control",
        action="store_true",
        help=(
            "also probe family from graph size alone (n_nodes, n_edges). The "
            "control for this project's standing confound: if size decoded "
            "family as well as z does, the encoder's score would say nothing "
            "about protein chemistry. Encoder-independent, so run it once."
        ),
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help="output CSV (default results/tables/family_probe_id<identity>.csv)",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"device: {device}")
    print(f"encoder: {args.checkpoint_dir}  (tag '{args.tag}')")

    label_path = args.family_labels
    if not label_path.is_absolute():
        label_path = PROJECT_ROOT / label_path
    labels = load_family_labels(label_path)

    from torch_geometric.loader import DataLoader

    graphs = build_split_graphs(
        PROBE_SPLIT,
        root=args.root,
        identity=args.identity,
        cache_dir=args.cache_dir,
        pocket_cutoff=args.pocket_cutoff,
        edge_cutoff=args.edge_cutoff,
        n_rbf=args.n_rbf,
    )
    loader = DataLoader(
        graphs,
        batch_size=args.batch_size,
        shuffle=False,  # rows must line up with pdb_id
        num_workers=args.num_workers,
    )
    print(f"  {PROBE_SPLIT} split: {len(graphs)} graphs")

    rows = []
    for seed in args.seeds:
        best_path = args.checkpoint_dir / f"seed{seed}" / "best.pt"
        if not best_path.exists():
            raise SystemExit(f"missing {best_path}")
        state = torch.load(best_path, map_location=device, weights_only=False)
        model = make_model(args, args.n_rbf).to(device)
        model.load_state_dict(state["model"])
        print(f"\nseed {seed}: best.pt epoch {state['epoch']}")

        z, ids = extract_embeddings(model, loader, device)

        # Join on pdb_id and drop the masked tail. Masked complexes have no
        # label to predict, so they cannot take part in the probe; they are not
        # a separate "other" class (see notebook.md, 2026-10-29: an "other"
        # class would be 55.7% of the data and the probe could score well on it
        # without learning anything about families).
        family_ids = np.array([labels.get(i, MASK) for i in ids])
        labelled = family_ids != MASK
        print(
            f"  z: {z.shape[1]}-dim, {int(labelled.sum())} of {len(ids)} complexes "
            f"labelled ({labelled.mean():.1%})"
        )
        if labelled.sum() < args.n_splits:
            raise SystemExit("too few labelled complexes to cross-validate")

        for classifier in args.classifiers:
            scores = family_probe(
                z[labelled],
                family_ids[labelled],
                classifier=classifier,
                n_splits=args.n_splits,
                seed=seed,
            )
            rows.append({"tag": args.tag, "seed": seed, "epoch": state["epoch"], **scores})
            print(
                f"  {classifier:<9} balanced acc {scores['bal_acc']:.3f} "
                f"(sd {scores['bal_acc_sd']:.3f})  "
                f"null {scores['null_bal_acc']:.3f}  floor {scores['balanced_floor']:.3f}  "
                f"| plain acc {scores['acc']:.3f}, majority floor "
                f"{scores['majority_floor']:.3f}"
            )

    if args.size_control:
        # Does the pocket-size confound (2026-09-24) already explain family?
        # Same pipeline, same folds, two features instead of 200.
        size = np.array(
            [[g.num_nodes, g.edge_index.shape[1]] for g in graphs], dtype=float
        )
        control_ids = [str(g.pdb_id) for g in graphs]
        control_families = np.array([labels.get(i, MASK) for i in control_ids])
        control_labelled = control_families != MASK
        print("\nsize control (n_nodes, n_edges; no encoder):")
        for classifier in args.classifiers:
            scores = family_probe(
                size[control_labelled],
                control_families[control_labelled],
                classifier=classifier,
                n_splits=args.n_splits,
                seed=0,
            )
            rows.append({"tag": "size_control", "seed": 0, "epoch": -1, **scores})
            print(
                f"  {classifier:<9} balanced acc {scores['bal_acc']:.3f} "
                f"(sd {scores['bal_acc_sd']:.3f})  null {scores['null_bal_acc']:.3f}"
            )

    frame = pd.DataFrame(rows)

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = args.out or OUT / f"family_probe_id{args.identity}.csv"
    if out_path.exists():
        # Accumulate across encoders, replacing only this tag's rows, so the
        # baseline does not have to be re-probed for every sweep value.
        existing = pd.read_csv(out_path)
        existing = existing[~existing["tag"].isin(frame["tag"].unique())]
        frame = pd.concat([existing, frame], ignore_index=True)
    frame.to_csv(out_path, index=False)

    print(f"\n{'=' * 78}\nFamily decodability from the frozen encoder\n{'=' * 78}")
    summary = frame.groupby(["tag", "classifier"]).agg(
        bal_acc=("bal_acc", "mean"),
        bal_acc_sd=("bal_acc", "std"),
        null=("null_bal_acc", "mean"),
        acc=("acc", "mean"),
        n_seeds=("seed", "nunique"),
    )
    print(summary.round(3).to_string())

    # The pass threshold from notebook.md, evaluated here so it cannot drift:
    # the probe must fall at least halfway from the baseline encoder to the
    # empirical null. Only computable once the baseline has been probed.
    if "baseline" in frame["tag"].unique() and args.tag != "baseline":
        print(f"\n{'-' * 78}\nAgainst the baseline encoder (threshold: halfway to the null)")
        for classifier in frame["classifier"].unique():
            subset = frame[frame["classifier"] == classifier]
            base = subset[subset["tag"] == "baseline"]["bal_acc"].mean()
            null = subset[subset["tag"] == "baseline"]["null_bal_acc"].mean()
            here = subset[subset["tag"] == args.tag]["bal_acc"].mean()
            if not np.isfinite([base, null, here]).all():
                continue
            target = null + 0.5 * (base - null)
            removed = (base - here) / (base - null) if base > null else float("nan")
            verdict = "meets threshold" if here <= target else "does NOT meet threshold"
            print(
                f"  {classifier:<9} baseline {base:.3f} -> {args.tag} {here:.3f}  "
                f"(null {null:.3f}, target <= {target:.3f})  "
                f"{removed:.0%} of the gap closed - {verdict}"
            )
        print(
            "\nThe r criterion is the other half of the threshold and is not checked\n"
            "here: test r must stay within 2 sigma (~0.04) of the baseline's 0.515.\n"
            "A probe drop with an r collapse is not success - see notebook.md."
        )

    shown = out_path.resolve()
    if shown.is_relative_to(PROJECT_ROOT):
        shown = shown.relative_to(PROJECT_ROOT)
    print(f"\nWrote {shown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
