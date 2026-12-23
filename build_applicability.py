"""Measure where the deployed model can be trusted and write the files the web app uses to label its predictions.

    python build_applicability.py                                   # writes DTI_MLP/applicability.npz and .json
    python build_applicability.py --plot docs/applicability.png     # also draws the figure used in the README

What it does
  1. Rebuilds the train/validation/test split exactly as train_mlp.py does and stops unless the model's RMSE on the
     rebuilt test pairs equals the one in DTI_MLP/metrics.json. That proves the split is the one the model was
     trained on, so "training drug" below really means a drug the model has seen.
  2. Finds, for every held-out pair, the most similar training drug (Tanimoto similarity of Morgan fingerprints)
     and whether the protein sequence was in training, with the same code the web app runs (applicability.py).
  3. Groups the held-out pairs by the level they get (inside / edge / outside) and measures the model's error in
     each group. Stops if the thresholds no longer separate the groups, e.g. after retraining.
  4. Writes the fingerprints and hashes of the training data and the measured errors.

Run it again after every retraining: tests/test_applicability.py fails while the files describe another model.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.model_selection import train_test_split

import applicability

RDLogger.DisableLog("rdApp.*")

# Round numbers read off the error-versus-similarity curve (see the README). The checks below fail if a retrained
# model no longer shows the same ordering, which is the signal to look at the curve again.
CLOSE = 0.7
FAR = 0.5
MIN_STEP = 1.1          # each level must be at least 10% worse than the one before
CENSOR = 5.0            # pKd of a label that only says "Kd above 10 uM"
BIN_EDGES = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.0001)


def load_pairs(path):
    """The same table train_mlp.py trains on: one row per drug-protein pair, pKd = 9 - log10(Kd in nM)."""
    df = pd.read_csv(path, index_col=0)[["Drug", "Target", "Y"]].dropna()
    df = df[(df.Y >= 0.001) & (df.Y <= 1_000_000)]
    df["pKd"] = 9 - np.log10(df.Y)
    df = df.groupby(["Drug", "Target"], as_index=False).agg(pKd=("pKd", "mean"))
    return df.reset_index(drop=True)


def split_pairs(df, seed):
    """Random 70/10/20 split of train_mlp.py."""
    trv, te = train_test_split(df.index, test_size=0.2, random_state=seed)
    tr, va = train_test_split(trv, test_size=0.125, random_state=seed)
    return df.loc[tr], df.loc[va], df.loc[te]


def predict_pairs(predictor, sub):
    """The model's pKd for every row of `sub`, computed in one batch the way train_mlp.py scores its test set."""
    import torch
    from dti_mlp import morgan_features, protein_features
    drugs = {s: morgan_features(Chem.MolFromSmiles(s)) for s in sub.Drug.unique()}
    proteins = {t: protein_features(t) for t in sub.Target.unique()}
    x = np.stack([np.concatenate([drugs[d], proteins[t]]) for d, t in zip(sub.Drug, sub.Target)]).astype(np.float32)
    x = np.clip((x - predictor.mu) / predictor.sd, -5, 5).astype(np.float32)
    with torch.no_grad():
        return predictor.net(torch.from_numpy(x)).squeeze(1).numpy() + predictor.ymu


def training_arrays(train):
    """Training drugs (sorted SMILES, fingerprints as CSR arrays) and the hashes of the training proteins."""
    smiles = sorted(train.Drug.unique())
    indptr, chunks, empty = [0], [], 0
    for s in smiles:
        bits = applicability.morgan_bits(Chem.MolFromSmiles(s))
        empty += len(bits) == 0
        chunks.append(bits)
        indptr.append(indptr[-1] + len(bits))
    indices = np.concatenate(chunks).astype(np.uint16)
    keys = sorted({applicability.protein_key(t) for t in train.Target.unique()})
    return smiles, np.array(indptr, dtype=np.int32), indices, np.frombuffer(b"".join(keys), np.uint8).reshape(-1, 20), empty


def rmse(errors):
    return float(np.sqrt(np.mean(np.square(errors)))) if len(errors) else float("nan")


def bootstrap_ci(errors, rng, reps=1000):
    """95% interval of the RMSE from resampling the pairs."""
    if len(errors) < 2:
        return [float("nan"), float("nan")]
    sq = np.square(errors)
    out = np.empty(reps)
    for i in range(0, reps, 100):
        out[i:i + 100] = np.sqrt(sq[rng.integers(0, len(sq), (min(100, reps - i), len(sq)))].mean(axis=1))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def summarize(table, rng):
    """Error of the model on a group of held-out pairs. 'uncensored' leaves out labels at the 10 uM cutoff (pKd 5)."""
    unc = table.err[~table.cens].to_numpy()
    lo, hi = bootstrap_ci(unc, rng)
    return {"n": int(len(table)), "share": None, "n_uncensored": int(len(unc)),
            "censored_share": round(float(table.cens.mean()), 4) if len(table) else None,
            "rmse": round(rmse(table.err), 4), "rmse_uncensored": round(rmse(unc), 4),
            "rmse_uncensored_ci95": [round(lo, 4), round(hi, 4)]}


def annotate(domain, sub, pred):
    """One row per held-out pair: error, similarity to the closest training drug, whether the protein was in training, group."""
    sim = {s: domain.closest(Chem.MolFromSmiles(s))[1] for s in sub.Drug.unique()}
    known = {t: domain.knows_protein(t) for t in sub.Target.unique()}
    out = sub.assign(pred=pred, err=pred - sub.pKd.to_numpy(float), sim=sub.Drug.map(sim),
                     known=sub.Target.map(known), cens=(sub.pKd - CENSOR).abs() < 1e-6)
    out["group"] = [domain.level(s, k)[1] for s, k in zip(out.sim, out.known)]
    return out


def group_table(table, rng):
    levels = {}
    for g in applicability.GROUPS:
        levels[g] = summarize(table[table.group == g], rng)
        levels[g]["share"] = round(len(table[table.group == g]) / len(table), 4)
    return levels


def bin_table(table, rng):
    """Error against similarity, for the pairs whose protein was in training (so the protein does not mix in)."""
    seen = table[table.known]
    rows = []
    for lo, hi in zip(BIN_EDGES[:-1], BIN_EDGES[1:]):
        part = seen[(seen.sim >= lo) & (seen.sim < hi)]
        if len(part):
            row = summarize(part, rng)
            row.pop("share")
            rows.append({"lo": lo, "hi": min(hi, 1.0), **row})
    return rows


def ordering_problems(levels, name):
    """Why the three levels do not separate the held-out pairs (empty list when they do)."""
    errs = {g: levels[g]["rmse_uncensored"] for g in applicability.GROUPS}
    problems = []
    for a, b in (("inside", "edge"), ("edge", "outside_drug"), ("inside", "outside_protein")):
        if not errs[b] >= MIN_STEP * errs[a]:
            problems.append("%s: %s (%.3f) is not at least %.0f%% worse than %s (%.3f)" % (
                name, b, errs[b], (MIN_STEP - 1) * 100, a, errs[a]))
    return problems


def show_levels(levels, title):
    print("\n%s" % title)
    print("| group | pairs | share | RMSE, measured labels | 95% interval | RMSE, all labels |")
    print("|---|---:|---:|---:|---|---:|")
    for g in applicability.GROUPS:
        s = levels[g]
        lo, hi = s["rmse_uncensored_ci95"]
        print("| %s | %d | %.1f%% | %.2f | %.2f-%.2f | %.2f |" % (g, s["n"], 100 * s["share"], s["rmse_uncensored"], lo, hi, s["rmse"]))


def show_bins(rows):
    print("\nTest pairs with a trained protein, by similarity of the drug to its closest training drug")
    print("| similarity | pairs | RMSE, measured labels | 95% interval |")
    print("|---|---:|---:|---|")
    for r in rows:
        print("| %s | %d | %.2f | %.2f-%.2f |" % (bin_name(r), r["n"], r["rmse_uncensored"], *r["rmse_uncensored_ci95"]))


def bin_name(row):
    return "= 1.0" if row["lo"] == 1.0 else ("< %.1f" % row["hi"] if row["lo"] == 0.0 else "%.1f-%.1f" % (row["lo"], row["hi"]))


def draw(path, bins, levels):
    """Two panels: error against similarity (left), and the error behind each label the app shows (right)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colour = {"inside": "#009E73", "edge": "#E69F00", "outside": "#D55E00"}     # Okabe-Ito, safe for colour-blind readers
    dark = {"inside": "#006b4d", "edge": "#7a5600", "outside": "#a34700"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.0), gridspec_kw={"width_ratios": [3, 1.5]}, dpi=150)

    def bars(ax, labels, stats, colours):
        x = np.arange(len(labels))
        values = [st["rmse_uncensored"] for st in stats]
        errs = np.array([[st["rmse_uncensored"] - st["rmse_uncensored_ci95"][0], st["rmse_uncensored_ci95"][1] - st["rmse_uncensored"]]
                         for st in stats]).T
        ax.bar(x, values, color=colours, yerr=errs, capsize=3, error_kw={"lw": 1, "ecolor": "#333"})
        ax.set_xticks(x, ["%s\nn=%d" % (lab, st["n"]) for lab, st in zip(labels, stats)], fontsize=7.5)
        ax.set_ylim(0, max(v + e for v, e in zip(values, errs[1])) * 1.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)

    kinds = ["inside" if r["lo"] >= CLOSE else ("edge" if r["lo"] >= FAR else "outside") for r in bins]
    bars(left, [bin_name(r) for r in bins], bins, [colour[k] for k in kinds])
    left.set_xlabel("Tanimoto similarity of the drug to its closest training drug", fontsize=9)
    left.set_ylabel("RMSE on measured labels (pKd units)", fontsize=9)
    left.set_title("Error grows as the drug moves away from the training drugs", fontsize=10)
    top = left.get_ylim()[1] * 0.97
    for kind in ("outside", "edge", "inside"):
        idx = [i for i, k in enumerate(kinds) if k == kind]
        left.text(np.mean(idx), top, kind, ha="center", va="top", fontsize=9, fontweight="bold", color=dark[kind])
    for edge in (FAR, CLOSE):
        left.axvline([r["lo"] for r in bins].index(edge) - 0.5, color="#777", ls="--", lw=1)

    groups = [("inside", "inside", "inside"), ("edge", "edge", "edge"),
              ("outside_drug", "outside:\nfar drug", "outside"), ("outside_protein", "outside:\nnew protein", "outside")]
    bars(right, [lab for _, lab, _ in groups], [levels[g] for g, _, _ in groups], [colour[k] for _, _, k in groups])
    right.set_title("The labels the app shows", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def stop_if_model_changed(model_dir, expected_sha256):
    """Exit unless the model in model_dir is still the one whose hash was taken before the build started.

    The build takes minutes and ends by recording the hash of the model its numbers belong to; a model replaced
    while it ran (a retraining that finished) must not get applicability data measured on the old one.
    """
    if applicability.model_sha256(model_dir) != expected_sha256:
        raise SystemExit("The model files in %s changed while the applicability data was being built, so nothing was "
                         "written. Run build_applicability.py again." % model_dir)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="BindingDB.csv")
    ap.add_argument("--model-dir", default="DTI_MLP")
    ap.add_argument("--seed", type=int, default=1, help="seed of the split; train_mlp.py uses 1")
    ap.add_argument("--plot", help="also save the figure to this PNG path")
    args = ap.parse_args()

    from dti_mlp import Predictor   # imports torch, which tests of the data helpers do not need

    df = load_pairs(args.data)
    train, val, test = split_pairs(df, args.seed)
    print("%d pairs | train %d, validation %d, test %d" % (len(df), len(train), len(val), len(test)))

    model_sha256 = applicability.model_sha256(args.model_dir)  # taken before the model is loaded, checked again before writing
    predictor = Predictor(os.path.join(args.model_dir, "model.pt"))
    with open(os.path.join(args.model_dir, "metrics.json"), encoding="utf-8") as f:
        metrics = json.load(f)
    pred_test = predict_pairs(predictor, test)
    y = test.pKd.to_numpy(float)
    cens = np.abs(y - CENSOR) < 1e-6
    got = {"n": len(y), "all": rmse(y - pred_test), "uncensored": rmse((y - pred_test)[~cens])}
    want = {"n": metrics["all_pairs"]["n_test"], "all": metrics["all_pairs"]["rmse"], "uncensored": metrics["uncensored_pairs"]["rmse"]}
    if got["n"] != want["n"] or abs(got["all"] - want["all"]) > 1e-5 or abs(got["uncensored"] - want["uncensored"]) > 1e-5:
        raise SystemExit("The rebuilt test split does not reproduce %s (got %s, expected %s): the model was not trained on "
                         "this split or this data, so nothing was written." % (os.path.join(args.model_dir, "metrics.json"), got, want))
    print("test RMSE %.4f (%d pairs) matches metrics.json" % (got["all"], got["n"]))

    smiles, indptr, indices, keys, empty = training_arrays(train)
    info = {
        "version": 1,
        "model_sha256": model_sha256,
        "split": metrics["split"],
        "fingerprint": {"type": "Morgan, set bits", "radius": applicability.FP_RADIUS, "n_bits": applicability.FP_SIZE,
                        "similarity": "Tanimoto"},
        "thresholds": {"close": CLOSE, "far": FAR},
        "training": {"n_pairs": int(len(train)), "n_drugs": len(smiles), "n_proteins": int(len(keys)),
                     "drugs_without_fingerprint": int(empty)},
        "test_rmse": round(got["all"], 4),
    }
    domain = applicability.Domain(indptr, indices, smiles, keys, info)

    rng = np.random.default_rng(0)
    test_table = annotate(domain, test, pred_test)
    val_table = annotate(domain, val, predict_pairs(predictor, val))
    info["levels"] = group_table(test_table, rng)
    info["levels_validation"] = group_table(val_table, rng)
    info["bins"] = bin_table(test_table, rng)
    info["drug_in_training_share"] = round(float(test_table.Drug.isin(set(train.Drug)).mean()), 4)

    show_levels(info["levels"], "Held-out TEST pairs by level (the numbers the app shows)")
    show_levels(info["levels_validation"], "Held-out VALIDATION pairs by level (checks that the thresholds are not tuned to the test set)")
    show_bins(info["bins"])
    problems = ordering_problems(info["levels"], "test") + ordering_problems(info["levels_validation"], "validation")
    if problems:
        raise SystemExit("The thresholds %.1f / %.1f no longer separate the groups, nothing was written:\n  %s\n"
                         "Look at the table above and change CLOSE and FAR in this file." % (CLOSE, FAR, "\n  ".join(problems)))

    sample = np.random.default_rng(1).choice(len(smiles), size=min(200, len(smiles)), replace=False)
    for i in sample:
        if indptr[i + 1] > indptr[i]:
            assert domain.closest(Chem.MolFromSmiles(smiles[i]))[1] == 1.0, "a training drug must be closest to itself: " + smiles[i]
    stop_if_model_changed(args.model_dir, model_sha256)
    applicability.save(args.model_dir, smiles, indptr, indices, keys, info)
    print("\nwrote %s and %s" % (os.path.join(args.model_dir, "applicability.npz"), os.path.join(args.model_dir, "applicability.json")))
    if args.plot:
        draw(args.plot, info["bins"], info["levels"])
        print("wrote", args.plot)


if __name__ == "__main__":
    main()
