"""Uncertainty of the deployed MLP: an ensemble of networks, and prediction intervals calibrated on held-out pairs (DTI-2).

    python dti_uncertainty.py train --seeds 1 --splits random,cold_drug,cold_target --members 5
    python dti_uncertainty.py analyze
    python dti_uncertainty.py export                  # writes DTI_MLP/uncertainty.json for the deployed model
    python dti_uncertainty.py train --smoke && python dti_uncertainty.py analyze --smoke      # tiny check

train      For every split kind (random, cold_drug, cold_target) and split seed, trains `members` networks with the recipe
           of train_mlp.py (same features, loss, optimiser, early stopping) on the training part, and saves their
           predictions on the held-out part, together with the applicability group of every held-out pair, measured
           against the training part of that split (applicability.py). Member 0 of the random split with seed 1 repeats
           the training of the deployed model. Resumable: a finished member is never trained again. Every file records the
           data, recipe, network and split it was made with and the ids of its pairs, and more networks are added to it
           only when all of that is the same (the data or the recipe changed: use another --out folder).
analyze    Reads those predictions and reports (1) what the ensemble gains over one network, (2) whether the spread of the
           members says anything about the error, (3) the coverage and width of 80% intervals from four conformal
           recipes, measured on pairs that were not used to calibrate them, on the random split alone and on all splits
           together, (4) how a calibration made on the other kinds of split carries over to one kind, and (5) how far a
           calibration on the pairs of the random split alone (what the deployed model's own test pairs give) carries over
           to the cold splits.
export     Takes the half-widths of the recipe the app implements (one per calibration group and prediction band, the
           "cell" recipe, built around the prediction of one network, which is what the app serves) from all pooled
           held-out pairs, checks them on the other half of those pairs (halved by drug-target pair) and on the other kinds
           of split, and writes DTI_MLP/uncertainty.json, tied to the served model by the sha256 of its weights. It stops
           when a run is unfinished, a kind of split is missing, or the files were made with different data or recipes.
           The networks of the experiment are retrained with the recipe of train_mlp.py, not the served weights themselves:
           the file says so. With --check-deployed (needs torch and BindingDB.csv) it also measures the coverage on the
           test pairs of the served network itself.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd

import applicability
import uncertainty
from build_applicability import CENSOR, CLOSE, FAR, annotate, load_pairs, training_arrays

warnings.filterwarnings("ignore")
SPLITS = ("random", "cold_drug", "cold_target")
GROUPS = applicability.GROUPS
BASES = ("single", "ensemble")    # the prediction an interval is built around: member 0 alone, or the mean of the members
                                  # (analyze compares them; the app serves one network, so only "single" is exported)
RECIPE = {"lr": 5e-4, "weight_decay": 1e-2, "batch": 512, "patience": 8, "min_delta": 1e-4}   # the loop of train_mlp.py
EVAL_REPEATS = 40                 # random calibration / evaluation halvings per seed
MIN_ROWS = 200                    # a group with fewer pairs than this in one seed is not reported separately


# ---------------------------------------------------------------------------------------------------- data and splits


def get_pairs(path, smoke=False):
    df = load_pairs(path)
    if smoke:
        df = df.sample(2500, random_state=0).reset_index(drop=True)
    df["cens"] = (df.pKd - CENSOR).abs() < 1e-6
    return df


def make_split(df, kind, seed):
    """(train, validation, test) rows. random: train_mlp.py's split; cold_*: no test drug (protein) is in train or validation."""
    from sklearn.model_selection import GroupShuffleSplit, train_test_split
    if kind == "random":
        trv, te = train_test_split(df.index, test_size=0.2, random_state=seed)
        tr, va = train_test_split(trv, test_size=0.125, random_state=seed)
        return df.loc[tr], df.loc[va], df.loc[te]
    key = "Drug" if kind == "cold_drug" else "Target"
    g = df[key].to_numpy()
    trv, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(df, groups=g))
    tr, va = next(GroupShuffleSplit(1, test_size=0.125, random_state=seed).split(df.iloc[trv], groups=g[trv]))
    return df.iloc[trv[tr]], df.iloc[trv[va]], df.iloc[te]


class Features:
    """The model's input for any rows of `df`: Morgan count fingerprint of the drug + k-mer frequencies of the protein."""

    def __init__(self, df):
        from rdkit import Chem, RDLogger

        from dti_mlp import morgan_features, protein_features  # needs torch: imported here so that analyze and export do not
        RDLogger.DisableLog("rdApp.*")
        drugs, targets = sorted(df.Drug.unique()), sorted(df.Target.unique())
        self.d_idx = {s: i for i, s in enumerate(drugs)}
        self.t_idx = {s: i for i, s in enumerate(targets)}
        self.drug = np.stack([morgan_features(Chem.MolFromSmiles(s)) for s in drugs])
        self.target = np.stack([protein_features(t) for t in targets])

    def matrix(self, sub):
        di, ti = sub.Drug.map(self.d_idx).to_numpy(), sub.Target.map(self.t_idx).to_numpy()
        return np.concatenate([self.drug[di], self.target[ti]], 1).astype(np.float32)


def train_member(Xtr, ytr, Xva, yva, ymu, seed, epochs):
    """One network, exactly the loop of train_mlp.py. Returns (net, epochs run, best validation RMSE)."""
    import torch

    from dti_mlp import build_net
    torch.manual_seed(seed)
    net = build_net()
    opt = torch.optim.AdamW(net.parameters(), lr=RECIPE["lr"], weight_decay=RECIPE["weight_decay"])
    xt, yt, xv = torch.tensor(Xtr), torch.tensor(ytr.astype(np.float32)), torch.tensor(Xva)
    best, best_state, bad = 1e9, None, 0
    for epoch in range(epochs):
        net.train()
        perm = torch.randperm(len(xt))
        for k in range(0, len(xt), RECIPE["batch"]):
            b = perm[k:k + RECIPE["batch"]]
            loss = ((net(xt[b]).squeeze(1) + ymu - yt[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(np.sqrt(np.mean((net(xv).squeeze(1).numpy() + ymu - yva) ** 2)))
        if v < best - RECIPE["min_delta"]:
            best, bad = v, 0
            best_state = {k: x.clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad >= RECIPE["patience"]:
                break
    if best_state is None:
        raise SystemExit("validation error was never finite")
    net.load_state_dict(best_state)
    net.eval()
    return net, epoch + 1, best


def predict(net, X, ymu):
    import torch
    with torch.no_grad():
        return net(torch.tensor(X)).squeeze(1).numpy() + ymu


def member_seed(seed, member):
    """Member 0 of a split uses the seed of train_mlp.py (so the random split with seed 1 gives the deployed model)."""
    return seed if member == 0 else 1000 * seed + member


def save_member(out, kind, seed, member, net, mu, sd, ymu):
    """The network in the format of DTI_MLP/model.pt (dti_mlp.Predictor reads it), under out/models/ (not committed)."""
    import torch
    os.makedirs(os.path.join(out, "models"), exist_ok=True)
    checkpoint = {"state_dict": net.state_dict(), "mu": torch.tensor(mu), "sd": torch.tensor(sd), "ymu": ymu}
    uncertainty.write_atomically(os.path.join(out, "models", "%s_%d_m%d.pt" % (kind, seed, member)),
                                 lambda f: torch.save(checkpoint, f))


def group_labels(train, test):
    """Applicability group, similarity to the closest training drug and 'protein was in training' of every test pair."""
    smiles, indptr, indices, keys, _ = training_arrays(train)
    info = {"thresholds": {"close": CLOSE, "far": FAR}}
    domain = applicability.Domain(indptr, indices, smiles, keys, info)
    table = annotate(domain, test, np.zeros(len(test)))
    return table.group.to_numpy(str), table.sim.to_numpy(float), table.known.to_numpy(bool)


def setup_digest(df, epochs, features, network):
    """Hash of what, besides the split and the seed, the predictions of a network depend on: the pairs and their labels in
    their order, the recipe and the number of epochs, the layers of the network, and the features of some drugs and proteins
    (so that a change of the featurisation shows even when the code looks the same)."""
    h = hashlib.sha256()
    for column in (df.Drug.tolist(), df.Target.tolist()):
        h.update("\n".join(column).encode("utf-8"))
        h.update(b"\0")
    h.update(df.pKd.to_numpy(float).tobytes())
    h.update(json.dumps({"recipe": RECIPE, "epochs": epochs, "network": network}, sort_keys=True).encode("utf-8"))
    h.update(np.ascontiguousarray(features.drug[:20]).tobytes() + np.ascontiguousarray(features.target[:20]).tobytes())
    return h.hexdigest()


def split_digest(train, val, test):
    """Hash of the rows of the three parts of a split."""
    h = hashlib.sha256()
    for part in (train, val, test):
        h.update(part.index.to_numpy(np.int64).tobytes())
        h.update(b"\0")
    return h.hexdigest()


def train_command(args):
    df = get_pairs(args.data, args.smoke)
    out = args.out + ("_smoke" if args.smoke else "")
    os.makedirs(out, exist_ok=True)
    print("%d pairs | %d drugs | %d proteins | censored at pKd 5: %.1f%%" % (
        len(df), df.Drug.nunique(), df.Target.nunique(), 100 * df.cens.mean()), flush=True)
    import torch

    from dti_mlp import build_net
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    features = Features(df)
    members, epochs = (2 if args.smoke else args.members), (3 if args.smoke else args.epochs)
    setup = setup_digest(df, epochs, features, repr(build_net()))
    for seed in [int(s) for s in args.seeds.split(",")]:
        for kind in args.splits.split(","):
            path = os.path.join(out, "preds_%s_%d.npz" % (kind, seed))
            train, val, test = make_split(df, kind, seed)
            split = split_digest(train, val, test)
            saved = dict(np.load(path)) if os.path.exists(path) else None
            if saved is not None and (str(saved.get("setup")), str(saved.get("split"))) != (setup, split):
                raise SystemExit("%s was made with other data, another split, another recipe, network or number of epochs, or "
                                 "by a version of this script that did not record them, so no network is added to it and "
                                 "none is skipped because of it. Nothing was changed: use another --out folder, or delete "
                                 "the file, to train again." % path)
            done = 0 if saved is None else len(saved["te_pred"])
            if done >= members:
                continue
            Xtr, Xva, Xte = features.matrix(train), features.matrix(val), features.matrix(test)
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
            Xtr, Xva, Xte = (np.clip((x - mu) / sd, -5, 5).astype(np.float32) for x in (Xtr, Xva, Xte))
            ymu = float(train.pKd.mean())
            if saved is None:
                group, sim, known = group_labels(train, test)
                saved = {"te_y": test.pKd.to_numpy(float), "te_cens": test.cens.to_numpy(), "te_group": group,
                         "te_sim": sim, "te_known": known, "te_pred": np.zeros((0, len(test))),
                         "val_rmse": np.zeros(0), "epochs": np.zeros(0, int), "seconds": np.zeros(0),
                         "te_row": test.index.to_numpy(np.int64), "setup": np.array(setup), "split": np.array(split)}
            saved["members_wanted"] = np.array(members)
            for m in range(done, members):
                started = time.time()
                net, ran, best = train_member(Xtr, train.pKd.to_numpy(float), Xva, val.pKd.to_numpy(float), ymu,
                                              member_seed(seed, m), epochs)
                pred = predict(net, Xte, ymu)
                save_member(out, kind, seed, m, net, mu, sd, ymu)
                saved["te_pred"] = np.vstack([saved["te_pred"], pred[None]])
                saved["val_rmse"] = np.append(saved["val_rmse"], best)
                saved["epochs"] = np.append(saved["epochs"], ran)
                saved["seconds"] = np.append(saved["seconds"], time.time() - started)
                uncertainty.write_atomically(path, lambda f: np.savez_compressed(f, **saved))   # not a name: savez would add ".npz"
                rmse = float(np.sqrt(np.mean((pred - saved["te_y"]) ** 2)))
                print("%-10s seed %d member %d: %2d epochs, %4.0fs, test RMSE %.3f (%d pairs)" % (
                    kind, seed, m, ran, time.time() - started, rmse, len(test)), flush=True)


# ---------------------------------------------------------------------------------------------------- analysis


def load_tables(out, data=None, strict=False):
    """(table, setup): one row per held-out pair of every saved run, the member predictions summarised as single / ensemble /
    sigma, and `pair` the id of the drug-target pair (a pair that is a held-out pair of two kinds of split has two rows).
    `setup` is the hash of the data and recipe the runs were made with (setup_digest), or None for older files.

    Runs made by `train` of this version carry their pair ids, the setup and split they were made with and the number of
    members they were started for. Older files carry none of that: their pair ids are rebuilt from `data`, whose labels must
    equal the labels of the held-out pairs (a check of the data and the split, not of the recipe), and a note is printed.
    Files made with different setups, or old files together with new ones, are refused; with strict (export) so are a run
    with fewer members than it was started for and a seed that lacks one of the kinds of split."""
    frames, setups, old, unfinished, df = [], set(), [], [], None
    for path in sorted(glob.glob(os.path.join(out, "preds_*.npz"))):
        name = os.path.basename(path)
        kind, seed = re.match(r"preds_(.+)_(\d+)\.npz", name).groups()
        z = np.load(path)
        pred = z["te_pred"]
        if len(pred) == 0:
            continue
        if "setup" in z.files:
            setups.add(str(z["setup"]))
            rows = z["te_row"]
        else:
            old.append(name)
            if data is None or not os.path.exists(data):
                raise SystemExit("%s has no pair ids (an older version made it): give --data BindingDB.csv, so that they can be "
                                 "rebuilt from the split" % name)
            df = get_pairs(data) if df is None else df
            rows = make_split(df, kind, int(seed))[2].index.to_numpy(np.int64)
            if len(rows) != len(z["te_y"]) or not np.array_equal(df.pKd.to_numpy(float)[rows], z["te_y"]):
                raise SystemExit("%s does not hold the held-out pairs of the %s split with seed %s of %s: other data, or "
                                 "another split" % (name, kind, seed, data))
        wanted = int(z["members_wanted"]) if "members_wanted" in z.files else len(pred)
        if len(pred) < wanted:
            unfinished.append("%s has %d of the %d networks it was started for" % (name, len(pred), wanted))
        frames.append(pd.DataFrame({
            "kind": kind, "seed": int(seed), "pair": rows, "group": z["te_group"], "y": z["te_y"], "cens": z["te_cens"],
            "sim": z["te_sim"], "known": z["te_known"], "single": pred[0], "ensemble": pred.mean(0),
            "sigma": pred.std(0, ddof=1) if len(pred) > 1 else np.nan, "members": len(pred)}))
    if not frames:
        raise SystemExit("no predictions in %s: run `python dti_uncertainty.py train` first" % out)
    if len(setups) > 1 or (setups and old):
        raise SystemExit("the files in %s were not made with the same data and recipe (%d different records, %d files without "
                         "one): train again into an empty folder" % (out, len(setups), len(old)))
    T = pd.concat(frames, ignore_index=True)
    T["cal"] = [uncertainty.calibration_group(g, s) for g, s in zip(T.group, T.sim)]
    if old:
        print("note: %s were made before the runs recorded their data and recipe; only their labels were checked against %s"
              % (", ".join(old), data), file=sys.stderr)
    if strict:
        for seed, part in T.groupby("seed"):
            if set(part.kind) != set(SPLITS):
                unfinished.append("seed %d has no predictions for %s" % (seed, ", ".join(sorted(set(SPLITS) - set(part.kind)))))
        if unfinished:
            raise SystemExit("the results in %s are not complete (%s): run `python dti_uncertainty.py train` again to finish "
                             "them" % (out, "; ".join(unfinished)))
    return T, (setups.pop() if setups else None)


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e)))) if len(e) else float("nan")


def ensemble_table(out):
    """RMSE of the single network (every member on its own) and of the ensemble mean, per split kind, over the seeds."""
    rows = []
    for path in sorted(glob.glob(os.path.join(out, "preds_*.npz"))):
        kind, seed = re.match(r"preds_(.+)_(\d+)\.npz", os.path.basename(path)).groups()
        z = np.load(path)
        pred, y, cens = z["te_pred"], z["te_y"], z["te_cens"]
        if len(pred) < 2:
            continue
        singles = [rmse(p - y) for p in pred]
        singles_u = [rmse((p - y)[~cens]) for p in pred]
        rows.append({"kind": kind, "seed": int(seed), "members": len(pred),
                     "single_mean": np.mean(singles), "single_sd": np.std(singles, ddof=1), "single_0": singles[0],
                     "ensemble": rmse(pred.mean(0) - y),
                     "single_mean_unc": np.mean(singles_u), "ensemble_unc": rmse(pred.mean(0)[~cens] - y[~cens])})
    return pd.DataFrame(rows)


def sigma_table(T):
    """Spearman correlation of the spread of the members with the size of the ensemble's error."""
    rows = []
    for kind, part in T.groupby("kind"):
        part = part.dropna(subset=["sigma"])
        for g in (None, *GROUPS):
            sub = part if g is None else part[part.group == g]
            if len(sub) >= MIN_ROWS:
                rows.append({"kind": kind, "group": g or "all", "n": len(sub),
                             "spearman(sigma, |error|)": float(pd.Series(sub.sigma).corr(
                                 (sub.ensemble - sub.y).abs(), method="spearman"))})
    return pd.DataFrame(rows)


METHODS = ("global", "group", "cell", "scaled")   # scaled: only with the ensemble, whose members have a spread
KIND_SLICES = {"random": "random split", "cold_drug": "cold drug split", "cold_target": "cold target split"}
SLICES = ("all", *GROUPS, "inside identical", "inside similar", "band low", "band high", "uncensored", "censored",
          *KIND_SLICES.values())


def half_of_rows(cal, test, method, base, coverage=uncertainty.COVERAGE, floor=0.25):
    """Half-width of every row of `test` for a conformal recipe calibrated on the rows of `cal`.

    global   one half-width for every pair
    group    one half-width per calibration group (a group with too few calibration pairs takes the global one)
    cell     one per calibration group and prediction band (below / above pKd 5.5, see uncertainty.py)
    scaled   per group, in units of the spread of the members: |error| / (sigma + floor * median sigma)
    """
    err = (cal[base] - cal.y).abs().to_numpy()
    pred_cal, pred_test = cal[base].to_numpy(), test[base].to_numpy()
    if method == "global":
        return np.full(len(test), uncertainty.half_width(err, coverage))
    pairs = cal.pair.to_numpy()
    if method in ("group", "cell"):
        widths = uncertainty.half_widths(cal.cal.to_numpy(), pred_cal, err, coverage, by_band=method == "cell", pairs=pairs)
        return np.array([uncertainty.lookup(widths, g, p)[0] for g, p in zip(test.cal, pred_test)])
    beta = floor * float(np.nanmedian(cal.sigma))
    widths = uncertainty.half_widths(cal.cal.to_numpy(), pred_cal, err, coverage, by_band=False,
                                     scales=cal.sigma.to_numpy() + beta, pairs=pairs)
    return np.array([uncertainty.lookup(widths, g, p)[0] for g, p in zip(test.cal, pred_test)]) * (test.sigma.to_numpy() + beta)


def slice_masks(test, base):
    pred = test[base].to_numpy()
    masks = {"all": np.ones(len(test), bool)}
    masks.update({g: (test.group == g).to_numpy() for g in GROUPS})
    masks["inside identical"], masks["inside similar"] = (test.cal == "inside_identical").to_numpy(), (test.cal == "inside_similar").to_numpy()
    masks.update({name: (test.kind == kind).to_numpy() for kind, name in KIND_SLICES.items()})
    masks["band low"], masks["band high"] = pred < uncertainty.BAND_CUT, pred >= uncertainty.BAND_CUT
    masks["uncensored"], masks["censored"] = ~test.cens.to_numpy(bool), test.cens.to_numpy(bool)
    return masks


def measure(test, half, base, min_rows=20):
    """Coverage, mean full width and number of pairs of every slice of `test` (see SLICES) that has enough pairs."""
    inside = (test[base] - test.y).abs().to_numpy() <= half
    rows = {}
    for name, mask in slice_masks(test, base).items():
        if mask.sum() >= min_rows:
            rows[name] = {"coverage": float(inside[mask].mean()), "width": float(2 * half[mask].mean()), "n": int(mask.sum())}
    return rows


def recipes(base):
    return [m for m in METHODS if not (m == "scaled" and base == "single")]


def halves(pool, rng):
    """(calibration, test): two random halves of `pool` in which a drug-target pair is on one side only. A pair that is a
    held-out pair of two kinds of split has two rows with the same recorded label; halving the rows would put one of them
    in the half that calibrates the interval and the other in the half it is measured on."""
    ids, inverse = np.unique(pool.pair.to_numpy(), return_inverse=True)
    in_calibration = np.isin(inverse, rng.permutation(len(ids))[: len(ids) // 2])
    return pool[in_calibration], pool[~in_calibration]


def coverage_report(T, repeats=EVAL_REPEATS, coverage=uncertainty.COVERAGE):
    """Calibrate on one random half of the pooled held-out pairs of a seed and measure on the other half, repeatedly."""
    rng = np.random.default_rng(0)
    rows = []
    for seed, pool in T.groupby("seed"):
        pool = pool.dropna(subset=["sigma"]).reset_index(drop=True)
        if len(pool) < 2 * MIN_ROWS:
            continue
        for rep in range(repeats):
            cal, test = halves(pool, rng)
            for base in BASES:
                for method in recipes(base):
                    for name, m in measure(test, half_of_rows(cal, test, method, base, coverage), base).items():
                        rows.append({"seed": seed, "rep": rep, "base": base, "method": method, "slice": name, **m})
    return pd.DataFrame(rows)


def transfer_report(T, cal_kinds=None, coverage=uncertainty.COVERAGE):
    """Calibrate on the held-out pairs of some kinds of split and measure on each of the other kinds.

    cal_kinds None: leave one kind out (calibrate on the other two). The deployed model is calibrated on random-split pairs
    only, so cal_kinds=("random",) shows how far that carries over to pairs from a cold split."""
    rows = []
    for seed, pool in T.groupby("seed"):
        pool = pool.dropna(subset=["sigma"])
        for kind in sorted(pool.kind.unique()):
            if cal_kinds is not None and kind in cal_kinds:
                continue
            cal = pool[pool.kind != kind] if cal_kinds is None else pool[pool.kind.isin(cal_kinds)]
            test = pool[pool.kind == kind]
            cal = cal[~cal.pair.isin(test.pair)]      # a pair of the test kind has the same recorded label in its other rows
            if cal.empty or test.empty:
                continue
            for base in BASES:
                for method in recipes(base):
                    for name, m in measure(test, half_of_rows(cal, test, method, base, coverage), base).items():
                        rows.append({"seed": seed, "kind": kind, "base": base, "method": method, "slice": name, **m})
    return pd.DataFrame(rows)


def final_half_widths(T, base, coverage=uncertainty.COVERAGE):
    """The half-widths to serve: measured on all held-out rows of all runs; n counts every pair once."""
    err = (T[base] - T.y).abs().to_numpy()
    return uncertainty.half_widths(T.cal.to_numpy(), T[base].to_numpy(), err, coverage, pairs=T.pair.to_numpy())


def show(table, value, index, title):
    print(title)
    print(table.groupby(index + ["slice"])[value].mean().unstack("slice").reindex(columns=[s for s in SLICES]).to_string())


def analyze_command(args):
    out = args.out + ("_smoke" if args.smoke else "")
    T, _ = load_tables(out, args.data)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.float_format", lambda v: "%.3f" % v)
    print("Runs:", T.groupby(["kind", "seed"]).size().to_string(), sep="\n")
    print("\n%d rows are held-out predictions of %d distinct drug-target pairs (a pair that is a test pair of two kinds of "
          "split is predicted twice, by networks with different training sets)." % (len(T), T.pair.nunique()))
    print("\nCalibration groups of the held-out pairs (all runs):")
    print(pd.crosstab(T.kind, T.cal).reindex(columns=list(uncertainty.GROUPS), fill_value=0).to_string())
    print("\nShare of recorded labels at the pKd 5 cutoff, and of the predictions below 5.5, by kind:")
    print(T.assign(low=T.single < uncertainty.BAND_CUT).groupby("kind")[["cens", "low"]].mean().to_string())

    print("\n1. Ensemble against one network (test RMSE in pKd units; mean over seeds)")
    e = ensemble_table(out)
    if len(e):
        print(e.groupby("kind")[["single_mean", "single_sd", "single_0", "ensemble", "single_mean_unc", "ensemble_unc"]].mean().to_string())

    print("\n2. Does the spread of the members say anything about the error?")
    s = sigma_table(T)
    if len(s):
        print(s.to_string(index=False))

    c = coverage_report(T)
    if len(c):
        print("\n3. 80% intervals, calibrated on one half of the pooled held-out pairs and measured on the other half")
        show(c, "coverage", ["base", "method"], "coverage:")
        show(c, "width", ["base", "method"], "mean width (pKd units, full width of the interval):")

    k = transfer_report(T)
    if len(k):
        for kind, part in k.groupby("kind"):
            print("\n4. Calibrated on the other kinds of split, measured on %s" % kind)
            show(part, "coverage", ["base", "method"], "coverage:")
            show(part, "width", ["base", "method"], "mean width:")

    r = transfer_report(T, cal_kinds=("random",))
    if len(r):
        for kind, part in r.groupby("kind"):
            print("\n5. Calibrated on the pairs of the random split only, measured on %s" % kind)
            show(part, "coverage", ["base", "method"], "coverage:")
    print("\nHalf-widths measured on all held-out rows (method cell; n counts every pair once):")
    for base in BASES:
        pool = T.dropna(subset=["sigma"]) if base == "ensemble" else T
        if len(pool):
            widths = final_half_widths(pool, base)
            print(base, {("all" if g is None else g): (round(w, 3), n) for g, (w, n) in widths.items()})
    c.to_csv(os.path.join(out, "coverage_halves.csv"), index=False)
    k.to_csv(os.path.join(out, "coverage_transfer.csv"), index=False)
    r.to_csv(os.path.join(out, "coverage_from_random.csv"), index=False)
    e.to_csv(os.path.join(out, "ensemble.csv"), index=False)


def deployed_check(model_dir, data, widths):
    """Coverage of the half-widths to serve on the held-out test pairs of the deployed network itself.

    Needs torch and the data: it rebuilds the random split of train_mlp.py (seed 1), predicts its test pairs with the
    weights in `model_dir`, and stops unless their RMSE is the one in metrics.json (build_applicability.py does the same).
    The experiment's networks predicted these same pairs too (they are part of what the half-widths are measured on), so
    this is a check that the numbers fit the network that is served, not an independent test."""
    from dti_mlp import Predictor
    df = get_pairs(data)
    train, _, test = make_split(df, "random", 1)
    with open(os.path.join(model_dir, "metrics.json"), encoding="utf-8") as f:
        want = json.load(f)["all_pairs"]
    model = Predictor(os.path.join(model_dir, "model.pt"))
    X = np.clip((Features(test).matrix(test) - model.mu) / model.sd, -5, 5).astype(np.float32)
    pred, y = predict(model.net, X, model.ymu), test.pKd.to_numpy(float)
    got = rmse(pred - y)
    if len(test) != want["n_test"] or abs(got - want["rmse"]) > 1e-3:
        raise SystemExit("the rebuilt test pairs give RMSE %.4f on %d pairs, metrics.json says %.4f on %d: not the split of "
                         "the deployed model, so nothing was written" % (got, len(test), want["rmse"], want["n_test"]))
    group, sim, _ = group_labels(train, test)
    cal = np.array([uncertainty.calibration_group(g, x) for g, x in zip(group, sim)])
    inside = np.abs(pred - y) <= np.array([uncertainty.lookup(widths, c, p)[0] for c, p in zip(cal, pred)])
    cens = test.cens.to_numpy(bool)
    parts = {"all": np.ones(len(y), bool), **{g: cal == g for g in uncertainty.GROUPS}, "uncensored": ~cens, "censored": cens}
    out = {"pairs": len(y), "rmse": round(got, 4)}
    out.update({name: {"coverage": round(float(inside[m].mean()), 4), "n": int(m.sum())} for name, m in parts.items() if m.sum() >= 20})
    return out


def export_command(args):
    """Write DTI_MLP/uncertainty.json: the half-widths of the chosen recipe, with the coverage measured on pairs that
    were not used to calibrate it. They are built around the prediction of one network, which is what the app serves."""
    import applicability
    T, setup = load_tables(args.out, args.data, strict=True)
    base, method = "single", "cell"
    widths = final_half_widths(T, base)
    c = coverage_report(T)
    c = c[(c.base == base) & (c.method == method)] if len(c) else c
    k = transfer_report(T)
    k = k[(k.base == base) & (k.method == method)] if len(k) else k
    info = {
        "version": 1, "coverage": uncertainty.COVERAGE, "model_sha256": applicability.model_sha256(args.model),
        "method": ("split conformal prediction, one half-width per calibration group (the applicability group, with "
                   "inside split into drugs with a training drug's fingerprint and similar ones) and prediction band "
                   "(below / at or above pKd %.1f): the %d%% quantile of |recorded pKd - predicted pKd| on held-out pairs"
                   % (uncertainty.BAND_CUT, round(100 * uncertainty.COVERAGE))),
        "band_cut": uncertainty.BAND_CUT, "min_pairs": uncertainty.MIN_GROUP, "base": base,
        "calibration": {"runs": {"%s_%d" % (kind, seed): int(n) for (kind, seed), n in T.groupby(["kind", "seed"]).size().items()},
                        "predictions": int(len(T)), "pairs": int(T.pair.nunique()), "setup_sha256": setup,
                        "label": "recorded pKd; 47% of the labels are the cutoff pKd 5 (Kd above 10 uM)",
                        "note": "the half-widths are quantiles of the errors of all held-out predictions ('runs' and "
                                "'predictions' count them); a drug-target pair that is a held-out pair of two kinds of split "
                                "is predicted twice, by networks with different training sets, so 'pairs' and every n of "
                                "'half_widths' count each pair once. Measured on networks trained with the recipe of "
                                "train_mlp.py: on the same random split as the deployed network (other initialisations) "
                                "and on a cold-drug and a cold-protein split, not on the deployed weights themselves (see "
                                "coverage_measured_on_deployed_model)"},
        "half_widths": uncertainty.widths_to_json(widths),
    }
    if len(c):
        info["coverage_measured_on_other_half"] = {name: {"coverage": round(float(part.coverage.mean()), 4), "n": int(round(part.n.mean()))}
                                                    for name, part in c.groupby("slice")}
    if len(k):
        info["coverage_measured_on_other_kinds"] = {kind: {name: {"coverage": round(float(p.coverage.mean()), 4), "n": int(round(p.n.mean()))}
                                                            for name, p in part.groupby("slice")} for kind, part in k.groupby("kind")}
    if args.check_deployed:
        info["coverage_measured_on_deployed_model"] = deployed_check(args.model, args.data, widths)
        print("deployed network on its own test pairs:", json.dumps(info["coverage_measured_on_deployed_model"]))
    try:
        uncertainty.check_usable(info, "the half-widths measured here")    # for example: too few pairs for an 80% quantile
    except ValueError as err:
        raise SystemExit("nothing was written: %s" % err)
    path = os.path.join(args.model, uncertainty.FILE)

    def dump(f):
        json.dump(info, f, indent=2)
        f.write("\n")
    uncertainty.write_atomically(path, dump, "w", "utf-8")
    print("wrote", path)
    for key, (h, n) in widths.items():
        print("  %-22s half-width %.3f  (n=%d)" % ("all" if key is None else key, h, n))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="train the members and save their predictions on the held-out pairs")
    t.add_argument("--seeds", default="1")
    t.add_argument("--splits", default=",".join(SPLITS))
    t.add_argument("--members", type=int, default=5)
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--data", default="BindingDB.csv")
    t.add_argument("--out", default="results_uncertainty")
    t.add_argument("--smoke", action="store_true")
    a = sub.add_parser("analyze", help="tables from the saved predictions")
    a.add_argument("--out", default="results_uncertainty")
    a.add_argument("--data", default="BindingDB.csv", help="read only for predictions made before the pair ids were saved")
    a.add_argument("--smoke", action="store_true")
    x = sub.add_parser("export", help="write DTI_MLP/uncertainty.json from the saved predictions")
    x.add_argument("--out", default="results_uncertainty")
    x.add_argument("--model", default="DTI_MLP")
    x.add_argument("--check-deployed", action="store_true",
                   help="also measure the coverage on the test pairs of the deployed network itself (needs torch and the data)")
    x.add_argument("--data", default="BindingDB.csv", help="for predictions made before the pair ids were saved, and for --check-deployed")
    args = ap.parse_args()
    {"train": train_command, "analyze": analyze_command, "export": export_command}[args.command](args)


if __name__ == "__main__":
    main()
