"""Feature, loss and multi-seed experiments for drug-target affinity (pKd) on BindingDB.csv.

    python dti_improve.py --smoke                      # tiny check
    python dti_improve.py                              # default grid, 5 seeds, 3 splits
    python dti_improve.py --seeds 1,2,3 --splits random --variants morgan_kmer_mse

Frozen features + a small MLP: it trains in seconds to minutes on a CPU, so every variant can be run for
several seeds and reported as mean +/- standard deviation. Optional pretrained embeddings (made by
notebooks/embeddings_colab.ipynb) are loaded from embeddings/drug_emb.npz and embeddings/target_emb.npz.

Labels: pKd = 9 - log10(Kd in nM), duplicated pairs averaged. About half of the labels sit exactly at
pKd 5 (Kd = 10 uM): BindingDB reports ">10000" and the value is the censoring limit, not a measurement.
Loss options: "mse" (treat it as a measurement, like the deployed model), "censored" (a pair at pKd 5
only has to be predicted <= 5: loss = relu(pred - 5)^2), "drop" (leave those pairs out of training).
Every run is scored on all test pairs (comparable with the README) and on the uncensored ones only.
"""
import argparse, json, os, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupShuffleSplit, train_test_split

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--seeds", default="1,2,3,4,5")
ap.add_argument("--splits", default="random,cold_drug,cold_target")
ap.add_argument("--variants", default="all", help="comma list of names from VARIANTS, or all")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--out", default="results_improve")
ap.add_argument("--data", default="BindingDB.csv")
args = ap.parse_args()

import torch
from torch import nn
torch.set_num_threads(max(1, os.cpu_count() or 1))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEV)
CENSOR = 5.0
OUT = args.out + ("_smoke" if args.smoke else "")
os.makedirs(OUT, exist_ok=True)
os.makedirs("features", exist_ok=True)

# ---------------------------------------------------------------- data
df = pd.read_csv(args.data, index_col=0)[["Drug", "Target", "Y"]].dropna()
df = df[(df.Y >= 0.001) & (df.Y <= 1_000_000)]
df["pKd"] = 9 - np.log10(df.Y)
df = df.groupby(["Drug", "Target"], as_index=False).agg(pKd=("pKd", "mean"))
if args.smoke:
    df = df.sample(2500, random_state=0)
df = df.reset_index(drop=True)
df["cens"] = (df.pKd - CENSOR).abs() < 1e-6
print(f"{len(df)} pairs | {df.Drug.nunique()} drugs | {df.Target.nunique()} proteins | censored at pKd 5: {df.cens.mean():.1%}")

# ---------------------------------------------------------------- features
AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA)}
CT_GROUP = {}
for g, letters in enumerate(["AGV", "ILFP", "YMTS", "HNQW", "RK", "DE", "C"]):
    for a in letters:
        CT_GROUP[a] = g


def protein_features(seq):
    """Amino-acid composition (20) + dipeptide composition (400) + conjoint triad (343), each as frequencies."""
    seq = "".join(a for a in seq if a in AA_IDX)
    n = max(len(seq), 1)
    aac = np.zeros(20, np.float32)
    dip = np.zeros(400, np.float32)
    tri = np.zeros(343, np.float32)
    idx = [AA_IDX[a] for a in seq]
    grp = [CT_GROUP[a] for a in seq]
    for i in idx:
        aac[i] += 1
    for i in range(len(idx) - 1):
        dip[idx[i] * 20 + idx[i + 1]] += 1
    for i in range(len(grp) - 2):
        tri[grp[i] * 49 + grp[i + 1] * 7 + grp[i + 2]] += 1
    return np.concatenate([aac / n, dip / max(n - 1, 1), tri / max(n - 2, 1), [np.log(n) / 8]]).astype(np.float32)


def drug_features(smiles_list):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    RDLogger.DisableLog("rdApp.*")
    names = [d[0] for d in Descriptors._descList]
    fp_rows, desc_rows = [], []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s)
        fp = np.zeros(2048, np.float32)
        d = np.zeros(len(names), np.float32)
        if m is not None:
            fp = gen.GetCountFingerprintAsNumPy(m).astype(np.float32)
            for j, (_, f) in enumerate(Descriptors._descList):
                try:
                    d[j] = f(m)
                except Exception:
                    d[j] = 0
        fp_rows.append(np.log1p(fp))
        desc_rows.append(d)
    desc = np.nan_to_num(np.array(desc_rows), nan=0, posinf=0, neginf=0)
    return np.array(fp_rows), desc


def cached(path, build):
    if os.path.exists(path):
        return np.load(path, allow_pickle=True)
    arrs = build()
    np.savez_compressed(path, **arrs)
    return np.load(path, allow_pickle=True)


drugs = sorted(df.Drug.unique())
targets = sorted(df.Target.unique())
tag = "smoke" if args.smoke else "full"
dz = cached(f"features/drug_{tag}.npz", lambda: dict(zip(["morgan", "desc"], drug_features(drugs))) | {"keys": np.array(drugs, dtype=object)})
tz = cached(f"features/target_{tag}.npz", lambda: {"kmer": np.array([protein_features(t) for t in targets]), "keys": np.array(targets, dtype=object)})
D_IDX = {s: i for i, s in enumerate(dz["keys"])}
T_IDX = {s: i for i, s in enumerate(tz["keys"])}
_desc = np.nan_to_num(dz["desc"].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
_desc = np.sign(_desc) * np.log1p(np.abs(_desc))   # a few RDKit descriptors reach 1e10 or more: signed log keeps them finite and comparable
DRUG = {"morgan": dz["morgan"], "desc": _desc.astype(np.float32)}
TARGET = {"kmer": tz["kmer"]}


def load_emb(path, keys_index, name):
    if not os.path.exists(path):
        return None
    z = np.load(path, allow_pickle=True)
    idx = {s: i for i, s in enumerate(z["keys"])}
    if not all(k in idx for k in keys_index):
        print(f"{path}: does not cover all keys, ignored")
        return None
    emb = z["emb"]   # read the array once: indexing the NpzFile inside the loop decompresses it every time
    return emb[[idx[k] for k in keys_index]].astype(np.float32)


_de = load_emb("embeddings/drug_emb.npz", list(D_IDX), "drug")
_te = load_emb("embeddings/target_emb.npz", list(T_IDX), "target")
if _de is not None:
    DRUG["emb"] = _de
if _te is not None:
    TARGET["emb"] = _te

# variant = (drug blocks, target blocks, loss)
VARIANTS = {
    "morgan_kmer_mse": (["morgan"], ["kmer"], "mse"),
    "morgan_kmer_censored": (["morgan"], ["kmer"], "censored"),
    "morgan_kmer_drop": (["morgan"], ["kmer"], "drop"),
    "morgandesc_kmer_censored": (["morgan", "desc"], ["kmer"], "censored"),
}
if "emb" in TARGET:
    VARIANTS["morgandesc_esm_censored"] = (["morgan", "desc"], ["emb"], "censored")
    VARIANTS["morgandesc_esm_mse"] = (["morgan", "desc"], ["emb"], "mse")
if "emb" in DRUG and "emb" in TARGET:
    VARIANTS["chem_esm_censored"] = (["emb"], ["emb"], "censored")
    VARIANTS["chemmorgandesc_esm_censored"] = (["morgan", "desc", "emb"], ["emb"], "censored")
names = list(VARIANTS) if args.variants == "all" else args.variants.split(",")

# ---------------------------------------------------------------- splits and metrics


def make_split(kind, seed):
    if kind == "random":
        trv, te = train_test_split(df.index, test_size=0.2, random_state=seed)
        tr, va = train_test_split(trv, test_size=0.125, random_state=seed)
        return np.array(tr), np.array(va), np.array(te)
    key = "Drug" if kind == "cold_drug" else "Target"
    g = df[key].to_numpy()
    trv, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(df, groups=g))
    tr, va = next(GroupShuffleSplit(1, test_size=0.125, random_state=seed).split(df.iloc[trv], groups=g[trv]))
    return trv[tr], trv[va], te


def ci(y, p, n=200_000, seed=0):
    """Concordance index on a random sample of pairs (exact CI is O(n^2))."""
    r = np.random.default_rng(seed)
    i, j = r.integers(0, len(y), n), r.integers(0, len(y), n)
    m = y[i] != y[j]
    i, j = i[m], j[m]
    d = (y[i] - y[j]) * (p[i] - p[j])
    return float(((d > 0).sum() + 0.5 * (p[i] == p[j]).sum()) / len(i))


def metrics(y, p):
    return {"n": int(len(y)), "rmse": float(np.sqrt(np.mean((y - p) ** 2))), "mae": float(np.mean(np.abs(y - p))),
            "pearson": float(pearsonr(y, p)[0]), "spearman": float(spearmanr(y, p)[0]), "ci": ci(y, p)}


def score(sub, pred):
    y = sub.pKd.to_numpy(float)
    c = sub.cens.to_numpy()
    out = {"all": metrics(y, pred)}
    if (~c).sum() > 10:
        out["uncensored"] = metrics(y[~c], pred[~c])
    # censored pairs: a good model predicts them <= 5; report how often, and how far above 5 it goes
    out["censored_pred_le_5.5"] = float(np.mean(pred[c] <= 5.5)) if c.any() else float("nan")
    out["censored_mean_pred"] = float(pred[c].mean()) if c.any() else float("nan")
    return out


# ---------------------------------------------------------------- model


def matrix(sub, dblocks, tblocks):
    di = sub.Drug.map(D_IDX).to_numpy()
    ti = sub.Target.map(T_IDX).to_numpy()
    d = np.concatenate([DRUG[b][di] for b in dblocks], 1)
    t = np.concatenate([TARGET[b][ti] for b in tblocks], 1)
    return np.concatenate([d, t], 1).astype(np.float32)


def run(name, split, seed):
    dblocks, tblocks, loss_kind = VARIANTS[name]
    tr, va, te = [df.iloc[i] for i in make_split(split, seed)]
    if loss_kind == "drop":
        tr = tr[~tr.cens]
    Xtr, Xva, Xte = (matrix(s, dblocks, tblocks) for s in (tr, va, te))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xva, Xte = (np.clip((x - mu) / sd, -5, 5) for x in (Xtr, Xva, Xte))   # clip: a few RDKit descriptors have huge outliers
    ymu = float(tr.pKd.mean())
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = nn.Sequential(nn.Linear(Xtr.shape[1], 1024), nn.ReLU(), nn.Dropout(0.3), nn.Linear(1024, 512), nn.ReLU(),
                        nn.Dropout(0.3), nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 1)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-2)
    xt, yt = torch.tensor(Xtr).to(DEV), torch.tensor(tr.pKd.to_numpy(np.float32)).to(DEV)
    ct = torch.tensor(tr.cens.to_numpy()).to(DEV)
    xv = torch.tensor(Xva).to(DEV)
    best, best_state, bad = 1e9, None, 0
    for epoch in range(args.epochs):
        net.train()
        perm = torch.randperm(len(xt), device=DEV)
        for k in range(0, len(xt), 512):
            b = perm[k:k + 512]
            p = net(xt[b]).squeeze(1) + ymu
            if loss_kind == "censored":
                err = torch.where(ct[b], torch.relu(p - CENSOR), p - yt[b])
            else:
                err = p - yt[b]
            loss = (err ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = net(xv).squeeze(1).cpu().numpy() + ymu
        yv, cv = va.pKd.to_numpy(float), va.cens.to_numpy()
        # model selection on validation: same rule as the training loss, so the choice matches what was optimised
        if loss_kind == "censored":
            e = np.where(cv, np.maximum(pv - CENSOR, 0), pv - yv)
        elif loss_kind == "drop":
            e = (pv - yv)[~cv]
        else:
            e = pv - yv
        v = float(np.sqrt(np.mean(e ** 2)))
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: x.clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    if best_state is None:
        raise RuntimeError(f"{name}: validation error was never finite (NaN in the features?)")
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred = net(torch.tensor(Xte).to(DEV)).squeeze(1).cpu().numpy() + ymu
    res = score(te, pred)
    res["epochs_run"] = epoch + 1
    # baseline: mean pKd of the protein (cold drug / random) or of the drug (cold target) in the training part
    key = "Drug" if split == "cold_target" else "Target"
    m = tr.groupby(key).pKd.mean()
    res["baseline_mean_of_" + key.lower()] = score(te, te[key].map(m).fillna(tr.pKd.mean()).to_numpy())["all"]["rmse"]
    return res


seeds = [int(s) for s in args.seeds.split(",")]
path = os.path.join(OUT, "runs.json")
runs = json.load(open(path)) if os.path.exists(path) else {}
for split in args.splits.split(","):
    for name in names:
        for seed in seeds:
            k = f"{split}|{name}|{seed}"
            if k in runs:
                continue
            t0 = time.time()
            runs[k] = run(name, split, seed)
            json.dump(runs, open(path, "w"), indent=1)
            a = runs[k]["all"]
            print(f"{k:55s} rmse {a['rmse']:.3f}  pearson {a['pearson']:.3f}  ci {a['ci']:.3f}  ({time.time() - t0:.0f}s)", flush=True)

# ---------------------------------------------------------------- summary table (mean +/- sd over seeds)
rows = []
for split in args.splits.split(","):
    for name in names:
        rs = [runs[f"{split}|{name}|{s}"] for s in seeds if f"{split}|{name}|{s}" in runs]
        if not rs:
            continue

        def ms(f):
            v = np.array([f(r) for r in rs], float)
            return f"{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f}"
        rows.append({"split": split, "variant": name, "seeds": len(rs),
                     "RMSE (all)": ms(lambda r: r["all"]["rmse"]),
                     "RMSE (uncens.)": ms(lambda r: r["uncensored"]["rmse"]),
                     "Pearson": ms(lambda r: r["all"]["pearson"]),
                     "Spearman": ms(lambda r: r["all"]["spearman"]),
                     "CI": ms(lambda r: r["all"]["ci"]),
                     "censored <=5.5": ms(lambda r: r["censored_pred_le_5.5"]),
                     "mean-baseline RMSE": ms(lambda r: [v for k, v in r.items() if k.startswith("baseline_mean_of_")][0])})
table = pd.DataFrame(rows)
print("\n" + table.to_string(index=False))
table.to_csv(os.path.join(OUT, "summary.csv"), index=False)
md = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
md += ["| " + " | ".join(str(v) for v in r) + " |" for r in table.itertuples(index=False)]
open(os.path.join(OUT, "summary.md"), "w").write("\n".join(md) + "\n")
