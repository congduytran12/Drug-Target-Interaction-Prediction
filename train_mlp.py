"""Train the deployed model: MLP on Morgan count fingerprint + protein k-mer frequencies, target pKd.

    python train_mlp.py            # reads BindingDB.csv (prepare_data.py), saves DTI_MLP/model.pt and metrics.json
    python train_mlp.py --smoke    # 2500 pairs, 3 epochs, saves to DTI_MLP_smoke/

Same data, random 70/10/20 split, loss ("mse") and training settings as the `morgan_kmer_mse` row of
dti_improve.py, so metrics.json matches the README table. Runs in a few minutes on a CPU.
"""
import argparse, json, os, warnings
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split

from dti_mlp import N_FEATURES, build_net, morgan_features, protein_features

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")
ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--data", default="BindingDB.csv")
args = ap.parse_args()
OUT = "DTI_MLP_smoke" if args.smoke else "DTI_MLP"
EPOCHS = 3 if args.smoke else args.epochs
CENSOR = 5.0
torch.set_num_threads(max(1, os.cpu_count() or 1))

df = pd.read_csv(args.data, index_col=0)[["Drug", "Target", "Y"]].dropna()
df = df[(df.Y >= 0.001) & (df.Y <= 1_000_000)]            # nM
df["pKd"] = 9 - np.log10(df.Y)
df = df.groupby(["Drug", "Target"], as_index=False).agg(pKd=("pKd", "mean"))
if args.smoke:
    df = df.sample(2500, random_state=0)
df = df.reset_index(drop=True)
print(f"{len(df)} pairs | {df.Drug.nunique()} drugs | {df.Target.nunique()} proteins")

drug_fp = {s: morgan_features(Chem.MolFromSmiles(s)) for s in df.Drug.unique()}
prot_fp = {t: protein_features(t) for t in df.Target.unique()}


def matrix(sub):
    return np.stack([np.concatenate([drug_fp[d], prot_fp[t]]) for d, t in zip(sub.Drug, sub.Target)]).astype(np.float32)


trv, te = train_test_split(df.index, test_size=0.2, random_state=args.seed)
tr, va = train_test_split(trv, test_size=0.125, random_state=args.seed)
tr, va, te = df.loc[tr], df.loc[va], df.loc[te]
print(f"train {len(tr)} | val {len(va)} | test {len(te)}")
Xtr, Xva, Xte = matrix(tr), matrix(va), matrix(te)
assert Xtr.shape[1] == N_FEATURES
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
Xtr, Xva, Xte = (np.clip((x - mu) / sd, -5, 5).astype(np.float32) for x in (Xtr, Xva, Xte))
ymu = float(tr.pKd.mean())

torch.manual_seed(args.seed)
net = build_net()
opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=1e-2)
xt, yt, xv = torch.tensor(Xtr), torch.tensor(tr.pKd.to_numpy(np.float32)), torch.tensor(Xva)
yv = va.pKd.to_numpy(float)
best, best_state, bad = 1e9, None, 0
for epoch in range(EPOCHS):
    net.train()
    perm = torch.randperm(len(xt))
    for k in range(0, len(xt), 512):
        b = perm[k:k + 512]
        loss = ((net(xt[b]).squeeze(1) + ymu - yt[b]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        v = float(np.sqrt(np.mean((net(xv).squeeze(1).numpy() + ymu - yv) ** 2)))
    print(f"epoch {epoch + 1:2d}  val RMSE {v:.3f}", flush=True)
    if v < best - 1e-4:
        best, bad = v, 0
        best_state = {k: x.clone() for k, x in net.state_dict().items()}
    else:
        bad += 1
        if bad >= 8:
            break
if best_state is None:
    raise SystemExit("validation error was never finite")
net.load_state_dict(best_state)
net.eval()
with torch.no_grad():
    pred = net(torch.tensor(Xte)).squeeze(1).numpy() + ymu


def ci(y, p, n=200_000):
    r = np.random.default_rng(0)
    i, j = r.integers(0, len(y), n), r.integers(0, len(y), n)
    m = y[i] != y[j]
    i, j = i[m], j[m]
    d = (y[i] - y[j]) * (p[i] - p[j])
    return float(((d > 0).sum() + 0.5 * (p[i] == p[j]).sum()) / len(i))


def metrics(y, p):
    return {"n_test": int(len(y)), "rmse": float(np.sqrt(np.mean((y - p) ** 2))), "pearson": float(pearsonr(y, p)[0]),
            "spearman": float(spearmanr(y, p)[0]), "ci": ci(y, p)}


y = te.pKd.to_numpy(float)
cens = np.abs(y - CENSOR) < 1e-6
report = {"target": "pKd = 9 - log10(Kd in nM)", "split": f"random 70/10/20, seed {args.seed}", "epochs_run": epoch + 1,
          "all_pairs": metrics(y, pred), "uncensored_pairs": metrics(y[~cens], pred[~cens]),
          "censored_at_pKd5_share": float(cens.mean()), "censored_predicted_le_5.5": float(np.mean(pred[cens] <= 5.5))}
os.makedirs(OUT, exist_ok=True)
torch.save({"state_dict": net.state_dict(), "mu": torch.tensor(mu), "sd": torch.tensor(sd), "ymu": ymu}, os.path.join(OUT, "model.pt"))
json.dump(report, open(os.path.join(OUT, "metrics.json"), "w"), indent=2)
print(json.dumps(report, indent=2))
