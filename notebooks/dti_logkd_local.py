"""Local version of dti_logkd_colab.ipynb (Windows/Linux, NVIDIA GPU).

Run from the repository root:
    python notebooks/dti_logkd_local.py              # full run, 30 epochs per split
    python notebooks/dti_logkd_local.py --smoke      # tiny run to check the setup

Each finished split is written to results/ and skipped on the next run, so you
can stop it (Ctrl+C) and start it again.
"""
import argparse, json, os, warnings
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from lifelines.utils import concordance_index

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true", help="1500 pairs, 1 epoch, results in results_smoke/")
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--batch-size", type=int, default=128)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--splits", default="random,cold_drug,cold_target")
args = ap.parse_args()

SEED, LR = args.seed, 1e-4
EPOCHS = 1 if args.smoke else args.epochs
SUBSAMPLE = 1500 if args.smoke else None
OUT = "results_smoke" if args.smoke else "results"
os.makedirs(OUT, exist_ok=True)

import torch
print("PyTorch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
if not torch.cuda.is_available() and not args.smoke:
    raise SystemExit("No CUDA GPU found: install the CUDA build of PyTorch (see the README of this script).")
from DeepPurpose import utils
from DeepPurpose import DTI as models

df = pd.read_csv("BindingDB.csv", index_col=0)[["Drug", "Target", "Y"]].dropna()
df = df[(df.Y >= 0.001) & (df.Y <= 1_000_000)]
df["pKd"] = 9 - np.log10(df.Y)
df = df.groupby(["Drug", "Target"], as_index=False).agg(pKd=("pKd", "mean"))
if SUBSAMPLE:
    df = df.sample(min(SUBSAMPLE, len(df)), random_state=SEED)
df = df.reset_index(drop=True)
print(f"{len(df)} pairs | {df.Drug.nunique()} drugs | {df.Target.nunique()} proteins")


def group_split(data, key, seed, val_frac=0.1, test_frac=0.2):
    groups = data[key].to_numpy()
    trval, test = next(GroupShuffleSplit(1, test_size=test_frac, random_state=seed).split(data, groups=groups))
    tr, va = next(GroupShuffleSplit(1, test_size=val_frac / (1 - test_frac), random_state=seed)
                  .split(data.iloc[trval], groups=groups[trval]))
    return data.iloc[trval[tr]], data.iloc[trval[va]], data.iloc[test]


def random_split(data, seed, val_frac=0.1, test_frac=0.2):
    trval, test = train_test_split(data, test_size=test_frac, random_state=seed)
    tr, va = train_test_split(trval, test_size=val_frac / (1 - test_frac), random_state=seed)
    return tr, va, test


SPLITS = {"random": random_split(df, SEED),
          "cold_drug": group_split(df, "Drug", SEED),
          "cold_target": group_split(df, "Target", SEED)}
assert not set(SPLITS["cold_drug"][2].Drug) & set(SPLITS["cold_drug"][0].Drug)
assert not set(SPLITS["cold_target"][2].Target) & set(SPLITS["cold_target"][0].Target)
for n, (tr, va, te) in SPLITS.items():
    print(f"{n:12s} train {len(tr):6d} | val {len(va):5d} | test {len(te):5d}")

DRUG_ENC, TARGET_ENC = "Transformer", "CNN"


def evaluate(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    return {"n": int(len(y)), "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
            "pearson": float(pearsonr(y, pred)[0]), "spearman": float(spearmanr(y, pred)[0]),
            "ci": float(concordance_index(y, pred))}


def evaluate_const(y, pred):
    y = np.asarray(y, float)
    return {"n": int(len(y)), "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
            "pearson": float("nan"), "spearman": float("nan"), "ci": 0.5}


def baselines(train, test, key):
    mean = train.pKd.mean()
    by_key = train.groupby(key).pKd.mean()
    return {"train_mean": evaluate_const(test.pKd, np.full(len(test), mean)),
            f"{key.lower()}_mean": evaluate(test.pKd, test[key].map(by_key).fillna(mean))}


def process(part):
    return utils.data_process(part.Drug.to_numpy(), part.Target.to_numpy(), part.pKd.to_numpy(),
                              DRUG_ENC, TARGET_ENC, split_method="no_split")


def run(name, train, val, test):
    config = utils.generate_config(drug_encoding=DRUG_ENC, target_encoding=TARGET_ENC,
                                   cls_hidden_dims=[1024, 1024, 512], train_epoch=EPOCHS, LR=LR,
                                   batch_size=args.batch_size, hidden_dim_drug=128, mpnn_hidden_size=128, mpnn_depth=3,
                                   cnn_target_filters=[32, 64, 96], cnn_target_kernels=[4, 8, 12])
    model = models.model_initialize(**config)
    test_p = process(test)
    model.train(process(train), process(val), test_p)
    pred = np.asarray(model.predict(test_p), float)
    key = "Drug" if name == "cold_target" else "Target"
    model.save_model(os.path.join(OUT, f"model_{name}"))
    return {"model": evaluate(test.pKd, pred), "baselines": baselines(train, test, key),
            "train_size": len(train), "epochs": EPOCHS}, pred


results = {}
for name in args.splits.split(","):
    tr, va, te = SPLITS[name]
    path, pred_path = os.path.join(OUT, f"result_{name}.json"), os.path.join(OUT, f"pred_{name}.npy")
    if os.path.exists(path):
        results[name] = json.load(open(path)); print("already done:", name)
    else:
        print(f"\n===== {name} =====")
        results[name], pred = run(name, tr, va, te)
        json.dump(results[name], open(path, "w"), indent=2); np.save(pred_path, pred)
    print(name, json.dumps(results[name]["model"]))

rows = []
for name, r in results.items():
    rows.append({"split": name, "method": "DeepPurpose (Transformer + CNN)", **r["model"]})
    for b, m in r["baselines"].items():
        rows.append({"split": name, "method": b, **m})
table = pd.DataFrame(rows).set_index(["split", "method"]).round(3)
print("\n", table.to_string())
table.to_csv(os.path.join(OUT, "dti_metrics.csv"))
json.dump(results, open(os.path.join(OUT, "dti_metrics.json"), "w"), indent=2)
print("\nDone. Send me results/dti_metrics.json (or paste the table above).")
