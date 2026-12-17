"""Train the DTI model to predict pKd = 9 - log10(Kd in nM) instead of the min-max score of train.py.

    python train_logkd.py            # 30 epochs, needs an NVIDIA GPU, saves to DTI_Model_logkd/
    python train_logkd.py --smoke    # 1500 pairs, 1 epoch, saves to DTI_Model_logkd_smoke/

Same architecture and hyperparameters as train.py; data comes from BindingDB.csv (written by train.py).
Split: random 70% / 10% / 20% (seed 1), duplicated drug-target pairs averaged. Test metrics are printed
and saved next to the model in metrics.json. The deployed model in DTI_Model/ is not touched.
"""
import argparse, json, os, warnings
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split
from lifelines.utils import concordance_index

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--batch-size", type=int, default=128)
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()
EPOCHS = 1 if args.smoke else args.epochs
OUT = "DTI_Model_logkd_smoke" if args.smoke else "DTI_Model_logkd"

import torch
print("PyTorch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
if not torch.cuda.is_available() and not args.smoke:
    raise SystemExit("No CUDA GPU found: install the CUDA build of PyTorch first.")
from DeepPurpose import utils
from DeepPurpose import DTI as models

df = pd.read_csv("BindingDB.csv", index_col=0)[["Drug", "Target", "Y"]].dropna()
df = df[(df.Y >= 0.001) & (df.Y <= 1_000_000)]            # nM, same filter as train.py
df["pKd"] = 9 - np.log10(df.Y)
df = df.groupby(["Drug", "Target"], as_index=False).agg(pKd=("pKd", "mean"))
if args.smoke:
    df = df.sample(min(1500, len(df)), random_state=args.seed)
df = df.reset_index(drop=True)
trval, test = train_test_split(df, test_size=0.2, random_state=args.seed)
train, val = train_test_split(trval, test_size=0.1 / 0.8, random_state=args.seed)
print(f"{len(df)} pairs | train {len(train)} | val {len(val)} | test {len(test)}")


def process(part):
    return utils.data_process(part.Drug.to_numpy(), part.Target.to_numpy(), part.pKd.to_numpy(),
                              "Transformer", "CNN", split_method="no_split")


config = utils.generate_config(drug_encoding="Transformer", target_encoding="CNN",
                               cls_hidden_dims=[1024, 1024, 512], train_epoch=EPOCHS, LR=1e-4,
                               batch_size=args.batch_size, hidden_dim_drug=128, mpnn_hidden_size=128, mpnn_depth=3,
                               cnn_target_filters=[32, 64, 96], cnn_target_kernels=[4, 8, 12])
model = models.model_initialize(**config)
test_p = process(test)
model.train(process(train), process(val), test_p)
model.save_model(OUT)

y, pred = test.pKd.to_numpy(float), np.asarray(model.predict(test_p), float)
metrics = {"target": "pKd = 9 - log10(Kd in nM)", "n_test": int(len(y)), "epochs": EPOCHS,
           "rmse": float(np.sqrt(np.mean((y - pred) ** 2))), "pearson": float(pearsonr(y, pred)[0]),
           "spearman": float(spearmanr(y, pred)[0]), "ci": float(concordance_index(y, pred))}
json.dump(metrics, open(os.path.join(OUT, "metrics.json"), "w"), indent=2)
print("\nTest metrics:", json.dumps(metrics, indent=2))
print(f"\nSaved to {OUT}/. Send me {OUT}/metrics.json.")
