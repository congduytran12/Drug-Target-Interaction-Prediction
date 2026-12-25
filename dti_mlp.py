"""Features, network and predictor of the deployed model: MLP on Morgan count fingerprint + protein k-mer frequencies.

Shared by train_mlp.py (training), app.py (serving) and dti_improve.py (experiments), so the three always
compute the features the same way. Only needs numpy, torch and rdkit.
"""
import glob
import hashlib
import io
import os
import numpy as np
import torch
from torch import nn

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA)}
CT_GROUP = {}
for _g, _letters in enumerate(["AGV", "ILFP", "YMTS", "HNQW", "RK", "DE", "C"]):
    for _a in _letters:
        CT_GROUP[_a] = _g

FP_SIZE = 2048
PROTEIN_DIM = 20 + 400 + 343 + 1
N_FEATURES = FP_SIZE + PROTEIN_DIM
_MORGAN = None


def protein_features(seq):
    """Amino-acid composition (20) + dipeptide composition (400) + conjoint triad (343), each as frequencies, + log length."""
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


def morgan_features(mol):
    """log(1 + count) of the radius-2 Morgan fingerprint folded to 2048 bits; zeros when the molecule is None."""
    global _MORGAN
    if _MORGAN is None:
        from rdkit.Chem import rdFingerprintGenerator
        _MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_SIZE)
    if mol is None:
        return np.zeros(FP_SIZE, np.float32)
    return np.log1p(_MORGAN.GetCountFingerprintAsNumPy(mol).astype(np.float32))


def build_net(n_in=N_FEATURES):
    return nn.Sequential(nn.Linear(n_in, 1024), nn.ReLU(), nn.Dropout(0.3), nn.Linear(1024, 512), nn.ReLU(),
                         nn.Dropout(0.3), nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 1))


class Predictor:
    """Loads model.pt written by train_mlp.py: weights, feature mean/std and the mean pKd added to the output.

    The repository stores the file as model.pt.part00, part01, ... (each under 3.5 MB, so it can be uploaded
    from a browser); if model.pt itself is missing the parts are joined in memory.
    """

    def __init__(self, path):
        parts = sorted(glob.glob(path + ".part*"))
        if parts and not os.path.exists(path):
            data = b"".join(open(p, "rb").read() for p in parts)
        else:
            with open(path, "rb") as f:
                data = f.read()
        # The hash is of the bytes the network is built from, not of the file as it is on disk later: the files that
        # describe this model (applicability.json, uncertainty.json) are checked against it (applicability.check_same_model).
        self.sha256 = hashlib.sha256(data).hexdigest()
        ckpt = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        self.mu = ckpt["mu"].numpy()
        self.sd = ckpt["sd"].numpy()
        self.ymu = float(ckpt["ymu"])
        self.net = build_net(len(self.mu))
        self.net.load_state_dict(ckpt["state_dict"])
        self.net.eval()

    def predict(self, mol, sequence):
        """pKd = 9 - log10(Kd in nM) for an RDKit molecule and a protein sequence."""
        x = np.concatenate([morgan_features(mol), protein_features(sequence)])
        x = np.clip((x - self.mu) / self.sd, -5, 5).astype(np.float32)
        with torch.no_grad():
            return float(self.net(torch.from_numpy(x)[None]).item()) + self.ymu
