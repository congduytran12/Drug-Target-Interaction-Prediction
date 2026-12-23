"""Is a drug-protein pair inside the region where the deployed model was trained and tested?

The model (dti_mlp.py) sees a Morgan fingerprint of the drug and k-mer frequencies of the protein. Its error is
much larger for drugs unlike any training drug and for proteins it never saw, so every prediction gets a label:

    inside   the drug is close to a training drug (Tanimoto similarity >= close) and the protein was in training
    edge     the drug is only moderately similar (far <= similarity < close)
    outside  the drug is far from every training drug (similarity < far) or this exact protein sequence was not in training

The thresholds and the typical error of each level are read from DTI_MLP/applicability.json; the training drugs
and proteins from DTI_MLP/applicability.npz. build_applicability.py writes both from the model's own held-out
test pairs and must be run again after every retraining.

Needs only numpy and rdkit (no torch), so the web app and its tests start fast.
"""
import glob
import hashlib
import json
import os

import numpy as np

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
FP_RADIUS = 2
FP_SIZE = 2048
LEVELS = ("inside", "edge", "outside")
# The typical error comes from a group of held-out pairs: one per level, and "outside" is split by its reason.
GROUPS = ("inside", "edge", "outside_drug", "outside_protein")
_GENERATOR = None


def morgan_bits(mol):
    """Indices (uint16) of the set bits of the radius-2, 2048-bit Morgan fingerprint, the bits the model's count features come from."""
    global _GENERATOR
    if _GENERATOR is None:
        from rdkit.Chem import rdFingerprintGenerator
        _GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_SIZE)
    if mol is None:
        return np.zeros(0, np.uint16)
    return np.flatnonzero(_GENERATOR.GetCountFingerprintAsNumPy(mol)).astype(np.uint16)


def protein_key(sequence):
    """SHA-1 of the sequence as the model sees it: upper case and only the 20 standard amino-acid letters."""
    seq = "".join(a for a in str(sequence).upper() if a in AMINO_ACIDS)
    return hashlib.sha1(seq.encode("ascii")).digest()


def model_sha256(folder):
    """SHA-256 of the model file in `folder`: model.pt, or model.pt.part00, part01, ... joined in order (as dti_mlp.Predictor does)."""
    path = os.path.join(folder, "model.pt")
    parts = sorted(glob.glob(path + ".part*"))
    files = parts if parts and not os.path.exists(path) else [path]
    digest = hashlib.sha256()
    for name in files:
        with open(name, "rb") as f:
            digest.update(f.read())
    return digest.hexdigest()


def fold_text(error):
    """'about 6-fold in Kd' for a typical error of 0.8 pKd units."""
    return "about %d-fold in Kd" % round(10 ** error)


def save(folder, smiles, indptr, indices, protein_keys, info):
    """Write applicability.npz and applicability.json (the format Domain.load reads). protein_keys: rows of 20 bytes (SHA-1)."""
    if any("\n" in s for s in smiles):
        raise ValueError("the SMILES are stored one per line")
    np.savez_compressed(os.path.join(folder, "applicability.npz"), indptr=np.asarray(indptr, np.int32),
                        indices=np.asarray(indices, np.uint16), smiles=np.frombuffer("\n".join(smiles).encode("utf-8"), np.uint8),
                        protein_keys=np.asarray(protein_keys, np.uint8).reshape(-1, 20))
    with open(os.path.join(folder, "applicability.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
        f.write("\n")


class Domain:
    """Training drugs (as fingerprints) and proteins (as hashes) plus the measured error of each level.

    Use Domain.load(folder). In tests, build one from arrays: Domain(indptr, indices, smiles, protein_keys, info).
    """

    def __init__(self, indptr, indices, smiles, protein_keys, info):
        indptr = np.asarray(indptr, dtype=np.int64)
        indices = np.asarray(indices, dtype=np.int64)
        if len(smiles) != len(indptr) - 1:
            raise ValueError("%d SMILES for %d fingerprints" % (len(smiles), len(indptr) - 1))
        self.smiles = list(smiles)
        self.info = info
        self.close = float(info["thresholds"]["close"])
        self.far = float(info["thresholds"]["far"])
        self._proteins = frozenset(bytes(k) for k in protein_keys)
        # inverted index: for every bit, which training drugs have it. One similarity search then touches
        # only the drugs that share a bit with the query, and needs no per-drug fingerprint objects.
        self._n_bits = np.diff(indptr)
        drug_of_bit = np.repeat(np.arange(len(self.smiles), dtype=np.int32), self._n_bits)
        order = np.argsort(indices, kind="stable")
        self._bit_drugs = drug_of_bit[order]
        self._bit_start = np.searchsorted(indices[order], np.arange(FP_SIZE + 1))

    @classmethod
    def load(cls, folder):
        with np.load(os.path.join(folder, "applicability.npz")) as z:
            indptr, indices = z["indptr"], z["indices"]
            smiles = z["smiles"].tobytes().decode("utf-8").split("\n")
            protein_keys = [bytes(k) for k in z["protein_keys"]]
        with open(os.path.join(folder, "applicability.json"), encoding="utf-8") as f:
            info = json.load(f)
        return cls(indptr, indices, smiles, protein_keys, info)

    def similarity(self, bits):
        """Tanimoto similarity of a fingerprint (indices of its set bits) to every training drug."""
        bits = np.asarray(bits, dtype=np.int64)
        shared = np.zeros(len(self.smiles), dtype=np.int64)
        for b in bits:
            shared[self._bit_drugs[self._bit_start[b]:self._bit_start[b + 1]]] += 1
        union = len(bits) + self._n_bits - shared
        return shared / np.maximum(union, 1)

    def level(self, similarity, protein_in_training):
        """('inside' | 'edge' | 'outside', group) where group names the held-out pairs whose error describes this level."""
        if not protein_in_training:
            return "outside", "outside_protein"
        if similarity < self.far:
            return "outside", "outside_drug"
        if similarity < self.close:
            return "edge", "edge"
        return "inside", "inside"

    def closest(self, mol):
        """(index of the most similar training drug, its Tanimoto similarity). Rounded once, so every label agrees with the number shown next to it."""
        sims = self.similarity(morgan_bits(mol))
        nearest = int(np.argmax(sims))
        return nearest, round(float(sims[nearest]), 3)

    def knows_protein(self, sequence):
        """True when exactly this sequence (standard letters only) was among the training proteins."""
        return protein_key(sequence) in self._proteins

    def assess(self, mol, sequence):
        """Label one pair. mol is an RDKit molecule, sequence a protein sequence."""
        nearest, similarity = self.closest(mol)
        known = self.knows_protein(sequence)
        level, group = self.level(similarity, known)
        stats = self.info["levels"][group]
        error = round(float(stats["rmse_uncensored"]), 2)
        return {
            "domain": level,
            "drug_similarity": similarity,
            "nearest_training_drug": self.smiles[nearest],
            "protein_in_training": known,
            "typical_error_pKd": error,
            "message": self.message(level, group, similarity, error, stats["n"]),
        }

    def message(self, level, group, similarity, error, n_group):
        shown = round(error, 1)
        typical = "On held-out pairs like this the typical error was %.1f pKd units (%s)." % (shown, fold_text(shown))
        if group == "outside_protein":
            text = ("This exact protein sequence was not in the training data (a mutant or isoform of a trained "
                    "protein counts as new), so the model is extrapolating.")
            if similarity < self.far:
                text += " The drug is also unlike any training drug (closest Tanimoto similarity %.3f)." % similarity
            return "%s Only %d held-out pairs fall in this group, so the error is a rough estimate: about %.1f pKd units (%s)." % (
                text, n_group, shown, fold_text(shown))
        if level == "inside":
            return ("The drug is similar to drugs the model was trained on (closest Tanimoto similarity %.3f) and the "
                    "protein was in the training data. %s" % (similarity, typical))
        if level == "edge":
            return ("The drug is only moderately similar to the training drugs (closest Tanimoto similarity %.3f), so "
                    "expect a larger error. %s" % (similarity, typical))
        return ("The drug is unlike any training drug (closest Tanimoto similarity %.3f), so the model is "
                "extrapolating. %s" % (similarity, typical))
