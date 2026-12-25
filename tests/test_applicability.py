"""Applicability-domain labels: the similarity search against an independent RDKit calculation, the level rules, the
file format, and checks that the committed files describe the committed model and the data it was trained on.

Needs numpy and rdkit. The two tests that rebuild the training split also need pandas and scikit-learn (skipped
without them), and the one that compares with the model's own features needs torch.
"""
import os
import sys

import numpy as np
import pytest
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import applicability  # noqa: E402

RDLogger.DisableLog("rdApp.*")
MODEL_DIR = os.path.join(ROOT, "DTI_MLP")

SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",                       # aspirin
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",                  # caffeine
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",                  # ibuprofen
    "NS(=O)(=O)c1ccccc1",                          # benzenesulfonamide
    "NS(=O)(=O)c1ccc(C)cc1",                       # toluenesulfonamide
    "CCO", "CCN", "c1ccccc1", "Oc1ccccc1", "CC(=O)N", "C1CCCCC1", "OC(=O)CC(O)(CC(O)=O)C(O)=O",
    "CN1CCC[C@H]1c1cccnc1", "O=C(O)c1ccccc1O", "CC(=O)Nc1ccc(O)cc1", "c1ccc2[nH]ccc2c1",
]
PROTEINS = ["MKTAYIAKQRQISFVKSHFSRQ", "MSHHWGYGKHNGPEHWHKDF", "GGGGSGGGGS"]


def tiny_domain(thresholds=(0.5, 0.7), smiles=SMILES[:8], proteins=PROTEINS[:2]):
    """A Domain over a few drugs, with made-up typical errors (0.8 / 1.0 / 1.4 / 1.4)."""
    bits = [applicability.morgan_bits(Chem.MolFromSmiles(s)) for s in smiles]
    indptr = np.concatenate([[0], np.cumsum([len(b) for b in bits])])
    keys = np.frombuffer(b"".join(applicability.protein_key(p) for p in proteins), np.uint8).reshape(-1, 20)
    levels = {g: {"n": 100 + i, "rmse_uncensored": e} for i, (g, e) in enumerate(
        zip(applicability.GROUPS, (0.8, 1.0, 1.4, 1.4)))}
    info = {"thresholds": {"far": thresholds[0], "close": thresholds[1]}, "levels": levels,
            "training": {"n_drugs": len(smiles), "n_proteins": len(proteins)}}
    return applicability.Domain(indptr, np.concatenate(bits), smiles, keys, info), (indptr, np.concatenate(bits), keys, info)


def rdkit_bits(mol):
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(mol)


def test_similarity_equals_rdkits_tanimoto():
    domain, _ = tiny_domain(smiles=SMILES)
    for query in ("CC(=O)Oc1ccccc1C(=O)OC", "NS(=O)(=O)c1ccc(Cl)cc1", "CCCCCCCC", "c1ccncc1"):
        mol = Chem.MolFromSmiles(query)
        ours = domain.similarity(applicability.morgan_bits(mol))
        theirs = [DataStructs.TanimotoSimilarity(rdkit_bits(mol), rdkit_bits(Chem.MolFromSmiles(s))) for s in SMILES]
        assert np.allclose(ours, theirs, atol=1e-12), query


def test_closest_finds_the_identical_drug_and_rounds_once():
    domain, _ = tiny_domain(smiles=SMILES)
    index, similarity = domain.closest(Chem.MolFromSmiles("Cn1cnc2c1c(=O)n(C)c(=O)n2C"))
    assert domain.smiles[index] == "Cn1cnc2c1c(=O)n(C)c(=O)n2C" and similarity == 1.0
    _, partial = domain.closest(Chem.MolFromSmiles("NS(=O)(=O)c1ccc(Cl)cc1"))
    assert 0 < partial < 1 and partial == round(partial, 3)


def test_molecules_without_fingerprint_bits_do_not_break_the_search():
    domain, _ = tiny_domain()
    assert domain.similarity(np.zeros(0, np.uint16)).tolist() == [0.0] * 8
    assert len(applicability.morgan_bits(None)) == 0
    # a training drug that has no bits at all: 0 / 0 must not raise and counts as no similarity
    no_bits = applicability.Domain([0, 0], [], ["*"], [], {"thresholds": {"far": 0.5, "close": 0.7}})
    assert no_bits.similarity(applicability.morgan_bits(Chem.MolFromSmiles("CCO"))).tolist() == [0.0]


@pytest.mark.parametrize("similarity, known, expected", [
    (1.0, True, ("inside", "inside")),
    (0.7, True, ("inside", "inside")),
    (0.699, True, ("edge", "edge")),
    (0.5, True, ("edge", "edge")),
    (0.499, True, ("outside", "outside_drug")),
    (0.0, True, ("outside", "outside_drug")),
    (1.0, False, ("outside", "outside_protein")),
    (0.2, False, ("outside", "outside_protein")),
])
def test_level_rules(similarity, known, expected):
    domain, _ = tiny_domain()
    assert domain.level(similarity, known) == expected


def test_assess_a_known_drug_with_a_known_and_an_unknown_protein():
    domain, _ = tiny_domain(smiles=SMILES[:8])
    aspirin = Chem.MolFromSmiles(SMILES[0])
    inside = domain.assess(aspirin, "mktayiakqrqisfvkshfsrq")        # lower case and a known protein
    assert inside["domain"] == "inside" and inside["drug_similarity"] == 1.0 and inside["protein_in_training"] is True
    assert inside["nearest_training_drug"] == SMILES[0] and inside["typical_error_pKd"] == 0.8
    assert "6-fold" in inside["message"] and "0.8 pKd" in inside["message"]
    new_protein = domain.assess(aspirin, "AAAAAAAA")
    assert new_protein["domain"] == "outside" and new_protein["protein_in_training"] is False
    assert new_protein["typical_error_pKd"] == 1.4 and "not in the training data" in new_protein["message"]
    assert "Only 103 held-out pairs" in new_protein["message"] and "also unlike" not in new_protein["message"]


def test_assess_an_edge_drug_and_a_far_drug():
    domain, _ = tiny_domain(smiles=SMILES[:8])
    edge = domain.assess(Chem.MolFromSmiles("NS(=O)(=O)c1ccc(Cl)cc1"), PROTEINS[0])    # 0.565 to toluenesulfonamide
    far = domain.assess(Chem.MolFromSmiles("O=C(O)c1ccccc1O"), PROTEINS[0])            # 0.448 to aspirin
    assert (edge["domain"], edge["drug_similarity"]) == ("edge", 0.565) and edge["nearest_training_drug"] == SMILES[4]
    assert (far["domain"], far["drug_similarity"]) == ("outside", 0.448) and far["nearest_training_drug"] == SMILES[0]
    assert edge["typical_error_pKd"] == 1.0 and far["typical_error_pKd"] == 1.4
    assert "moderately similar" in edge["message"] and "0.565" in edge["message"] and "10-fold" in edge["message"]
    assert "unlike any training drug" in far["message"] and "extrapolating" in far["message"] and "about 25-fold" in far["message"]
    for result in (edge, far):
        assert isinstance(result["drug_similarity"], float) and isinstance(result["protein_in_training"], bool)


def test_a_new_protein_and_a_far_drug_get_one_message_that_names_both_reasons():
    domain, _ = tiny_domain(smiles=SMILES[:8])
    both = domain.assess(Chem.MolFromSmiles("OC(=O)CC(O)(CC(O)=O)C(O)=O"), "AAAAAAAA")     # citric acid: 0.143 to ibuprofen
    assert both["domain"] == "outside" and both["protein_in_training"] is False and both["drug_similarity"] < domain.far
    assert "not in the training data" in both["message"] and "also unlike any training drug" in both["message"]


def test_protein_key_ignores_case_and_characters_the_model_ignores():
    key = applicability.protein_key("MKT")
    assert applicability.protein_key("mkt") == key
    assert applicability.protein_key("M K T\n") == key and applicability.protein_key("MKTX") == key
    assert applicability.protein_key("MKA") != key and len(key) == 20


def test_fold_text():
    assert applicability.fold_text(0.8) == "about 6-fold in Kd"
    assert applicability.fold_text(1.0) == "about 10-fold in Kd"


def test_files_written_by_save_are_read_back_unchanged(tmp_path):
    domain, (indptr, indices, keys, info) = tiny_domain()
    applicability.save(str(tmp_path), domain.smiles, indptr, indices, keys, info)
    loaded = applicability.Domain.load(str(tmp_path))
    assert loaded.smiles == domain.smiles and loaded.info == info
    mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)OC")
    assert np.array_equal(loaded.similarity(applicability.morgan_bits(mol)), domain.similarity(applicability.morgan_bits(mol)))
    assert loaded.knows_protein(PROTEINS[0]) and not loaded.knows_protein(PROTEINS[2])
    with pytest.raises(ValueError, match="one per line"):
        applicability.save(str(tmp_path), ["C\nC"], [0, 1], [1], keys, info)


def saved_domain(folder, model_bytes=None):
    """tiny_domain written to `folder`, with the hash of a stand-in model file that is written next to it."""
    domain, (indptr, indices, keys, info) = tiny_domain()
    if model_bytes is not None:
        (folder / "model.pt").write_bytes(model_bytes)
        info = {**info, "model_sha256": applicability.model_sha256(str(folder))}
    applicability.save(str(folder), domain.smiles, indptr, indices, keys, info)
    return domain, (indptr, indices, keys, info)


def test_load_refuses_data_that_was_built_for_another_model(tmp_path):
    saved_domain(tmp_path, b"model of the first training run")
    assert applicability.Domain.load(str(tmp_path)).smiles  # the model is the one it was built for
    (tmp_path / "model.pt").write_bytes(b"model of the second training run")  # retrained, applicability not rebuilt
    with pytest.raises(ValueError, match="another model.*build_applicability.py"):
        applicability.Domain.load(str(tmp_path))


def test_the_model_may_be_stored_in_parts(tmp_path):
    """The deployed model is model.pt.part00, part01, ...: the hash is taken over the parts in order."""
    saved_domain(tmp_path, b"A-part|B-part|C-part")
    (tmp_path / "model.pt").rename(tmp_path / "model.pt.part00")
    (tmp_path / "model.pt.part00").write_bytes(b"A-part|")
    (tmp_path / "model.pt.part01").write_bytes(b"B-part|")
    (tmp_path / "model.pt.part02").write_bytes(b"C-part")
    assert applicability.Domain.load(str(tmp_path)).smiles
    (tmp_path / "model.pt.part01").write_bytes(b"another part")
    with pytest.raises(ValueError, match="another model"):
        applicability.Domain.load(str(tmp_path))


def test_nothing_is_compared_when_there_is_no_model_next_to_the_files(tmp_path):
    """Small folders (the tests', a copy of the two applicability files) have no model to compare with."""
    domain, (indptr, indices, keys, info) = tiny_domain()
    applicability.save(str(tmp_path), domain.smiles, indptr, indices, keys, {**info, "model_sha256": "0" * 64})
    assert applicability.Domain.load(str(tmp_path)).smiles == domain.smiles


def test_load_refuses_an_npz_and_a_json_from_different_builds(tmp_path):
    """What a build that died between its two moves would leave: new numbers of drugs in one file, old in the other."""
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    old_dir.mkdir(), new_dir.mkdir()
    saved_domain(old_dir)
    domain, (indptr, indices, keys, info) = tiny_domain(smiles=SMILES[:12])
    applicability.save(str(new_dir), domain.smiles, indptr, indices, keys, info)
    (new_dir / "applicability.json").write_bytes((old_dir / "applicability.json").read_bytes())
    with pytest.raises(ValueError, match="different builds"):
        applicability.Domain.load(str(new_dir))


def test_a_save_that_fails_halfway_leaves_the_previous_files(tmp_path, monkeypatch):
    domain, (indptr, indices, keys, info) = saved_domain(tmp_path)
    before = {name: (tmp_path / name).read_bytes() for name in ("applicability.npz", "applicability.json")}

    def disk_full(*args, **kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(applicability.json, "dump", disk_full)  # the npz is complete by then, the json is not
    bigger, (indptr2, indices2, keys2, info2) = tiny_domain(smiles=SMILES[:12])
    with pytest.raises(OSError, match="No space"):
        applicability.save(str(tmp_path), bigger.smiles, indptr2, indices2, keys2, info2)
    assert {name: (tmp_path / name).read_bytes() for name in before} == before
    assert sorted(os.listdir(tmp_path)) == sorted(before)  # no temporary files left behind
    monkeypatch.undo()
    assert applicability.Domain.load(str(tmp_path)).smiles == domain.smiles


def test_a_domain_must_have_one_smiles_per_fingerprint():
    with pytest.raises(ValueError, match="SMILES"):
        applicability.Domain([0, 1, 2], [1, 2], ["C"], [], {"thresholds": {"far": 0.5, "close": 0.7}})


# ---- the committed files -------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def committed():
    return applicability.Domain.load(MODEL_DIR)


def test_committed_files_are_consistent(committed):
    info = committed.info
    assert 0 < committed.far < committed.close <= 1
    assert info["training"]["n_drugs"] == len(committed.smiles) > 1000
    assert info["training"]["n_proteins"] == len(committed._proteins) > 100
    assert info["fingerprint"]["radius"] == applicability.FP_RADIUS and info["fingerprint"]["n_bits"] == applicability.FP_SIZE
    levels = info["levels"]
    assert set(levels) == set(applicability.GROUPS) and all(levels[g]["n"] > 0 for g in levels)
    assert abs(sum(levels[g]["share"] for g in levels) - 1) < 0.001
    for table in (levels, info["levels_validation"]):
        errs = {g: table[g]["rmse_uncensored"] for g in table}
        assert errs["inside"] < errs["edge"] < errs["outside_drug"] and errs["inside"] < errs["outside_protein"]
    errs = {g: levels[g]["rmse_uncensored"] for g in levels}
    for g in levels:
        low, high = levels[g]["rmse_uncensored_ci95"]
        assert low <= errs[g] <= high
    assert sum(r["n"] for r in info["bins"]) <= sum(levels[g]["n"] for g in levels)


def test_committed_levels_cover_the_whole_test_set(committed):
    import json
    with open(os.path.join(MODEL_DIR, "metrics.json"), encoding="utf-8") as f:
        metrics = json.load(f)
    assert sum(g["n"] for g in committed.info["levels"].values()) == metrics["all_pairs"]["n_test"]
    assert committed.info["test_rmse"] == pytest.approx(metrics["all_pairs"]["rmse"], abs=1e-4)


def test_committed_files_describe_the_committed_model(committed):
    """Retraining replaces the model files; this fails until build_applicability.py has been run on the new model."""
    assert committed.info["model_sha256"] == applicability.model_sha256(MODEL_DIR), (
        "DTI_MLP/applicability.* were built for another model: run python build_applicability.py")


def test_every_sampled_training_drug_is_closest_to_itself(committed):
    for i in np.random.default_rng(0).choice(len(committed.smiles), 60, replace=False):
        mol = Chem.MolFromSmiles(committed.smiles[i])
        if len(applicability.morgan_bits(mol)):
            assert committed.closest(mol)[1] == 1.0, committed.smiles[i]


def test_the_committed_training_set_is_the_split_of_the_committed_data(committed):
    """The training drugs and proteins in the files are the ones train_mlp.py's split gives for BindingDB.csv."""
    pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    import build_applicability
    data = os.path.join(ROOT, "BindingDB.csv")
    if not os.path.exists(data):
        pytest.skip("BindingDB.csv is not available")
    train, _, test = build_applicability.split_pairs(build_applicability.load_pairs(data), seed=1)
    assert set(committed.smiles) == set(train.Drug)
    assert {applicability.protein_key(t) for t in train.Target} == committed._proteins
    assert len(train) == committed.info["training"]["n_pairs"]
    assert len(test) == sum(g["n"] for g in committed.info["levels"].values())


def test_bit_fingerprint_agrees_with_the_models_own_features():
    pytest.importorskip("torch")   # dti_mlp imports torch
    import dti_mlp
    assert applicability.AMINO_ACIDS == dti_mlp.AA and applicability.FP_SIZE == dti_mlp.FP_SIZE
    for s in SMILES:
        mol = Chem.MolFromSmiles(s)
        assert np.array_equal(applicability.morgan_bits(mol), np.flatnonzero(dti_mlp.morgan_features(mol))), s


def test_the_predictor_hashes_the_weights_it_loaded_and_a_file_of_another_model_is_refused_against_that_hash(tmp_path):
    """Domain.load can be given the hash of the weights the server loaded; it is compared with applicability.json instead of the
    model file on disk, which a deployment may have replaced since (see check_same_model)."""
    pytest.importorskip("torch")
    from dti_mlp import Predictor
    loaded = Predictor(os.path.join(MODEL_DIR, "model.pt"))
    assert loaded.sha256 == applicability.model_sha256(MODEL_DIR)
    assert applicability.Domain.load(MODEL_DIR, loaded.sha256).info["model_sha256"] == loaded.sha256
    with pytest.raises(ValueError, match="another model"):
        applicability.Domain.load(MODEL_DIR, "0" * 64)
