"""The helpers of build_applicability.py on small made-up data (no model, no BindingDB.csv)."""
import os
import sys

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")
from rdkit import Chem  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import applicability  # noqa: E402
import build_applicability as build  # noqa: E402

DRUGS = ["CC(=O)Oc1ccccc1C(=O)O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "NS(=O)(=O)c1ccccc1", "NS(=O)(=O)c1ccc(C)cc1"]


def test_load_pairs_filters_converts_and_averages(tmp_path):
    path = tmp_path / "pairs.csv"
    rows = [("a", "CCO", "MKT", 1000.0),      # pKd 6
            ("b", "CCO", "MKT", 100.0),       # same pair, pKd 7: averaged to 6.5
            ("c", "CCN", "MKT", 0.0001),      # below the 0.001 nM limit: dropped
            ("d", "CCN", "MKT", 2_000_000.0),  # above the 1e6 nM limit: dropped
            ("e", "CCC", "MKT", 10.0),        # pKd 8
            ("f", "CCC", "AAA", None)]        # no label: dropped
    pd.DataFrame(rows, columns=["id", "Drug", "Target", "Y"]).to_csv(path)
    df = build.load_pairs(str(path))
    assert df.to_dict("records") == [{"Drug": "CCC", "Target": "MKT", "pKd": pytest.approx(8.0)},
                                     {"Drug": "CCO", "Target": "MKT", "pKd": pytest.approx(6.5)}]


def test_split_is_70_10_20_disjoint_and_repeatable():
    df = pd.DataFrame({"Drug": ["d%d" % i for i in range(1000)], "Target": "t", "pKd": 6.0})
    train, val, test = build.split_pairs(df, seed=1)
    assert (len(train), len(val), len(test)) == (700, 100, 200)
    assert not (set(train.index) & set(val.index)) and not (set(train.index) & set(test.index)) and not (set(val.index) & set(test.index))
    again = build.split_pairs(df, seed=1)
    assert list(again[2].index) == list(test.index)
    assert list(build.split_pairs(df, seed=2)[2].index) != list(test.index)


def test_training_arrays_are_sorted_and_match_the_fingerprints():
    train = pd.DataFrame({"Drug": [DRUGS[2], DRUGS[0], DRUGS[2]], "Target": ["MKT", "MKT", "AAA"], "pKd": 6.0})
    smiles, indptr, indices, keys, empty = build.training_arrays(train)
    assert smiles == sorted({DRUGS[0], DRUGS[2]}) and empty == 0
    assert keys.shape == (2, 20) and keys.dtype == np.uint8
    assert {bytes(k) for k in keys} == {applicability.protein_key("MKT"), applicability.protein_key("AAA")}
    for i, s in enumerate(smiles):
        assert np.array_equal(indices[indptr[i]:indptr[i + 1]], applicability.morgan_bits(Chem.MolFromSmiles(s)))


def small_domain():
    smiles, indptr, indices, keys, _ = build.training_arrays(pd.DataFrame({"Drug": DRUGS[:3], "Target": ["MKT"] * 3, "pKd": 6.0}))
    info = {"thresholds": {"far": 0.5, "close": 0.7}}
    return applicability.Domain(indptr, indices, smiles, keys, info)


def test_annotate_groups_pairs_and_flags_censored_labels():
    domain = small_domain()
    sub = pd.DataFrame({"Drug": [DRUGS[0], DRUGS[3], DRUGS[0]], "Target": ["MKT", "MKT", "AAA"], "pKd": [6.0, 5.0, 7.0]})
    table = build.annotate(domain, sub, np.array([6.5, 5.25, 7.0]))
    assert table.group.tolist() == ["inside", "edge", "outside_protein"]
    assert table.cens.tolist() == [False, True, False]
    assert table.err.tolist() == [0.5, 0.25, 0.0] and table.known.tolist() == [True, True, False]
    assert table.sim.iloc[0] == 1.0 and 0.5 <= table.sim.iloc[1] < 0.7


def test_summarize_separates_all_labels_from_measured_labels():
    table = pd.DataFrame({"err": [1.0, -1.0, 0.0, 0.0], "cens": [False, False, True, True]})
    s = build.summarize(table, np.random.default_rng(0))
    assert s["n"] == 4 and s["n_uncensored"] == 2 and s["censored_share"] == 0.5
    assert s["rmse"] == pytest.approx(np.sqrt(0.5), abs=1e-4) and s["rmse_uncensored"] == 1.0
    assert s["rmse_uncensored_ci95"] == [1.0, 1.0]


def test_bootstrap_interval_contains_the_estimate_and_handles_tiny_groups():
    errors = np.random.default_rng(1).normal(0, 1, 400)
    low, high = build.bootstrap_ci(errors, np.random.default_rng(0))
    assert low < build.rmse(errors) < high and high - low < 0.3
    assert all(np.isnan(build.bootstrap_ci(np.array([1.0]), np.random.default_rng(0))))
    assert np.isnan(build.rmse([]))


def test_bins_use_only_trained_proteins_and_put_the_edges_on_the_right_side():
    sims = [0.25, 0.3, 0.499, 0.5, 0.699, 0.7, 0.999, 1.0, 0.8]
    table = pd.DataFrame({"sim": sims + [0.8], "known": [True] * len(sims) + [False],
                          "err": [1.0] * (len(sims) + 1), "cens": [False] * (len(sims) + 1)})
    rows = build.bin_table(table, np.random.default_rng(0))
    counts = {(r["lo"], r["hi"]): r["n"] for r in rows}
    assert counts == {(0.0, 0.3): 1, (0.3, 0.4): 1, (0.4, 0.5): 1, (0.5, 0.6): 1, (0.6, 0.7): 1,
                      (0.7, 0.8): 1, (0.8, 0.9): 1, (0.9, 1.0): 1, (1.0, 1.0): 1}
    assert [build.bin_name(r) for r in rows[:2] + rows[-1:]] == ["< 0.3", "0.3-0.4", "= 1.0"]


def levels(inside, edge, outside_drug, outside_protein):
    return {g: {"rmse_uncensored": e} for g, e in zip(applicability.GROUPS, (inside, edge, outside_drug, outside_protein))}


def test_ordering_check_passes_when_every_level_is_clearly_worse():
    assert build.ordering_problems(levels(0.8, 1.0, 1.4, 1.4), "test") == []


@pytest.mark.parametrize("values, fragment", [
    ((0.8, 0.85, 1.4, 1.4), "edge"),             # edge not clearly worse than inside
    ((0.8, 1.0, 1.05, 1.4), "outside_drug"),     # far drugs not clearly worse than the edge
    ((0.8, 1.0, 1.4, 0.8), "outside_protein"),   # new proteins not worse than inside
    ((1.0, 0.9, 1.4, 1.4), "edge"),              # order reversed
])
def test_ordering_check_names_the_level_that_breaks_it(values, fragment):
    problems = build.ordering_problems(levels(*values), "validation")
    assert problems and all(p.startswith("validation: ") for p in problems) and any(fragment in p for p in problems)


def test_the_build_stops_when_the_model_is_replaced_while_it_runs(tmp_path):
    model = tmp_path / "model.pt"
    model.write_bytes(b"model the build started with")
    started_with = applicability.model_sha256(str(tmp_path))
    build.stop_if_model_changed(str(tmp_path), started_with)  # unchanged: carries on
    model.write_bytes(b"model that a retraining wrote meanwhile")
    with pytest.raises(SystemExit, match="changed while.*nothing was written"):
        build.stop_if_model_changed(str(tmp_path), started_with)
