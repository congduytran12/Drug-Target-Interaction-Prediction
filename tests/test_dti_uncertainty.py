"""The DTI-2 experiment (dti_uncertainty.py): its splits, the tables it reads back, the conformal recipes and the export.

Needs numpy, pandas, scikit-learn and rdkit; no torch (the training of the networks is not run here, only the code
around it). The predictions of the networks are replaced by made-up ones with a known error structure.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import applicability  # noqa: E402
import build_applicability  # noqa: E402
import dti_uncertainty as du  # noqa: E402
import uncertainty  # noqa: E402


def make_pairs(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"Drug": ["D%d" % i for i in rng.integers(0, 500, n)], "Target": ["T%d" % i for i in rng.integers(0, 60, n)],
                       "pKd": rng.uniform(4, 9, n)})
    return df.drop_duplicates(["Drug", "Target"]).reset_index(drop=True)


def test_the_random_split_is_the_split_of_train_mlp():
    df = make_pairs()
    for seed in (1, 2):
        ours = du.make_split(df, "random", seed)
        theirs = build_applicability.split_pairs(df, seed)
        for a, b in zip(ours, theirs):
            assert list(a.index) == list(b.index)


@pytest.mark.parametrize("kind, key", [("cold_drug", "Drug"), ("cold_target", "Target")])
def test_a_cold_split_keeps_every_test_drug_or_protein_out_of_training_and_validation(kind, key):
    df = make_pairs()
    train, val, test = du.make_split(df, kind, 1)
    assert not set(test[key]) & set(train[key]) and not set(test[key]) & set(val[key])
    assert not set(val[key]) & set(train[key])
    assert len(train) + len(val) + len(test) == len(df) and len(set(train.index) | set(val.index) | set(test.index)) == len(df)
    assert 0.1 < len(test) / len(df) < 0.3 and len(val) > 0
    again = du.make_split(df, kind, 1)
    assert list(again[2].index) == list(test.index)


def test_member_zero_uses_the_seed_of_train_mlp_and_the_others_their_own():
    assert du.member_seed(1, 0) == 1 and du.member_seed(2, 0) == 2
    assert len({du.member_seed(1, m) for m in range(5)}) == 5 and du.member_seed(1, 1) != du.member_seed(2, 1)


def fake_runs(tmp_path, members=5, n=2400, seed=0, setup="a" * 64, wanted=None, kinds=du.SPLITS):
    """Write preds_<kind>_1.npz for the kinds, in the format `train` writes. Errors: half the pairs are at the cutoff pKd 5 and
    predicted close to it (small error), the others get an error that grows from calibration group to group (a drug with a
    training drug's fingerprint is the easy case); the members differ by independent noise whose size is that of the pair's
    difficulty, so that their spread says something about the error. The held-out pairs of the three kinds are drawn from
    4000 pairs, so that a pair is often a held-out pair of two or three kinds, as it is in the real splits."""
    rng = np.random.default_rng(seed)
    ids = np.random.default_rng(seed + 1)
    scale = {"inside_identical": 0.3, "inside_similar": 0.7, "edge": 0.9, "outside_drug": 1.3, "outside_protein": 1.3}
    for kind in kinds:
        probs = {"random": [0.8, 0.08, 0.08, 0.04], "cold_drug": [0.3, 0.2, 0.4, 0.1], "cold_target": [0.1, 0.1, 0.1, 0.7]}[kind]
        group = rng.choice(du.GROUPS, n, p=probs)
        sim = np.where(group == "inside", np.where(rng.random(n) < 0.5, 1.0, rng.uniform(0.7, 0.999, n)),
                       np.where(group == "edge", rng.uniform(0.5, 0.7, n), rng.uniform(0.0, 0.5, n)))
        cal = [uncertainty.calibration_group(g, x) for g, x in zip(group, sim)]
        cens = rng.random(n) < 0.47
        y = np.where(cens, 5.0, rng.uniform(5.2, 9.0, n))
        hard = np.array([scale[c] for c in cal]) * np.where(cens, 0.3, 1.0)
        pred = y + rng.normal(0, 1, (members, n)) * hard + rng.normal(0, 0.15, n)
        np.savez_compressed(os.path.join(tmp_path, "preds_%s_1.npz" % kind), te_y=y, te_cens=cens, te_group=group,
                            te_sim=sim, te_known=group != "outside_protein", te_pred=pred,
                            val_rmse=np.full(members, 0.7), epochs=np.full(members, 30), seconds=np.full(members, 1.0),
                            te_row=ids.choice(4000, n, replace=False), setup=np.array(setup), split=np.array("split of " + kind),
                            members_wanted=np.array(members if wanted is None else wanted))
    return str(tmp_path)


def test_tables_are_read_back_with_the_member_spread(tmp_path):
    T, setup = du.load_tables(fake_runs(tmp_path))
    assert setup == "a" * 64
    assert set(T.kind) == set(du.SPLITS) and len(T) == 3 * 2400
    assert T.pair.nunique() < len(T) and T.pair.between(0, 3999).all()          # pairs that are held out in two kinds of split
    assert set(T.group) <= set(du.GROUPS) and T.cens.dtype == bool
    assert set(T.cal) <= set(uncertainty.GROUPS) and (T[T.cal == "inside_identical"].sim == 1.0).all()
    assert set(T[T.group == "inside"].cal) == {"inside_identical", "inside_similar"}
    assert (T[T.group != "inside"].cal == T[T.group != "inside"].group).all()
    assert (T.members == 5).all() and T.sigma.notna().all() and (T.sigma > 0).all()
    saved = np.load(os.path.join(tmp_path, "preds_random_1.npz"))["te_pred"]
    random = T[T.kind == "random"]
    assert np.allclose(random.single, saved[0]) and np.allclose(random.ensemble, saved.mean(0))
    assert np.allclose(random.sigma, saved.std(0, ddof=1))


def test_a_run_with_one_member_has_no_spread(tmp_path):
    T, _ = du.load_tables(fake_runs(tmp_path, members=1))
    assert T.sigma.isna().all() and (T.members == 1).all()
    assert du.sigma_table(T).empty and du.ensemble_table(str(tmp_path)).empty


def test_an_empty_folder_says_what_to_run(tmp_path):
    with pytest.raises(SystemExit, match="train"):
        du.load_tables(str(tmp_path))


def test_the_ensemble_beats_one_network_and_its_spread_follows_the_error(tmp_path):
    folder = fake_runs(tmp_path)
    e = du.ensemble_table(folder)
    assert set(e.kind) == set(du.SPLITS) and (e.members == 5).all()
    assert (e.ensemble < e.single_mean).all() and (e.single_sd > 0).all()
    T, _ = du.load_tables(folder)
    s = du.sigma_table(T)
    assert set(s.kind) == set(du.SPLITS)
    assert (s.loc[s.group == "all", "spearman(sigma, |error|)"] > 0.2).all()


def halves(T, seed=0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(T))
    return T.iloc[perm[: len(T) // 2]], T.iloc[perm[len(T) // 2:]]


def test_each_recipe_holds_on_the_other_half_where_it_is_meant_to(tmp_path):
    T, _ = du.load_tables(fake_runs(tmp_path))
    cal, test = halves(T)
    for method in ("global", "group", "cell", "scaled"):
        got = du.measure(test, du.half_of_rows(cal, test, method, "ensemble"), "ensemble")
        assert 0.77 < got["all"]["coverage"] < 0.83, method
        if method != "global":
            for g in (*du.GROUPS, "inside identical", "inside similar", *du.KIND_SLICES.values()):
                assert 0.72 < got[g]["coverage"] < 0.88, (method, g)
    # one half-width for every pair leaves the easy groups over-covered and the hard ones under-covered
    glob = du.measure(test, du.half_of_rows(cal, test, "global", "single"), "single")
    assert glob["inside identical"]["coverage"] > 0.88 and glob["outside_drug"]["coverage"] < 0.74
    # the prediction band matters only for the recipe that has it: pairs at the assay cutoff are easy, the others are not
    by_group = du.measure(test, du.half_of_rows(cal, test, "group", "single"), "single")
    by_cell = du.measure(test, du.half_of_rows(cal, test, "cell", "single"), "single")
    assert by_group["band high"]["coverage"] < 0.77 and by_group["band low"]["coverage"] > 0.83
    assert abs(by_cell["band high"]["coverage"] - 0.8) < 0.04 and abs(by_cell["band low"]["coverage"] - 0.8) < 0.04
    # the labels at the cutoff are not known at prediction time, so pairs with a measured value stay a little under-covered:
    # that is what the recorded labels, half of them censored, do to every recipe; the cells reduce it
    assert by_group["uncensored"]["coverage"] < by_cell["uncensored"]["coverage"] < 0.82


def test_the_single_network_has_no_scaled_recipe():
    assert "scaled" not in du.recipes("single") and "scaled" in du.recipes("ensemble")


def test_every_slice_is_measured_and_the_kinds_split_the_pairs(tmp_path):
    T, _ = du.load_tables(fake_runs(tmp_path))
    got = du.measure(T, np.full(len(T), 1.0), "single")
    assert set(got) == set(du.SLICES)
    assert sum(got[name]["n"] for name in du.KIND_SLICES.values()) == got["all"]["n"] == len(T)
    assert got["inside identical"]["n"] + got["inside similar"]["n"] == got["inside"]["n"]
    assert got["band low"]["n"] + got["band high"]["n"] == got["censored"]["n"] + got["uncensored"]["n"] == len(T)


def test_slices_of_a_small_set_are_left_out(tmp_path):
    T, _ = du.load_tables(fake_runs(tmp_path, n=60))
    got = du.measure(T, np.full(len(T), 1.0), "single", min_rows=100)   # 180 pairs in all: no group has 100
    assert list(got) == ["all"] or ("all" in got and all(v["n"] >= 100 for v in got.values()) and len(got) < len(du.SLICES))
    assert got["all"]["n"] == 180 and got["all"]["width"] == 2.0


def test_the_reports_have_one_row_per_recipe_and_slice(tmp_path):
    T, _ = du.load_tables(fake_runs(tmp_path))
    c = du.coverage_report(T, repeats=2)
    assert set(c.columns) == {"seed", "rep", "base", "method", "slice", "coverage", "width", "n"}
    assert set(c.method) == {"global", "group", "cell", "scaled"} and set(c.base) == {"single", "ensemble"}
    assert set(c[c.base == "single"].method) == {"global", "group", "cell"}
    k = du.transfer_report(T)
    assert set(k.kind) == set(du.SPLITS) and set(k.slice) <= set(du.SLICES)
    # calibrating on the other kinds of split and measuring on the random one: the fake groups differ in mix, not in error
    row = k[(k.kind == "random") & (k.base == "single") & (k.method == "cell") & (k.slice == "all")]
    assert len(row) == 1 and 0.7 < float(row.coverage.iloc[0]) < 0.9
    only_random = du.transfer_report(T, cal_kinds=("random",))
    assert set(only_random.kind) == {"cold_drug", "cold_target"}


def export_args(out, model, **kw):
    return argparse.Namespace(out=out, model=str(model), check_deployed=False, data=None, **kw)


def make_model(tmp_path, weights=b"the deployed weights"):
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.pt").write_bytes(weights)
    return model


def test_export_writes_the_half_widths_for_the_model_in_the_folder(tmp_path):
    (tmp_path / "runs").mkdir()
    out = fake_runs(tmp_path / "runs")
    model = make_model(tmp_path)
    du.export_command(export_args(out, model))
    info = json.loads((model / uncertainty.FILE).read_text())
    assert info["model_sha256"] == applicability.model_sha256(str(model))
    assert info["coverage"] == 0.8 and info["base"] == "single" and info["band_cut"] == uncertainty.BAND_CUT
    widths = uncertainty.widths_of(info)
    assert None in widths and all(g in widths for g in uncertainty.GROUPS)
    assert widths["inside_identical|low"][0] < widths["inside_identical|high"][0]
    assert widths["inside_identical"][0] < widths["inside_similar"][0] < widths["outside_drug"][0]
    # 7200 rows, but the pairs that are held-out pairs of two or three kinds of split are counted once
    calibration = info["calibration"]
    assert sum(calibration["runs"].values()) == calibration["predictions"] == 3 * 2400
    assert calibration["pairs"] < calibration["predictions"] and calibration["setup_sha256"] == "a" * 64
    assert widths[None][1] == calibration["pairs"] < 3 * 2400
    assert sum(widths[g][1] for g in uncertainty.GROUPS) > calibration["pairs"]       # a pair can fall in two groups
    assert set(info["coverage_measured_on_other_kinds"]) == set(du.SPLITS)
    assert 0.7 < info["coverage_measured_on_other_half"]["all"]["coverage"] < 0.9
    assert uncertainty.load(str(model))["half_widths"] == info["half_widths"]      # the same model: accepted
    assert [p for p in os.listdir(model) if p.endswith(".tmp")] == []
    (model / "model.pt").write_bytes(b"retrained weights")
    with pytest.raises(ValueError, match="another model"):
        uncertainty.load(str(model))


def test_the_half_widths_are_the_same_whether_or_not_the_pairs_are_counted_once(tmp_path):
    """Counting a pair once changes n, not the quantile: the half-width is measured on all rows."""
    T, _ = du.load_tables(fake_runs(tmp_path))
    with_ids = du.final_half_widths(T, "single")
    without = uncertainty.half_widths(T.cal.to_numpy(), T.single.to_numpy(), (T.single - T.y).abs().to_numpy())
    assert {k: v[0] for k, v in with_ids.items()} == {k: v[0] for k, v in without.items()}
    assert all(with_ids[k][1] < without[k][1] for k in with_ids)


def test_a_run_is_exported_only_when_it_is_complete_and_all_runs_were_made_the_same_way(tmp_path):
    model = make_model(tmp_path)

    def attempt(folder, match):
        with pytest.raises(SystemExit, match=match):
            du.export_command(export_args(str(folder), model))
        assert not (model / uncertainty.FILE).exists()

    (tmp_path / "unfinished").mkdir()
    attempt(fake_runs(tmp_path / "unfinished", members=3, wanted=5), "3 of the 5 networks")
    (tmp_path / "missing_kind").mkdir()
    attempt(fake_runs(tmp_path / "missing_kind", kinds=("random", "cold_drug")), "no predictions for cold_target")
    (tmp_path / "mixed").mkdir()
    fake_runs(tmp_path / "mixed")
    other = np.load(tmp_path / "mixed" / "preds_cold_drug_1.npz")
    np.savez_compressed(tmp_path / "mixed" / "preds_cold_drug_1.npz", **{**dict(other), "setup": np.array("b" * 64)})
    attempt(tmp_path / "mixed", "not made with the same data and recipe")


def test_a_calibration_set_too_small_for_the_coverage_is_not_exported(tmp_path):
    """Three pairs cannot give an 80% quantile: the half-width would be infinite, which the app cannot turn into a Kd range."""
    (tmp_path / "runs").mkdir()
    out = fake_runs(tmp_path / "runs", n=1)
    model = make_model(tmp_path)
    with pytest.raises(SystemExit, match="finite positive"):
        du.export_command(export_args(out, model))
    assert not (model / uncertainty.FILE).exists()


def tiny_data(tmp_path, drugs=40, proteins=12):
    """A table in the format of BindingDB.csv with every drug paired with every protein."""
    rng = np.random.default_rng(3)
    smiles = ["C" * (i % 7 + 1) + "O" * (i // 7 + 1) for i in range(drugs)]         # C, CC, ..., with one or more O: valid SMILES
    sequences = ["".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), 60)) for _ in range(proteins)]
    rows = [(d, t, 10 ** rng.uniform(0, 5)) for d in smiles for t in sequences]
    pd.DataFrame(rows, columns=["Drug", "Target", "Y"]).assign(Drug_ID=1, Target_ID=1).to_csv(tmp_path / "pairs.csv")
    return str(tmp_path / "pairs.csv")


def old_run(folder, df, kind, members=2):
    """A file as an earlier version of `train` wrote it: predictions and labels, no pair ids and no record of the setup."""
    rng = np.random.default_rng(5)
    test = du.make_split(df, kind, 1)[2]
    n = len(test)
    np.savez_compressed(os.path.join(folder, "preds_%s_1.npz" % kind), te_y=test.pKd.to_numpy(float), te_cens=test.cens.to_numpy(),
                        te_group=rng.choice(du.GROUPS, n), te_sim=rng.random(n), te_known=np.ones(n, bool),
                        te_pred=test.pKd.to_numpy(float) + rng.normal(0, 1, (members, n)), val_rmse=np.zeros(members),
                        epochs=np.zeros(members, int), seconds=np.zeros(members))
    return test.index.to_numpy()


def test_predictions_of_an_older_version_get_their_pair_ids_from_the_data_that_is_checked_against_their_labels(tmp_path, capsys):
    data = tiny_data(tmp_path)
    df = du.get_pairs(data)
    (tmp_path / "runs").mkdir()
    rows = {kind: old_run(tmp_path / "runs", df, kind) for kind in du.SPLITS}
    with pytest.raises(SystemExit, match="give --data"):
        du.load_tables(str(tmp_path / "runs"))
    T, setup = du.load_tables(str(tmp_path / "runs"), data)
    assert setup is None and "before the runs recorded" in capsys.readouterr().err
    for kind in du.SPLITS:
        assert list(T[T.kind == kind].pair) == list(rows[kind])
    assert T.pair.nunique() < len(T)                           # the cold and the random split share pairs here as well
    # other labels than those of the held-out pairs of this split: another data set, or another split
    changed = pd.read_csv(data, index_col=0)
    changed["Y"] = changed.Y * 1.5
    changed.to_csv(tmp_path / "other.csv")
    with pytest.raises(SystemExit, match="does not hold the held-out pairs"):
        du.load_tables(str(tmp_path / "runs"), str(tmp_path / "other.csv"))
    # files of an older version and of this one are not mixed
    (tmp_path / "mixed").mkdir()
    fake_runs(tmp_path / "mixed", kinds=("cold_drug", "cold_target"))
    old_run(tmp_path / "mixed", df, "random")
    with pytest.raises(SystemExit, match="not made with the same data and recipe"):
        du.load_tables(str(tmp_path / "mixed"), data)


def test_the_halves_keep_every_pair_on_one_side(tmp_path):
    T, _ = du.load_tables(fake_runs(tmp_path))
    pool = T.dropna(subset=["sigma"]).reset_index(drop=True)
    rng = np.random.default_rng(1)
    for _ in range(5):
        cal, test = du.halves(pool, rng)
        assert not set(cal.pair) & set(test.pair)
        assert len(cal) + len(test) == len(pool) and cal.pair.nunique() in (pool.pair.nunique() // 2, pool.pair.nunique() // 2 + 1)
    # a pair held out in all three kinds of split is three rows on one side
    triple = pool.pair.value_counts()
    assert triple.max() >= 2 and all(cal.pair.value_counts()[x] == triple[x] for x in cal.pair.unique()[:50])


def test_a_calibration_for_one_kind_leaves_out_the_pairs_of_the_kind_it_is_measured_on(tmp_path):
    T, _ = du.load_tables(fake_runs(tmp_path))
    both = du.transfer_report(T, cal_kinds=("random",))
    assert set(both.kind) == {"cold_drug", "cold_target"}
    # every pair of the cold-target split is also a random-split pair: nothing is left to calibrate it with
    shared = T.copy()
    shared.loc[shared.kind == "cold_target", "pair"] = shared.loc[shared.kind == "random", "pair"].to_numpy()
    report = du.transfer_report(shared, cal_kinds=("random",))
    assert set(report.kind) == {"cold_drug"}


def test_the_report_is_reproducible(tmp_path):
    """The halves come from a fixed seed: the same rows give the same report."""
    T, _ = du.load_tables(fake_runs(tmp_path))
    one = du.coverage_report(T, repeats=2)
    again = du.coverage_report(T, repeats=2)
    assert one.equals(again) and 0.7 < one[(one.base == "single") & (one.method == "cell") & (one.slice == "all")].coverage.mean() < 0.9


def train_args(data, out, **kw):
    return argparse.Namespace(**{**dict(seeds="1", splits="random,cold_drug", members=2, epochs=2, data=data, out=out, smoke=False), **kw})


def test_train_adds_networks_only_to_runs_made_the_same_way(tmp_path, monkeypatch):
    """Runs the real training loop on a table of 480 pairs (a few seconds; needs torch)."""
    pytest.importorskip("torch")
    data, out = tiny_data(tmp_path), str(tmp_path / "runs")
    du.train_command(train_args(data, out))
    path = os.path.join(out, "preds_random_1.npz")
    z = np.load(path)
    assert len(z["te_pred"]) == 2 and int(z["members_wanted"]) == 2 and len(z["te_row"]) == len(z["te_y"]) == z["te_pred"].shape[1]
    df = du.get_pairs(data)
    assert list(z["te_row"]) == list(du.make_split(df, "random", 1)[2].index)
    assert glob.glob(os.path.join(out, "*.tmp")) == [] and glob.glob(os.path.join(out, "models", "*.tmp")) == []
    assert len(glob.glob(os.path.join(out, "models", "*.pt"))) == 4                         # 2 splits x 2 networks
    T, setup = du.load_tables(out)
    assert len(T) == len(z["te_y"]) + len(np.load(os.path.join(out, "preds_cold_drug_1.npz"))["te_y"]) and setup == str(z["setup"])
    with pytest.raises(SystemExit, match="no predictions for cold_target"):                 # export wants all three kinds
        du.load_tables(out, strict=True)
    before = open(path, "rb").read()
    du.train_command(train_args(data, out))                                                  # nothing to do
    assert open(path, "rb").read() == before
    du.train_command(train_args(data, out, members=3))                                       # one network more
    assert len(np.load(path)["te_pred"]) == 3 and int(np.load(path)["members_wanted"]) == 3

    def refused(**kw):
        with pytest.raises(SystemExit, match="Nothing was changed"):
            du.train_command(train_args(kw.pop("data", data), out, members=4, **kw))
        assert len(np.load(path)["te_pred"]) == 3                                            # no network was added or skipped
    refused(epochs=3)                                                                       # another number of epochs
    monkeypatch.setitem(du.RECIPE, "lr", 1e-3)
    refused()                                                                               # another recipe
    monkeypatch.setitem(du.RECIPE, "lr", 5e-4)
    changed = pd.read_csv(data, index_col=0)
    changed["Y"] = changed.Y * 2
    changed.to_csv(tmp_path / "changed.csv")
    refused(data=str(tmp_path / "changed.csv"))                                             # other labels
    np.savez_compressed(path, **{k: v for k, v in np.load(path).items() if k not in ("setup", "split", "te_row")})
    refused()                                                                               # a file of an older version


def test_the_committed_file_records_what_was_measured_on_the_deployed_network_and_it_can_be_reproduced():
    """The file says how often its half-widths held on the test pairs of the served network itself; this runs that check
    again (needs torch and BindingDB.csv, about 20 s)."""
    pytest.importorskip("torch")
    model_dir, data = os.path.join(ROOT, "DTI_MLP"), os.path.join(ROOT, "BindingDB.csv")
    if not os.path.exists(data):
        pytest.skip("BindingDB.csv is not here")
    info = uncertainty.load(model_dir)
    stored = info["coverage_measured_on_deployed_model"]
    assert stored["pairs"] == 8375 and abs(stored["rmse"] - 0.6519) < 1e-3
    assert du.deployed_check(model_dir, data, uncertainty.widths_of(info)) == stored
