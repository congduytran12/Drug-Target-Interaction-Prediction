"""Prediction intervals (uncertainty.py): the conformal half-widths, the lookup order and the file the app reads.

Needs numpy only (the checks of the committed file read the model files, no torch).
"""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import applicability  # noqa: E402
import uncertainty  # noqa: E402

MODEL_DIR = os.path.join(ROOT, "DTI_MLP")


def test_half_width_is_the_ceil_n_plus_1_times_coverage_th_smallest_error():
    errors = [0.9, 0.1, 0.5, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6]          # n = 9: ceil(10 * 0.8) = 8th smallest = 0.8
    assert uncertainty.half_width(errors, 0.8) == pytest.approx(0.8)
    assert uncertainty.half_width(errors, 0.5) == pytest.approx(0.5)  # ceil(10 * 0.5) = 5th smallest
    assert uncertainty.half_width(errors + [1.0], 0.8) == pytest.approx(0.9)  # n = 10: ceil(11 * 0.8) = 9th smallest


def test_too_few_pairs_for_the_coverage_give_an_infinite_half_width():
    assert uncertainty.half_width([0.1, 0.2, 0.3], 0.8) == float("inf")   # ceil(4 * 0.8) = 4 > 3
    assert uncertainty.half_width([], 0.8) == float("inf")


@pytest.mark.parametrize("group, similarity, expected", [
    ("inside", 1.0, "inside_identical"), ("inside", 0.999, "inside_similar"), ("inside", 0.7, "inside_similar"),
    ("edge", 0.6, "edge"), ("outside_drug", 0.2, "outside_drug"), ("outside_protein", 1.0, "outside_protein"),
])
def test_only_inside_is_split_by_whether_the_drug_is_a_training_drug(group, similarity, expected):
    assert uncertainty.calibration_group(group, similarity) == expected
    assert expected in uncertainty.GROUPS


def test_every_applicability_group_has_a_calibration_group():
    """The groups of applicability.py map onto the calibration groups, and the labels of a pair follow Domain.level."""
    reached = {uncertainty.calibration_group(g, s) for g in applicability.GROUPS for s in (0.3, 1.0)}
    assert reached == set(uncertainty.GROUPS)


def test_bands_split_at_the_cut():
    assert uncertainty.band(uncertainty.BAND_CUT - 0.01) == "low" and uncertainty.band(uncertainty.BAND_CUT) == "high"
    assert uncertainty.cell("inside", 7.0) == "inside|high" and uncertainty.cell("edge", 4.0) == "edge|low"


def calibration(n_per_cell=400, seed=0):
    """Pairs of two groups and two bands whose errors are uniform on [0, scale], the scale growing with the group and the band."""
    rng = np.random.default_rng(seed)
    groups, preds, errors = [], [], []
    for group, g_scale in (("inside", 1.0), ("edge", 2.0)):
        for pkd, b_scale in ((4.8, 1.0), (7.0, 3.0)):
            groups += [group] * n_per_cell
            preds += [pkd] * n_per_cell
            errors += list(rng.uniform(0, g_scale * b_scale, n_per_cell))
    return np.array(groups), np.array(preds), np.array(errors)


def test_every_group_and_cell_gets_its_own_half_width():
    groups, preds, errors = calibration()
    w = uncertainty.half_widths(groups, preds, errors, coverage=0.8)
    assert set(w) == {None, "inside", "edge", "inside|low", "inside|high", "edge|low", "edge|high"}
    # uniform errors on [0, s]: the 80% quantile is 0.8 s
    assert w["inside|low"][0] == pytest.approx(0.8 * 1.0, rel=0.08) and w["inside|high"][0] == pytest.approx(0.8 * 3.0, rel=0.08)
    assert w["edge|low"][0] == pytest.approx(0.8 * 2.0, rel=0.08) and w["edge|high"][0] == pytest.approx(0.8 * 6.0, rel=0.08)
    assert all(n == 800 for key, (_, n) in w.items() if key in ("inside", "edge")) and w[None][1] == 1600
    assert w["inside"][0] < w["edge"][0] and w["inside|low"][0] < w["inside|high"][0]


def test_without_bands_there_are_only_groups_and_the_pooled_half_width():
    groups, preds, errors = calibration()
    assert set(uncertainty.half_widths(groups, preds, errors, by_band=False)) == {None, "inside", "edge"}


def test_a_cell_or_group_with_too_few_pairs_has_no_entry_and_the_lookup_says_which_wider_set_it_took():
    groups = np.array(["inside"] * 100 + ["edge"] * 10)
    preds = np.array([7.0] * 90 + [4.8] * 10 + [7.0] * 10)
    errors = np.concatenate([np.full(90, 2.0), np.full(10, 0.2), np.full(10, 9.0)])
    w = uncertainty.half_widths(groups, preds, errors, coverage=0.8, min_group=30)
    assert set(w) == {None, "inside", "inside|high"}            # 10 low pairs and 10 edge pairs: nothing measured of their own
    assert w["inside|high"][0] == pytest.approx(2.0) and w["inside|high"][1] == 90
    # the half-width and the count that come back are those of the set they were measured on, under that set's key
    assert uncertainty.lookup(w, "inside", 4.8) == (w["inside"][0], 100, "inside")
    assert uncertainty.lookup(w, "edge", 7.0) == (w[None][0], 110, None)
    assert uncertainty.lookup(w, "edge", 4.8) == (w[None][0], 110, None)


def test_n_counts_a_pair_once_however_many_rows_it_has():
    """A pair that is a held-out pair of two kinds of split has two rows; the quantile uses both, n and min_group count the pair."""
    groups = np.array(["inside"] * 40)
    preds = np.full(40, 7.0)
    errors = np.arange(1.0, 41.0)
    pairs = np.concatenate([np.arange(20), np.arange(20)])      # 20 pairs, each twice
    w = uncertainty.half_widths(groups, preds, errors, coverage=0.8, min_group=30, pairs=pairs)
    assert set(w) == {None}                                      # 20 pairs are too few for a group of their own
    assert w[None] == (uncertainty.half_width(errors, 0.8), 20)
    w = uncertainty.half_widths(groups, preds, errors, coverage=0.8, min_group=20, pairs=pairs)
    assert w["inside"][1] == w["inside|high"][1] == 20 and w[None][1] == 20
    assert uncertainty.half_widths(groups, preds, errors, min_group=20)["inside"][1] == 40      # without ids: every row is a pair


def test_lookup_goes_from_the_cell_to_the_group_to_all_pairs():
    widths = {None: (3.0, 100), "inside": (2.0, 60), "inside|high": (1.0, 40)}
    assert uncertainty.lookup(widths, "inside", 7.0) == (1.0, 40, "inside|high")
    assert uncertainty.lookup(widths, "inside", 4.0) == (2.0, 60, "inside")       # no "inside|low" cell
    assert uncertainty.lookup(widths, "edge", 7.0) == (3.0, 100, None)            # no edge group at all
    assert uncertainty.interval(7.0, widths, "inside") == (6.0, 8.0)
    assert uncertainty.interval(7.0, widths, "inside", scale=2.0) == (5.0, 9.0)


def test_scaled_half_widths_are_measured_in_units_of_the_scale():
    groups = np.array(["inside"] * 100)
    preds = np.full(100, 7.0)
    scales = np.linspace(0.5, 1.5, 100)
    errors = 2.0 * scales                                       # the error is always twice the scale
    w = uncertainty.half_widths(groups, preds, errors, by_band=False, scales=scales)
    assert w["inside"][0] == pytest.approx(2.0)


def test_the_conformal_guarantee_holds_in_each_cell_on_new_pairs():
    groups, preds, errors = calibration(n_per_cell=3000)
    widths = uncertainty.half_widths(groups, preds, errors, coverage=0.8)
    new_groups, new_preds, new_errors = calibration(n_per_cell=20000, seed=1)
    half = np.array([uncertainty.lookup(widths, g, p)[0] for g, p in zip(new_groups, new_preds)])
    inside = new_errors <= half
    for g in ("inside", "edge"):
        for p in (4.8, 7.0):
            mask = (new_groups == g) & (new_preds == p)
            assert 0.78 < inside[mask].mean() < 0.82, (g, p, inside[mask].mean())
    # one half-width for all pairs would be far too narrow for the wide cells and too wide for the narrow ones
    pooled = uncertainty.half_width(errors, 0.8)
    wide = (new_groups == "edge") & (new_preds == 7.0)
    assert (new_errors[wide] <= pooled).mean() < 0.55


def test_widths_survive_the_json_round_trip():
    widths = {None: (1.23456, 1000), "inside": (0.9, 700), "inside|high": (1.4, 300)}
    stored = json.loads(json.dumps({"half_widths": uncertainty.widths_to_json(widths)}))
    assert set(stored["half_widths"]) == {"all", "inside", "inside|high"}
    assert uncertainty.widths_of(stored) == {None: (1.2346, 1000), "inside": (0.9, 700), "inside|high": (1.4, 300)}


USABLE = {"all": {"half_width": 1.0, "n": 100}}


def test_load_is_none_without_the_file_and_checks_the_model_with_it(tmp_path):
    assert uncertainty.load(str(tmp_path)) is None
    (tmp_path / "model.pt").write_bytes(b"weights of one model")
    info = {"coverage": 0.8, "model_sha256": applicability.model_sha256(str(tmp_path)), "half_widths": USABLE}
    (tmp_path / uncertainty.FILE).write_text(json.dumps(info))
    assert uncertainty.load(str(tmp_path))["coverage"] == 0.8
    (tmp_path / "model.pt").write_bytes(b"weights of a retrained model")
    with pytest.raises(ValueError, match="another model"):
        uncertainty.load(str(tmp_path))


def test_the_file_is_checked_against_the_weights_that_were_loaded_not_the_file_on_disk_now(tmp_path):
    """A deployment can replace model.pt and the json between the moment a server loads its weights and the moment it reads
    the json: the json has to match the weights in memory (their hash is passed in), whatever is on disk by then."""
    import hashlib
    old, new = b"weights loaded at start", b"weights of the deployment that came in between"
    (tmp_path / "model.pt").write_bytes(new)                       # on disk by now: the new model, and the json of the new model
    info = {"coverage": 0.8, "model_sha256": applicability.model_sha256(str(tmp_path)), "half_widths": USABLE}
    (tmp_path / uncertainty.FILE).write_text(json.dumps(info))
    assert uncertainty.load(str(tmp_path)) is not None             # compared with the disk alone, it passes ...
    with pytest.raises(ValueError, match="another model"):         # ... but the weights in memory are the old ones
        uncertainty.load(str(tmp_path), hashlib.sha256(old).hexdigest())
    assert uncertainty.load(str(tmp_path), hashlib.sha256(new).hexdigest()) is not None


@pytest.mark.parametrize("change, message", [
    ({"base": "ensemble"}, "serves one network"),
    ({"half_widths": {}}, "no half-width for all pairs"),
    ({"half_widths": {"all": {"half_width": float("inf"), "n": 0}}}, "not a finite positive number"),
    ({"half_widths": {"all": {"half_width": 1.0, "n": 9}, "edge": {"half_width": -0.3, "n": 40}}}, "not a finite positive number"),
])
def test_a_file_the_app_cannot_serve_is_refused_when_it_is_read(tmp_path, change, message):
    """An ensemble file would give the one network the app serves intervals it was not measured for; an infinite half-width
    (what too few calibration pairs give) would make the Kd range of the page impossible to compute."""
    (tmp_path / uncertainty.FILE).write_text(json.dumps({"coverage": 0.8, "base": "single", "half_widths": USABLE, **change}))
    with pytest.raises(ValueError, match=message):
        uncertainty.load(str(tmp_path))


def test_a_file_is_written_whole_or_not_at_all(tmp_path):
    target = tmp_path / "result.json"
    uncertainty.write_atomically(str(target), lambda f: f.write('{"v": 1}'), "w", "utf-8")
    assert target.read_text() == '{"v": 1}'

    def dies_halfway(f):
        f.write('{"v": 2, "half')
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        uncertainty.write_atomically(str(target), dies_halfway, "w", "utf-8")
    assert target.read_text() == '{"v": 1}' and [p.name for p in tmp_path.iterdir()] == ["result.json"]   # no half file, no leftover


def test_the_committed_file_describes_the_committed_model():
    info = uncertainty.load(MODEL_DIR)          # raises when the hash is not the committed model's
    assert info is not None, "DTI_MLP/uncertainty.json is missing: run python dti_uncertainty.py export"
    assert info["model_sha256"] == applicability.model_sha256(MODEL_DIR)
    assert info["coverage"] == uncertainty.COVERAGE and info["band_cut"] == uncertainty.BAND_CUT
    widths = uncertainty.widths_of(info)
    assert None in widths
    assert all(g in widths for g in uncertainty.GROUPS)
    allowed = {None, *uncertainty.GROUPS, *("%s|%s" % (g, b) for g in uncertainty.GROUPS for b in uncertainty.BANDS)}
    assert set(widths) <= allowed
    for key, (h, n) in widths.items():
        assert 0.05 < h < 5 and n >= 1, (key, h, n)


def test_the_committed_half_widths_are_narrowest_for_the_drugs_the_model_has_seen_and_for_pairs_at_the_cutoff():
    """The two orderings that the data has to show for the intervals to make sense. The groups inside_similar, edge, and the
    two outside groups are not ordered among themselves: in the cold-drug split, whose pairs make up most of
    outside_drug, 66% of the labels are the cutoff pKd 5 and easy to predict (README, Prediction intervals)."""
    widths = uncertainty.widths_of(uncertainty.load(MODEL_DIR))
    for g in uncertainty.GROUPS:
        if g != "inside_identical":
            assert widths["inside_identical"][0] < widths[g][0], g           # a drug the model has seen is the easy case
        assert widths[g + "|low"][0] < widths[g + "|high"][0], g             # pairs predicted at the assay cutoff are easy ones
    assert widths["inside_identical|low"][0] < 0.5 < widths["inside_identical|high"][0]
