"""Web page and API tests. The trained model is replaced by a stand-in, so only flask and rdkit are needed.

The applicability-domain files and the measured half-widths of the interval are the real ones in DTI_MLP/, so the labels
in these tests are the labels users get; the tests of the numbers of the interval use made-up half-widths.
"""
import csv
import importlib
import io
import os
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRUG = "CC(=O)Oc1ccccc1C(=O)O"
PROTEIN = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVV"


def fake_predictor_module(sha256=None):
    """dti_mlp with a stand-in for the trained network. Like the real Predictor it knows the hash of the weights it loaded;
    the stand-in reports the hash of the committed model unless told otherwise."""
    import applicability
    fake = types.ModuleType("dti_mlp")

    class Predictor:
        def __init__(self, path):
            self.sha256 = sha256 or applicability.model_sha256(os.path.dirname(path))

        def predict(self, mol, sequence):
            return 6.0

    fake.Predictor = Predictor
    return fake


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setitem(sys.modules, "dti_mlp", fake_predictor_module())
    monkeypatch.syspath_prepend(ROOT)
    sys.modules.pop("app", None)
    app = importlib.import_module("app")
    yield app.app.test_client()
    sys.modules.pop("app", None)


@pytest.fixture()
def module(client):
    return sys.modules["app"]


def test_single_prediction_still_works(client):
    reply = client.post("/predict_api", json={"drug": DRUG, "target": PROTEIN})
    assert reply.status_code == 200 and reply.get_json()["binding_affinity"] == 6.0
    assert reply.get_json()["kd_nM"] == pytest.approx(1000.0)


def test_single_prediction_carries_the_applicability_label(client):
    """The short example protein is not a training protein, so even aspirin is labelled outside, because of the protein."""
    found = client.post("/predict_api", json={"drug": DRUG, "target": PROTEIN}).get_json()["applicability"]
    assert found["domain"] == "outside" and found["protein_in_training"] is False
    assert set(found) == {"domain", "drug_similarity", "nearest_training_drug", "protein_in_training",
                          "typical_error_pKd", "message"}
    assert 0 <= found["drug_similarity"] <= 1 and found["typical_error_pKd"] > 0


def test_the_three_page_examples_get_their_three_labels(client, module):
    levels = []
    for example in module.EXAMPLES:
        reply = client.post("/predict_api", json={"drug": example["drug"], "target": module.EXAMPLE_PROTEIN})
        found = reply.get_json()["applicability"]
        assert found["protein_in_training"] is True
        levels.append(found["domain"])
        assert example["label"].lower().startswith(found["domain"]) or found["domain"] in example["label"].lower()
    assert levels == ["inside", "edge", "outside"]


def test_a_drug_that_is_in_the_training_data_is_inside(client, module):
    first = module.domain.smiles[0]
    found = client.post("/predict_api", json={"drug": first, "target": module.EXAMPLE_PROTEIN}).get_json()["applicability"]
    assert found["drug_similarity"] == 1.0 and found["domain"] == "inside" and found["nearest_training_drug"] == first


def test_batch_json_predicts_every_pair_and_marks_the_bad_one(client):
    pairs = [{"drug": DRUG, "target": PROTEIN}, {"drug": "not smiles", "target": PROTEIN},
             {"drug": DRUG, "target": "MK1"}]
    reply = client.post("/predict_batch", json={"pairs": pairs})
    assert reply.status_code == 200
    results = reply.get_json()["results"]
    assert results[0]["pKd"] == 6.0 and results[0]["Kd_nM"] == 1000.0 and results[0]["error"] is None
    assert results[0]["domain"] == "outside" and results[0]["protein_in_training"] is False
    single = client.post("/predict_api", json={"drug": DRUG, "target": PROTEIN}).get_json()["applicability"]
    assert results[0]["typical_error_pKd"] == single["typical_error_pKd"] > 0  # the same number the single call gives
    assert results[1]["typical_error_pKd"] is None
    assert "Invalid drug" in results[1]["error"] and results[1]["pKd"] is None and results[1]["domain"] is None
    assert "Invalid protein" in results[2]["error"] and results[2]["drug_similarity"] is None


def test_batch_csv_in_csv_out(client):
    body = "drug,target\n%s,%s\n" % (DRUG, PROTEIN)
    reply = client.post("/predict_batch", data=body, content_type="text/csv")
    assert reply.status_code == 200 and reply.mimetype == "text/csv"
    rows = list(csv.DictReader(io.StringIO(reply.get_data(as_text=True))))
    assert list(rows[0])[:9] == ["drug", "target", "pKd", "Kd_nM", "error", "domain", "drug_similarity", "protein_in_training",
                                 "typical_error_pKd"]
    single = client.post("/predict_api", json={"drug": DRUG, "target": PROTEIN}).get_json()["applicability"]
    assert (rows[0]["pKd"], rows[0]["Kd_nM"], rows[0]["error"], rows[0]["domain"]) == ("6.0", "1000.0", "", "outside")
    assert rows[0]["protein_in_training"] == "False" and rows[0]["typical_error_pKd"] == str(single["typical_error_pKd"])


@pytest.mark.parametrize("kwargs", [
    {"json": {"pairs": []}},
    {"json": {"pairs": "x"}},
    {"json": [1, 2]},
    {"data": "not json", "content_type": "application/json"},
    {"data": "a,b\n1,2\n", "content_type": "text/csv"},
    {"json": {"pairs": [{"drug": DRUG, "target": PROTEIN}] * 201}},
])
def test_batch_rejects_bad_requests(client, kwargs):
    reply = client.post("/predict_batch", **kwargs)
    assert reply.status_code == 400 and reply.get_json()["error"]


# ---- the web page -------------------------------------------------------------------------------------------

def test_home_page_has_the_form_the_examples_and_no_external_requests(client, module):
    page = client.get("/").get_data(as_text=True)
    assert 'name="drug"' in page and 'name="target"' in page and 'action="/predict#result"' in page
    for example in module.EXAMPLES:
        assert 'data-drug="%s"' % example["drug"] in page and example["label"] in page
    assert module.EXAMPLE_PROTEIN in page
    for stale in ("codepen", "googleapis", "fonts.g"):
        assert stale not in page.lower()
    assert "http://" not in page and "https://" not in page
    assert 'id="result"' not in page and 'role="alert"' not in page


def test_prediction_page_shows_pkd_kd_and_the_label(client, module):
    reply = client.post("/predict", data={"drug": module.EXAMPLES[0]["drug"], "target": module.EXAMPLE_PROTEIN})
    page = reply.get_data(as_text=True)
    assert reply.status_code == 200 and 'id="result"' in page
    assert "pKd 6.00" in page and "1 \u00b5M" in page
    assert "domain-inside" in page and "Inside the model" in page
    assert "Closest training drug" in page and "Tanimoto similarity 1.000" in page
    assert 'value="%s"' % module.EXAMPLES[0]["drug"] in page            # the form keeps what was typed
    assert "does not mean the drug binds" in page


@pytest.mark.parametrize("index, css, text", [(1, "domain-edge", "At the edge"), (2, "domain-outside", "Outside the model")])
def test_prediction_page_shows_each_label(client, module, index, css, text):
    page = client.post("/predict", data={"drug": module.EXAMPLES[index]["drug"], "target": module.EXAMPLE_PROTEIN}).get_data(as_text=True)
    assert css in page and text in page


def test_unknown_protein_is_explained_on_the_page(client):
    page = client.post("/predict", data={"drug": DRUG, "target": PROTEIN}).get_data(as_text=True)
    assert "domain-outside" in page and "not in the training data" in page and "Protein in the training data" in page


def test_invalid_input_gives_400_an_alert_and_keeps_the_input(client):
    reply = client.post("/predict", data={"drug": "not smiles", "target": PROTEIN})
    page = reply.get_data(as_text=True)
    assert reply.status_code == 400 and 'role="alert"' in page and "Invalid drug" in page
    assert 'value="not smiles"' in page and PROTEIN in page and 'id="result"' not in page
    assert page.count('aria-invalid="true"') == 1 and page.index('aria-invalid') < page.index('name="target"')
    reply = client.post("/predict", data={"drug": DRUG, "target": "MK1"})
    page = reply.get_data(as_text=True)
    assert reply.status_code == 400 and "Invalid protein" in page and page.count('aria-invalid="true"') == 1
    assert page.index('aria-invalid') > page.index('name="target"')


def test_missing_form_fields_are_an_error_not_a_crash(client):
    assert client.post("/predict", data={}).status_code == 400


def test_what_the_user_typed_is_escaped(client):
    attack = '<script>alert(1)</script>"><img src=x onerror=alert(1)>'
    page = client.post("/predict", data={"drug": attack, "target": attack}).get_data(as_text=True)
    assert attack not in page and "&lt;script&gt;alert(1)&lt;/script&gt;" in page


def test_a_protein_pasted_over_several_lines_is_accepted(client):
    pasted = "\n".join(PROTEIN[i:i + 20] for i in range(0, len(PROTEIN), 20))
    assert client.post("/predict", data={"drug": DRUG, "target": pasted}).status_code == 200


@pytest.mark.parametrize("nm, text", [
    (537.2, "537 nM"), (1000, "1 \u00b5M"), (999.6, "1 \u00b5M"), (1234, "1.23 \u00b5M"), (0.5, "500 pM"),
    (2.5e6, "2.5 mM"), (1.0, "1 nM"), (31.6, "31.6 nM"),
])
def test_kd_is_shown_with_a_readable_unit(module, nm, text):
    assert module.format_kd(nm) == text


# ---- the 80% interval ---------------------------------------------------------------------------------------

HALF_WIDTHS = {"all": {"half_width": 1.0, "n": 1000},
               "inside_identical": {"half_width": 0.6, "n": 700}, "inside_identical|low": {"half_width": 0.2, "n": 300},
               "inside_identical|high": {"half_width": 0.9, "n": 400},
               "inside_similar": {"half_width": 1.1, "n": 200},
               "edge": {"half_width": 1.0, "n": 150}, "outside_drug": {"half_width": 1.3, "n": 80},
               "outside_protein": {"half_width": 1.5, "n": 50}}


def use_widths(module, monkeypatch, info):
    monkeypatch.setattr(module, "spread", info)
    monkeypatch.setattr(module, "spread_widths", module.uncertainty.widths_of(info) if info else None)


@pytest.fixture()
def widths(module, monkeypatch):
    """Made-up half-widths, so that the numbers are easy to check. The fake model predicts pKd 6.0 for every pair, which is
    the band "high"."""
    use_widths(module, monkeypatch, {"version": 1, "coverage": 0.8, "half_widths": HALF_WIDTHS})
    return HALF_WIDTHS


@pytest.fixture()
def no_widths(module, monkeypatch):
    use_widths(module, monkeypatch, None)


def test_the_api_gives_the_interval_of_the_group_and_band_of_the_pair(client, module, widths):
    inside = client.post("/predict_api", json={"drug": module.EXAMPLES[0]["drug"], "target": module.EXAMPLE_PROTEIN}).get_json()
    found = inside["interval"]
    assert found["coverage"] == 0.8 and found["based_on"] == "inside_identical|high" and found["n_calibration"] == 400
    assert found["half_width"] == 0.9 and found["pKd_low"] == pytest.approx(5.1) and found["pKd_high"] == pytest.approx(6.9)
    # a higher Kd is a lower pKd: the Kd range is the pKd range turned around
    assert found["Kd_nM_low"] == pytest.approx(10 ** (9 - 6.9)) and found["Kd_nM_high"] == pytest.approx(10 ** (9 - 5.1))
    assert found["Kd_nM_low"] < inside["kd_nM"] < found["Kd_nM_high"]
    unknown = client.post("/predict_api", json={"drug": DRUG, "target": PROTEIN}).get_json()["interval"]
    assert unknown["based_on"] == "outside_protein" and unknown["half_width"] == 1.5     # no cell of its own: its group
    assert unknown["pKd_low"] == pytest.approx(4.5) and unknown["pKd_high"] == pytest.approx(7.5)


def test_a_drug_that_is_only_similar_is_calibrated_apart_from_a_training_drug(client, module, widths):
    """Same label ("inside"), two calibration groups: the drug's fingerprint is a training drug's (similarity 1) or not."""
    known = {"drug_similarity": 1.0, "protein_in_training": True}
    similar = {"drug_similarity": 0.8, "protein_in_training": True}
    assert module.domain.level(0.8, True)[0] == module.domain.level(1.0, True)[0] == "inside"
    assert module.interval_of(6.0, known)["based_on"] == "inside_identical|high"
    found = module.interval_of(6.0, similar)
    assert found["based_on"] == "inside_similar" and found["half_width"] == 1.1 and found["n_calibration"] == 200   # no cell: its group
    assert module.interval_of(4.8, known)["based_on"] == "inside_identical|low"
    far = {"drug_similarity": 0.2, "protein_in_training": True}
    assert module.interval_of(6.0, far)["based_on"] == "outside_drug"
    identical = client.post("/predict_api", json={"drug": module.EXAMPLES[0]["drug"], "target": module.EXAMPLE_PROTEIN}).get_json()
    assert identical["applicability"]["drug_similarity"] == 1.0 and identical["interval"]["based_on"] == "inside_identical|high"


def test_a_group_without_a_width_of_its_own_gets_the_width_of_all_pairs(client, module, monkeypatch):
    use_widths(module, monkeypatch, {"version": 1, "coverage": 0.8, "half_widths": {"all": {"half_width": 1.1, "n": 500}}})
    found = client.post("/predict_api", json={"drug": module.EXAMPLES[1]["drug"], "target": module.EXAMPLE_PROTEIN}).get_json()["interval"]
    assert found["based_on"] == "all" and found["half_width"] == 1.1 and found["n_calibration"] == 500


def test_the_page_shows_the_interval_and_says_what_it_is_about(client, module, widths):
    page = client.post("/predict", data={"drug": module.EXAMPLES[0]["drug"], "target": module.EXAMPLE_PROTEIN}).get_data(as_text=True)
    assert "80% interval:" in page and "pKd 5.1 to" in page and "6.9 (Kd 126 nM to 7.94 \u00b5M)" in page
    assert "Measured on 400 held-out pairs" in page
    assert "The interval</strong>" in page and "what BindingDB records" in page and "cutoff" in page
    assert "real measurements" not in page          # these made-up widths have no measured share for them
    assert page.index("80% interval:") < page.index("domain-inside")        # under the number, above the label


def test_the_page_says_how_often_the_interval_held_for_real_measurements(client, module, monkeypatch):
    info = {"version": 1, "coverage": 0.8, "half_widths": HALF_WIDTHS,
            "coverage_measured_on_other_half": {"all": {"coverage": 0.8, "n": 5000}, "uncensored": {"coverage": 0.706, "n": 2600}}}
    use_widths(module, monkeypatch, info)
    page = client.post("/predict", data={"drug": module.EXAMPLES[0]["drug"], "target": module.EXAMPLE_PROTEIN}).get_data(as_text=True)
    assert "For recorded values that are real measurements, not the cutoff, it held for about 71% of the pairs" in " ".join(page.split())


def test_the_page_without_measured_widths_has_no_interval(client, module, no_widths):
    page = client.post("/predict", data={"drug": module.EXAMPLES[0]["drug"], "target": module.EXAMPLE_PROTEIN}).get_data(as_text=True)
    assert "interval" not in page.lower() and "pKd 6.00" in page
    assert client.post("/predict_api", json={"drug": DRUG, "target": PROTEIN}).get_json()["interval"] is None


def test_batch_json_has_the_interval_ends_and_none_for_a_pair_that_failed(client, module, widths):
    pairs = [{"drug": module.EXAMPLES[0]["drug"], "target": module.EXAMPLE_PROTEIN}, {"drug": "not smiles", "target": PROTEIN}]
    first, second = client.post("/predict_batch", json={"pairs": pairs}).get_json()["results"]
    assert first["pKd_low"] == pytest.approx(5.1) and first["pKd_high"] == pytest.approx(6.9)
    assert second["pKd_low"] is None and second["pKd_high"] is None and "Invalid drug" in second["error"]
    single = client.post("/predict_api", json={"drug": pairs[0]["drug"], "target": pairs[0]["target"]}).get_json()["interval"]
    assert (first["pKd_low"], first["pKd_high"]) == (round(single["pKd_low"], 3), round(single["pKd_high"], 3))


def test_batch_json_says_how_many_pairs_each_interval_was_measured_on(client, module, widths):
    pairs = [{"drug": module.EXAMPLES[0]["drug"], "target": module.EXAMPLE_PROTEIN}, {"drug": DRUG, "target": PROTEIN}]
    first, second = client.post("/predict_batch", json={"pairs": pairs}).get_json()["results"]
    for row, pair in zip((first, second), pairs):
        single = client.post("/predict_api", json=pair).get_json()["interval"]
        assert row["n_calibration"] == single["n_calibration"]
    assert (first["n_calibration"], second["n_calibration"]) == (400, 50)         # the cell, and the group (no cell of its own)


def test_batch_csv_has_three_more_columns_when_the_widths_are_there(client, module, widths):
    body = "drug,target\n%s,%s\n" % (module.EXAMPLES[0]["drug"], module.EXAMPLE_PROTEIN)
    reply = client.post("/predict_batch", data=body, content_type="text/csv")
    row = next(csv.DictReader(io.StringIO(reply.get_data(as_text=True))))
    assert list(row)[-4:] == ["typical_error_pKd", "pKd_low", "pKd_high", "n_calibration"]
    assert (row["pKd_low"], row["pKd_high"], row["n_calibration"]) == ("5.1", "6.9", "400")


def test_batch_csv_keeps_its_nine_columns_without_measured_widths(client, module, no_widths):
    body = "drug,target\n%s,%s\n" % (DRUG, PROTEIN)
    header = client.post("/predict_batch", data=body, content_type="text/csv").get_data(as_text=True).splitlines()[0]
    assert header == "drug,target,pKd,Kd_nM,error,domain,drug_similarity,protein_in_training,typical_error_pKd"


def test_the_app_does_not_start_when_the_files_belong_to_other_weights_than_the_ones_it_loaded(monkeypatch):
    """The labels (applicability.json) and the intervals (uncertainty.json) are checked against the hash of the weights the
    predictor loaded, not against the model file on disk at the moment they are read: a deployment that replaces the model
    and these files in between would otherwise serve this network with the other model's labels and intervals."""
    monkeypatch.setitem(sys.modules, "dti_mlp", fake_predictor_module(sha256="0" * 64))
    monkeypatch.syspath_prepend(ROOT)
    sys.modules.pop("app", None)
    with pytest.raises(ValueError, match="another model"):
        importlib.import_module("app")
    sys.modules.pop("app", None)


def test_the_widths_file_of_the_repository_belongs_to_the_model_of_the_repository(module):
    """app.py refuses to start when uncertainty.json was measured for another model (uncertainty.load), so reaching this
    line already proves it; the file, when there, also has to describe the 80% interval."""
    if module.spread is not None:
        assert module.spread["coverage"] == 0.8 and None in module.spread_widths
        assert module.uncertainty.COVERAGE == module.spread["coverage"]
