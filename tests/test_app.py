"""Web page and API tests. The trained model is replaced by a stand-in, so only flask and rdkit are needed.

The applicability-domain files are the real ones in DTI_MLP/, so the labels in these tests are the labels users get.
"""
import importlib
import os
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRUG = "CC(=O)Oc1ccccc1C(=O)O"
PROTEIN = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVV"


@pytest.fixture()
def client(monkeypatch):
    fake = types.ModuleType("dti_mlp")

    class Predictor:
        def __init__(self, path):
            pass

        def predict(self, mol, sequence):
            return 6.0

    fake.Predictor = Predictor
    monkeypatch.setitem(sys.modules, "dti_mlp", fake)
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
    lines = reply.get_data(as_text=True).splitlines()
    assert lines[0] == "drug,target,pKd,Kd_nM,error,domain,drug_similarity,protein_in_training,typical_error_pKd"
    single = client.post("/predict_api", json={"drug": DRUG, "target": PROTEIN}).get_json()["applicability"]
    assert ",6.0,1000.0,,outside," in lines[1] and lines[1].endswith(",False,%s" % single["typical_error_pKd"])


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
