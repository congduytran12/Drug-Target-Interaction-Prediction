"""Web API tests. The trained model is replaced by a stand-in, so only flask and rdkit are needed."""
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


def test_single_prediction_still_works(client):
    reply = client.post("/predict_api", json={"drug": DRUG, "target": PROTEIN})
    assert reply.status_code == 200 and reply.get_json()["binding_affinity"] == 6.0


def test_batch_json_predicts_every_pair_and_marks_the_bad_one(client):
    pairs = [{"drug": DRUG, "target": PROTEIN}, {"drug": "not smiles", "target": PROTEIN},
             {"drug": DRUG, "target": "MK1"}]
    reply = client.post("/predict_batch", json={"pairs": pairs})
    assert reply.status_code == 200
    results = reply.get_json()["results"]
    assert results[0]["pKd"] == 6.0 and results[0]["Kd_nM"] == 1000.0 and results[0]["error"] is None
    assert "Invalid drug" in results[1]["error"] and results[1]["pKd"] is None
    assert "Invalid protein" in results[2]["error"]


def test_batch_csv_in_csv_out(client):
    body = "drug,target\n%s,%s\n" % (DRUG, PROTEIN)
    reply = client.post("/predict_batch", data=body, content_type="text/csv")
    assert reply.status_code == 200 and reply.mimetype == "text/csv"
    lines = reply.get_data(as_text=True).splitlines()
    assert lines[0] == "drug,target,pKd,Kd_nM,error" and ",6.0,1000.0," in lines[1]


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
