import os

from flask import Flask, Response, jsonify, render_template, request
from rdkit import Chem, RDLogger

import batch
from dti_mlp import Predictor

RDLogger.DisableLog("rdApp.*")

AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")
MAX_LENGTH = 5000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 3 * 1024 * 1024  # 200 pairs of the longest allowed drug and protein fit easily
dti_model = Predictor(os.path.join(os.path.dirname(os.path.abspath(__file__)), "DTI_MLP", "model.pt"))


def validate(drug, target):
    """Return (drug, target, error). drug is an RDKit molecule and target a cleaned sequence; error is None when both are valid."""
    drug = (drug or "").strip()
    target = "".join((target or "").split()).upper()
    mol = Chem.MolFromSmiles(drug) if drug and len(drug) <= MAX_LENGTH else None
    if mol is None:
        return None, None, "Invalid drug: enter a valid SMILES string."
    if not target or len(target) > MAX_LENGTH or set(target) - AMINO_ACIDS:
        return None, None, "Invalid protein: use only the 20 standard amino-acid letters."
    return mol, target, None


def predict_affinity(mol, target):
    """Predicted pKd = 9 - log10(Kd in nM). Higher means tighter binding."""
    return dti_model.predict(mol, target)


def kd_nm(pkd):
    return 10 ** (9 - pkd)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    drug, target, error = validate(request.form.get("drug"), request.form.get("target"))
    if error:
        return render_template("index.html", prediction_text=error, is_error=True,
                               drug=request.form.get("drug"), target=request.form.get("target")), 400
    pkd = predict_affinity(drug, target)
    text = f"Predicted pKd: {pkd:.2f} (Kd about {kd_nm(pkd):.3g} nM; higher pKd means tighter binding)"
    return render_template("index.html", prediction_text=text,
                           drug=request.form.get("drug"), target=request.form.get("target"))


@app.route("/predict_api", methods=["POST"])
def predict_api():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error='Send JSON like {"drug": "<SMILES>", "target": "<protein sequence>"}.'), 400
    drug, target, error = validate(payload.get("drug"), payload.get("target"))
    if error:
        return jsonify(error=error), 400
    pkd = predict_affinity(drug, target)
    return jsonify(binding_affinity=pkd, kd_nM=kd_nm(pkd))


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    """Many pairs in one request: JSON {"pairs": [{"drug": ..., "target": ...}]} or a CSV body (Content-Type: text/csv)."""
    as_csv = request.mimetype == "text/csv"
    try:
        if as_csv:
            pairs = batch.read_pairs(request.get_data(as_text=True))
        else:
            payload = request.get_json(silent=True)
            items = payload.get("pairs") if isinstance(payload, dict) else None
            if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
                raise ValueError('Send JSON like {"pairs": [{"drug": "<SMILES>", "target": "<protein sequence>"}]} '
                                 "or a CSV with the columns drug and target and the header Content-Type: text/csv.")
            pairs = batch.check_count([(str(i.get("drug") or ""), str(i.get("target") or "")) for i in items])
    except ValueError as err:
        return jsonify(error=str(err)), 400
    rows = batch.predict_pairs(pairs, validate, predict_affinity)
    if as_csv:
        return Response(batch.to_csv(rows), mimetype="text/csv")
    return jsonify(results=rows)


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
