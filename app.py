import os

from DeepPurpose import DTI as models
from DeepPurpose import utils
from flask import Flask, jsonify, render_template, request
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

DRUG_ENCODING, TARGET_ENCODING = "Transformer", "CNN"
AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")
MAX_LENGTH = 5000

app = Flask(__name__)
dti_model = models.model_pretrained(path_dir="DTI_Model")


def validate(drug, target):
    """Return (drug, target, error). The inputs are cleaned; error is None when both are valid."""
    drug = (drug or "").strip()
    target = "".join((target or "").split()).upper()
    if not drug or len(drug) > MAX_LENGTH or Chem.MolFromSmiles(drug) is None:
        return None, None, "Invalid drug: enter a valid SMILES string."
    if not target or len(target) > MAX_LENGTH or set(target) - AMINO_ACIDS:
        return None, None, "Invalid protein: use only the 20 standard amino-acid letters."
    return drug, target, None


def predict_affinity(drug, target):
    """Predicted pKd = 9 - log10(Kd in nM). Higher means tighter binding."""
    data = utils.data_process([drug], [target], [1], DRUG_ENCODING, TARGET_ENCODING, split_method="no_split")
    return float(dti_model.predict(data)[0])


def kd_nm(pkd):
    return 10 ** (9 - pkd)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    drug, target, error = validate(request.form.get("drug"), request.form.get("target"))
    if error:
        return render_template("index.html", prediction_text=error), 400
    pkd = predict_affinity(drug, target)
    text = f"Predicted pKd: {pkd:.2f} (Kd about {kd_nm(pkd):.3g} nM; higher pKd means tighter binding)"
    return render_template("index.html", prediction_text=text)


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


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
