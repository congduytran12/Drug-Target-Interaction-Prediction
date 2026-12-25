import os

from flask import Flask, Response, jsonify, render_template, request
from rdkit import Chem, RDLogger

import batch
import uncertainty
from applicability import Domain
from dti_mlp import Predictor

RDLogger.DisableLog("rdApp.*")

AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")
MAX_LENGTH = 5000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 3 * 1024 * 1024  # 200 pairs of the longest allowed drug and protein fit easily
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "DTI_MLP")
dti_model = Predictor(os.path.join(MODEL_DIR, "model.pt"))
# Both files are checked against the weights loaded above, not against the model file on disk at the moment they are read:
# a deployment that replaces the model and these files while the app starts must not give this network another one's labels.
domain = Domain.load(MODEL_DIR, dti_model.sha256)   # training drugs and proteins; labels each prediction inside / edge / outside (applicability.py)
spread = uncertainty.load(MODEL_DIR, dti_model.sha256)   # measured half-widths of the 80% interval (uncertainty.py); None when the file is not there
spread_widths = uncertainty.widths_of(spread) if spread else None

# Carbonic anhydrase II, a protein the model was trained on, with three drugs that get three different labels.
# All three pairs are held-out test pairs of BindingDB: the model never trained on them.
EXAMPLE_PROTEIN = ("MSHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQDKAVLKGGPLDGTYRLIQFHFHWGSLDGQGSEHTVDKKKYAAELHL"
                   "VHWNTKYGDFGKAVQQPDGLAVLGIFLKVGSAKPGLQKVVDVLDSIKTKGKSADFTNFDPRGLLPESLDYWTYPGSLTTPPLLECVTWIVLKEPISVSSEQVLKFRKLNFNGEGEPEELM"
                   "VDNWRPAQPLKNRQIKASFK")
EXAMPLES = (
    {"label": "Inside the domain", "drug": "NS(=O)(=O)c1c(F)c(F)c(F)c(F)c1F"},
    {"label": "Edge of the domain", "drug": "NS(=O)(=O)OCC1CCc2ccccc2O1"},
    {"label": "Outside the domain", "drug": "NS(=O)(=O)Oc1ccccc1"},
)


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


def format_kd(nm):
    """Kd with a readable unit: 537 nM, 1.2 µM."""
    for unit, size in (("mM", 1e6), ("µM", 1e3), ("nM", 1.0)):
        if float("%.3g" % nm) >= size:
            return "%.3g %s" % (nm / size, unit)
    return "%.3g pM" % (nm * 1e3)


def interval_of(pkd, assessment):
    """The 80% interval around a predicted pKd (a dict), or None when DTI_MLP has no uncertainty.json.

    Its half-width was measured on held-out pairs of the same calibration group (the applicability group, with the drugs of
    "inside" told apart by whether the fingerprint is a training drug's) and the same predicted level."""
    if spread_widths is None:
        return None
    group = uncertainty.calibration_group(domain.level(assessment["drug_similarity"], assessment["protein_in_training"])[1],
                                          assessment["drug_similarity"])
    half, n, key = uncertainty.lookup(spread_widths, group, pkd)
    low, high = pkd - half, pkd + half
    return {"coverage": spread["coverage"], "pKd_low": low, "pKd_high": high, "Kd_nM_low": kd_nm(high), "Kd_nM_high": kd_nm(low),
            "half_width": half, "based_on": "all" if key is None else key, "n_calibration": n}


def interval_ends(pkd, assessment):
    """(low, high, number of held-out pairs behind it) for the batch columns, or None."""
    found = interval_of(pkd, assessment)
    return (found["pKd_low"], found["pKd_high"], found["n_calibration"]) if found else None


def measured_share(name):
    """Share (in %) of the held-out pairs of one slice (for example "uncensored") inside their interval, as measured on pairs
    that were not used to calibrate it and written to uncertainty.json; None when the file does not have it."""
    part = ((spread or {}).get("coverage_measured_on_other_half") or {}).get(name)
    return round(100 * part["coverage"]) if part else None


def interval_text(found):
    """The interval as the page shows it, or None."""
    if not found:
        return None
    return {"percent": round(100 * found["coverage"]), "low": "%.1f" % found["pKd_low"], "high": "%.1f" % found["pKd_high"],
            "kd_low": format_kd(found["Kd_nM_low"]), "kd_high": format_kd(found["Kd_nM_high"]), "n": found["n_calibration"],
            "measured_percent": measured_share("uncensored")}


def render_page(**context):
    return render_template("index.html", thresholds={"far": domain.far, "close": domain.close}, training=domain.info["training"],
                           example_protein=EXAMPLE_PROTEIN, examples=EXAMPLES, **context)


@app.route("/")
def home():
    return render_page()


@app.route("/predict", methods=["POST"])
def predict():
    drug_text, target_text = request.form.get("drug", ""), request.form.get("target", "")
    drug, target, error = validate(drug_text, target_text)
    if error:
        field = "drug" if error.startswith("Invalid drug") else "target"
        return render_page(error=error, error_field=field, drug=drug_text, target=target_text), 400
    pkd = predict_affinity(drug, target)
    found = domain.assess(drug, target)
    result = {"pkd": "%.2f" % pkd, "kd": format_kd(kd_nm(pkd)), "domain": found, "interval": interval_text(interval_of(pkd, found))}
    return render_page(result=result, drug=drug_text, target=target_text)


@app.route("/predict_api", methods=["POST"])
def predict_api():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error='Send JSON like {"drug": "<SMILES>", "target": "<protein sequence>"}.'), 400
    drug, target, error = validate(payload.get("drug"), payload.get("target"))
    if error:
        return jsonify(error=error), 400
    pkd = predict_affinity(drug, target)
    found = domain.assess(drug, target)
    return jsonify(binding_affinity=pkd, kd_nM=kd_nm(pkd), applicability=found, interval=interval_of(pkd, found))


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
    rows = batch.predict_pairs(pairs, validate, predict_affinity, domain.assess, interval_ends if spread_widths else None)
    if as_csv:
        return Response(batch.to_csv(rows), mimetype="text/csv")
    return jsonify(results=rows)


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
