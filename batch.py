"""Predict many drug-target pairs at once: read a CSV, run every pair through the model, write the result as CSV.

The web API (app.py) and the Hugging Face demo share this file. The model is passed in as functions,
so the logic is tested without it (tests/test_batch.py).

Passing assess (applicability.Domain.assess) adds four columns that say whether each pair is inside the region
the model was trained on and how large the model's error was on held-out pairs like it. Without it the output
keeps the original five columns.
"""
import csv
import io
import os
import tempfile

MAX_PAIRS = 200
DRUG_NAMES = ("drug", "smiles")
TARGET_NAMES = ("target", "protein", "sequence")
FIELDS = ("drug", "target", "pKd", "Kd_nM", "error")
DOMAIN_FIELDS = ("domain", "drug_similarity", "protein_in_training", "typical_error_pKd")


def fields(with_domain):
    """Column names of the result: the original five, plus the domain columns when the pairs were assessed."""
    return FIELDS + DOMAIN_FIELDS if with_domain else FIELDS


def read_pairs(text):
    """(drug, target) pairs from a CSV whose header has a drug (or smiles) and a target (or protein, sequence) column."""
    rows = [r for r in csv.reader(io.StringIO((text or "").lstrip("\ufeff"))) if any(c.strip() for c in r)]
    header = [c.strip().lower() for c in rows[0]] if rows else []
    drug = next((header.index(n) for n in DRUG_NAMES if n in header), None)
    target = next((header.index(n) for n in TARGET_NAMES if n in header), None)
    if drug is None or target is None:
        raise ValueError("The first line must name the columns: drug (SMILES) and target (protein sequence).")
    pairs = [(r[drug] if drug < len(r) else "", r[target] if target < len(r) else "") for r in rows[1:]]
    return check_count(pairs)


def check_count(pairs):
    if not pairs:
        raise ValueError("No drug-target pairs found.")
    if len(pairs) > MAX_PAIRS:
        raise ValueError("Too many pairs (%d): the limit is %d per request." % (len(pairs), MAX_PAIRS))
    return pairs


def predict_pairs(pairs, validate, predict, assess=None):
    """One row per pair. validate(drug, target) -> (molecule, sequence, error); predict(molecule, sequence) -> pKd.

    assess(molecule, sequence) -> dict with the DOMAIN_FIELDS is optional (applicability.Domain.assess).
    A pair that fails validation gets an error message and no prediction; the other pairs are not affected.
    """
    rows = []
    for drug, target in pairs:
        mol, seq, error = validate(drug, target)
        row = {"drug": (drug or "").strip(), "target": "".join((target or "").split()).upper(),
               "pKd": None, "Kd_nM": None, "error": error}
        if assess:
            row.update(dict.fromkeys(DOMAIN_FIELDS))
        if not error:
            pkd = predict(mol, seq)
            row["pKd"], row["Kd_nM"] = round(pkd, 3), float("%.4g" % 10 ** (9 - pkd))
            if assess:
                found = assess(mol, seq)
                row.update({k: found[k] for k in DOMAIN_FIELDS})
        rows.append(row)
    return rows


def safe_cell(value):
    """Spreadsheet programs run a cell that starts with = + - @ as a formula, so such text gets a leading quote."""
    return "'" + value if isinstance(value, str) and value[:1] in ("=", "+", "-", "@") else value


def to_csv(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=fields(bool(rows) and "domain" in rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows({k: safe_cell("" if v is None else v) for k, v in row.items()} for row in rows)
    return out.getvalue()


def run_file(path, validate, predict, assess=None):
    """For the Hugging Face demo's file upload: (summary text, table rows, path of the result CSV).

    The table has the columns fields(assess is not None); give the Dataframe component those headers.
    """
    if not path:
        return "### Choose a file first", None, None
    try:
        with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
            pairs = read_pairs(f.read())
    except ValueError as err:
        return "### %s" % err, None, None
    rows = predict_pairs(pairs, validate, predict, assess)
    out = os.path.join(tempfile.mkdtemp(), "dti_results.csv")
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write(to_csv(rows))
    failed = sum(bool(r["error"]) for r in rows)
    summary = "### %d of %d pairs predicted" % (len(rows) - failed, len(rows))
    if failed:
        summary += ", %d with an error (see the error column)" % failed
    outside = sum(r.get("domain") == "outside" for r in rows)
    if outside:
        summary += ", %d outside the model's applicability domain (less reliable, see the domain column)" % outside
    return summary, [["" if r[k] is None else r[k] for k in fields(assess is not None)] for r in rows], out
