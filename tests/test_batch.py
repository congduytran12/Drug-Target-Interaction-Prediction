import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import batch  # noqa: E402


def fake_validate(drug, target):
    if not drug.strip().startswith("C"):
        return None, None, "Invalid drug: enter a valid SMILES string."
    return drug.strip(), "".join(target.split()).upper(), None


def test_header_names_are_flexible():
    assert batch.read_pairs("Drug,Protein\nCCO,MKT\n") == [("CCO", "MKT")]
    assert batch.read_pairs("\ufeffid,SMILES,sequence\n1,CCO,MKT\n") == [("CCO", "MKT")]


def test_missing_columns_is_an_error():
    with pytest.raises(ValueError, match="columns"):
        batch.read_pairs("a,b\n1,2\n")
    with pytest.raises(ValueError, match="columns"):
        batch.read_pairs("")


def test_no_rows_and_too_many_rows_are_errors():
    with pytest.raises(ValueError, match="No drug-target"):
        batch.read_pairs("drug,target\n")
    text = "drug,target\n" + "CCO,MKT\n" * (batch.MAX_PAIRS + 1)
    with pytest.raises(ValueError, match="Too many"):
        batch.read_pairs(text)
    assert len(batch.read_pairs("drug,target\n" + "CCO,MKT\n" * batch.MAX_PAIRS)) == batch.MAX_PAIRS


def test_a_bad_pair_does_not_stop_the_others():
    rows = batch.predict_pairs([("CCO", " mkt "), ("xyz", "MKT")], fake_validate, lambda mol, seq: 6.0)
    assert rows[0] == {"drug": "CCO", "target": "MKT", "pKd": 6.0, "Kd_nM": 1000.0, "error": None}
    assert rows[1]["pKd"] is None and rows[1]["Kd_nM"] is None and "Invalid drug" in rows[1]["error"]


def test_csv_output():
    rows = batch.predict_pairs([("CCO", "MKT"), ("xyz", "MKT")], fake_validate, lambda mol, seq: 7.25)
    lines = batch.to_csv(rows).splitlines()
    assert lines[0] == "drug,target,pKd,Kd_nM,error"
    assert lines[1] == "CCO,MKT,7.25,56.23,"
    assert lines[2].startswith("xyz,MKT,,,Invalid drug")


def test_csv_output_defuses_formulas():
    rows = [{"drug": "=1+1", "target": "MKT", "pKd": None, "Kd_nM": None, "error": "bad"}]
    assert batch.to_csv(rows).splitlines()[1].startswith("'=1+1,")


def test_run_file_end_to_end(tmp_path):
    src = tmp_path / "pairs.csv"
    src.write_text("drug,target\nCCO,MKT\nxyz,MKT\n", encoding="utf-8")
    summary, table, out = batch.run_file(str(src), fake_validate, lambda mol, seq: 6.0)
    assert summary.startswith("### 1 of 2 pairs predicted, 1 with an error")
    assert table[0] == ["CCO", "MKT", 6.0, 1000.0, ""] and table[1][2] == ""
    assert open(out, encoding="utf-8").read().splitlines()[1] == "CCO,MKT,6.0,1000.0,"


def test_run_file_reports_problems_instead_of_raising(tmp_path):
    assert batch.run_file(None, None, None)[0] == "### Choose a file first"
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    summary, table, out = batch.run_file(str(bad), None, None)
    assert "columns" in summary and table is None and out is None


def fake_assess(mol, seq):
    far = seq.startswith("Z")
    return {"domain": "outside" if far else "inside", "drug_similarity": 0.31 if far else 1.0,
            "protein_in_training": not far, "typical_error_pKd": 1.4 if far else 0.8,
            "nearest_training_drug": "CCO", "message": "x"}


def test_domain_columns_are_added_only_when_assess_is_given():
    plain = batch.predict_pairs([("CCO", "MKT")], fake_validate, lambda mol, seq: 6.0)
    assert set(plain[0]) == set(batch.FIELDS)
    rows = batch.predict_pairs([("CCO", "MKT"), ("CCO", "ZZZ"), ("xyz", "MKT")], fake_validate, lambda mol, seq: 6.0, fake_assess)
    assert [r["domain"] for r in rows] == ["inside", "outside", None]
    assert rows[1]["drug_similarity"] == 0.31 and rows[1]["protein_in_training"] is False
    assert [r["typical_error_pKd"] for r in rows] == [0.8, 1.4, None]
    assert rows[2]["drug_similarity"] is None and rows[2]["protein_in_training"] is None and "Invalid drug" in rows[2]["error"]
    assert set(rows[0]) == set(batch.fields(True))


def test_csv_gets_the_domain_columns_after_the_original_five():
    rows = batch.predict_pairs([("CCO", "MKT"), ("CCO", "ZZZ"), ("xyz", "MKT")], fake_validate, lambda mol, seq: 7.25, fake_assess)
    lines = batch.to_csv(rows).splitlines()
    assert lines[0] == "drug,target,pKd,Kd_nM,error,domain,drug_similarity,protein_in_training,typical_error_pKd"
    assert lines[1] == "CCO,MKT,7.25,56.23,,inside,1.0,True,0.8"
    assert lines[2] == "CCO,ZZZ,7.25,56.23,,outside,0.31,False,1.4"
    assert lines[3].startswith("xyz,MKT,,,Invalid drug") and lines[3].endswith(",,,,")
    assert batch.to_csv([]).splitlines() == ["drug,target,pKd,Kd_nM,error"]


def test_run_file_with_assess_has_the_extra_columns_and_counts_outside_pairs(tmp_path):
    src = tmp_path / "pairs.csv"
    src.write_text("drug,target\nCCO,MKT\nCCO,ZZZ\nxyz,MKT\n", encoding="utf-8")
    summary, table, out = batch.run_file(str(src), fake_validate, lambda mol, seq: 6.0, fake_assess)
    assert summary == ("### 2 of 3 pairs predicted, 1 with an error (see the error column), "
                       "1 outside the model's applicability domain (less reliable, see the domain column)")
    assert table[0] == ["CCO", "MKT", 6.0, 1000.0, "", "inside", 1.0, True, 0.8] and table[2][5:] == ["", "", "", ""]
    assert all(len(row) == len(batch.fields(True)) for row in table)
    assert open(out, encoding="utf-8").read().splitlines()[0].endswith(
        ",domain,drug_similarity,protein_in_training,typical_error_pKd")


def test_run_file_without_assess_is_unchanged(tmp_path):
    """The Hugging Face demo calls run_file the old way until it is updated; its table must keep five columns."""
    src = tmp_path / "pairs.csv"
    src.write_text("drug,target\nCCO,MKT\n", encoding="utf-8")
    summary, table, out = batch.run_file(str(src), fake_validate, lambda mol, seq: 6.0)
    assert summary == "### 1 of 1 pairs predicted" and len(table[0]) == 5


def fake_interval(pkd, found):
    """Half-width of the typical error, measured on 120 pairs; no interval for a pair that is far from everything."""
    if found["domain"] == "outside" and found["drug_similarity"] < 0.2:
        return None
    half = found["typical_error_pKd"]
    return pkd - half, pkd + half, 120


def test_interval_columns_are_added_only_when_assess_and_interval_are_given():
    pairs = [("CCO", "MKT"), ("CCO", "ZZZ"), ("xyz", "MKT")]
    rows = batch.predict_pairs(pairs, fake_validate, lambda mol, seq: 7.25, fake_assess, fake_interval)
    assert (rows[0]["pKd_low"], rows[0]["pKd_high"], rows[0]["n_calibration"]) == (6.45, 8.05, 120)
    assert (rows[1]["pKd_low"], rows[1]["pKd_high"], rows[1]["n_calibration"]) == (5.85, 8.65, 120)
    assert rows[2]["pKd_low"] is None and rows[2]["pKd_high"] is None and "Invalid drug" in rows[2]["error"]
    assert rows[2]["n_calibration"] is None
    assert set(rows[0]) == set(batch.fields(True, True))
    # An interval needs the applicability group, so it is ignored without assess, and left out when not given.
    assert set(batch.predict_pairs(pairs[:1], fake_validate, lambda mol, seq: 7.25, None, fake_interval)[0]) == set(batch.FIELDS)
    assert set(batch.predict_pairs(pairs[:1], fake_validate, lambda mol, seq: 7.25, fake_assess)[0]) == set(batch.fields(True))
    assert batch.fields(False, True) == batch.FIELDS + batch.INTERVAL_FIELDS


def test_a_pair_without_an_interval_keeps_its_prediction():
    def far(mol, seq):
        return dict(fake_assess(mol, seq), drug_similarity=0.1)
    row = batch.predict_pairs([("CCO", "ZZZ")], fake_validate, lambda mol, seq: 7.25, far, fake_interval)[0]
    assert row["pKd"] == 7.25 and row["pKd_low"] is None and row["pKd_high"] is None and row["error"] is None
    assert row["n_calibration"] is None


def test_an_interval_function_that_gives_only_the_two_ends_leaves_the_count_empty():
    """The Hugging Face demo calls predict_pairs with a function that returns (low, high); that keeps working."""
    row = batch.predict_pairs([("CCO", "MKT")], fake_validate, lambda mol, seq: 7.25, fake_assess,
                              lambda pkd, found: (pkd - 1, pkd + 1))[0]
    assert (row["pKd_low"], row["pKd_high"], row["n_calibration"]) == (6.25, 8.25, None)


def test_csv_gets_the_interval_columns_after_the_domain_columns():
    rows = batch.predict_pairs([("CCO", "MKT"), ("CCO", "ZZZ"), ("xyz", "MKT")], fake_validate, lambda mol, seq: 7.25,
                               fake_assess, fake_interval)
    lines = batch.to_csv(rows).splitlines()
    assert lines[0] == ("drug,target,pKd,Kd_nM,error,domain,drug_similarity,protein_in_training,typical_error_pKd,"
                        "pKd_low,pKd_high,n_calibration")
    assert lines[1] == "CCO,MKT,7.25,56.23,,inside,1.0,True,0.8,6.45,8.05,120"
    assert lines[2] == "CCO,ZZZ,7.25,56.23,,outside,0.31,False,1.4,5.85,8.65,120"
    assert lines[3].startswith("xyz,MKT,,,Invalid drug") and lines[3].endswith(",,,,,,,")


def test_run_file_with_an_interval_has_three_more_columns(tmp_path):
    src = tmp_path / "pairs.csv"
    src.write_text("drug,target\nCCO,MKT\nxyz,MKT\n", encoding="utf-8")
    summary, table, out = batch.run_file(str(src), fake_validate, lambda mol, seq: 6.0, fake_assess, fake_interval)
    assert summary == "### 1 of 2 pairs predicted, 1 with an error (see the error column)"
    assert table[0] == ["CCO", "MKT", 6.0, 1000.0, "", "inside", 1.0, True, 0.8, 5.2, 6.8, 120] and table[1][5:] == [""] * 7
    assert all(len(row) == len(batch.fields(True, True)) for row in table)
    assert open(out, encoding="utf-8").read().splitlines()[0].endswith(",typical_error_pKd,pKd_low,pKd_high,n_calibration")
    # run_file with assess only keeps the nine columns the demo already shows.
    _, table, _ = batch.run_file(str(src), fake_validate, lambda mol, seq: 6.0, fake_assess)
    assert len(table[0]) == len(batch.fields(True)) == 9
