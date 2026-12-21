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
