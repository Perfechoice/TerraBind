from terrabind_chembert.bindingdb import choose_affinity, extract_bindingdb_record, parse_numeric_value


def test_parse_numeric_value_handles_relational_prefixes() -> None:
    assert parse_numeric_value(" <10 ") == 10.0
    assert parse_numeric_value("~0.24") == 0.24
    assert parse_numeric_value("") is None
    assert parse_numeric_value("abc") is None


def test_choose_affinity_respects_priority() -> None:
    row = {
        "Ki (nM)": "",
        "IC50 (nM)": "25",
        "Kd (nM)": "5",
        "EC50 (nM)": "",
    }
    assert choose_affinity(row, priority=("Kd", "IC50")) == ("Kd", 5.0)
    assert choose_affinity(row, priority=("Ki", "IC50")) == ("IC50", 25.0)


def test_extract_bindingdb_record_normalizes_fields() -> None:
    row = {
        "BindingDB Reactant_set_id": "123",
        "Ligand SMILES": "CCO",
        "Target Name": "Example target",
        "BindingDB Target Chain Sequence 1": "ac d",
        "UniProt (SwissProt) Primary ID of Target Chain 1": "P12345",
        "Ki (nM)": "100",
        "IC50 (nM)": "",
        "Kd (nM)": "",
        "EC50 (nM)": "",
        "PDB ID(s) for Ligand-Target Complex": "1ABC",
        "Ligand HET ID in PDB": "LIG",
    }
    record = extract_bindingdb_record(row, row_index=7)
    assert record is not None
    assert record.sample_id == "123"
    assert record.target_sequence == "ACD"
    assert record.affinity_type == "Ki"
    assert record.affinity_value_nm == 100.0
    assert record.uniprot_id == "P12345"
    assert record.pdb_complex_ids == "1ABC"
