from terrabind_chembert import TerraBindChemBERTConfig


def test_public_api() -> None:
    assert TerraBindChemBERTConfig is not None


def test_model_symbol_is_exported() -> None:
    import terrabind_chembert

    assert "TerraBindChemBERTModel" in terrabind_chembert.__all__
