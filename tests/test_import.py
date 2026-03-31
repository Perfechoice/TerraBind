from terrabind_chembert import TerraBindChemBERTConfig, TerraBindChemBERTModel


def test_public_api() -> None:
    assert TerraBindChemBERTConfig is not None
    assert TerraBindChemBERTModel is not None
