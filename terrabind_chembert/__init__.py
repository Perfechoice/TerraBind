from .config import TerraBindChemBERTConfig

__all__ = ["TerraBindChemBERTConfig", "TerraBindChemBERTModel"]


def __getattr__(name: str):
    if name == "TerraBindChemBERTModel":
        from .model import TerraBindChemBERTModel

        return TerraBindChemBERTModel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
