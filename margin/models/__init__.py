from .margin import MAGRINModel
from .dscm import MAGRINDSCM

__all__ = ["MAGRINModel", "ClinicalSCM", "MAGRINDSCM"]


def __getattr__(name):
    if name == "ClinicalSCM":
        from .scm import ClinicalSCM

        return ClinicalSCM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
