"""Optional production-kernel adapters with explicit availability contracts."""

from .gdn2 import FLA_GDN2_VERSION, FlaGdn2Status, fla_gdn2_status, run_fla_gdn2

__all__ = [
    "FLA_GDN2_VERSION",
    "FlaGdn2Status",
    "fla_gdn2_status",
    "run_fla_gdn2",
]
