"""5 workflow tabs for the `slm_sim` desktop GUI."""

from __future__ import annotations

from .base import AppContext, BaseTab
from .tab_laser import LaserTab
from .tab_materials import MaterialsTab
from .tab_measurement import MeasurementTab
from .tab_results import ResultsTab
from .tab_sample import SampleTab

__all__ = [
    "AppContext",
    "BaseTab",
    "SampleTab",
    "MaterialsTab",
    "LaserTab",
    "MeasurementTab",
    "ResultsTab",
]
