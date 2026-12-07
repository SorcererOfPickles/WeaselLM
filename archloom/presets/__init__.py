"""Built-in reference architecture presets (Llama, Looped, MoE, PHOTON)."""

from archloom.presets.llama import build_llama_preset
from archloom.presets.looped import build_looped_preset
from archloom.presets.moe import build_moe_preset
from archloom.presets.photon import build_photon_preset
from archloom.presets.yoco import build_yoco_preset

__all__ = [
    "build_llama_preset",
    "build_looped_preset",
    "build_moe_preset",
    "build_photon_preset",
    "build_yoco_preset",
]