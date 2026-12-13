"""Built-in reference architecture presets (Llama, Looped, MoE, PHOTON)."""

from weasellm.presets.huginn import build_huginn_preset
from weasellm.presets.llama import build_block_subgraph, build_llama_preset
from weasellm.presets.looped import build_looped_preset
from weasellm.presets.moe import build_moe_preset
from weasellm.presets.photon import build_photon_preset
from weasellm.presets.photon_mod_loop import build_photon_mod_loop_preset
from weasellm.presets.selectively_tied import build_selectively_tied_preset
from weasellm.presets.yoco import build_yoco_preset

__all__ = [
    "build_block_subgraph",
    "build_huginn_preset",
    "build_llama_preset",
    "build_looped_preset",
    "build_moe_preset",
    "build_photon_mod_loop_preset",
    "build_photon_preset",
    "build_selectively_tied_preset",
    "build_yoco_preset",
]