"""
Jig pipeline tools.
scale_jig assumes uniform scaling — volume scales as (factor^3).
Target weight and alloy density drive the scale factor.
"""

import math
from config import ALLOY_DENSITY


def scale_jig(stl_path: str, target_weight_g: float, alloy_density: float = ALLOY_DENSITY) -> dict:
    """
    Compute the uniform scale factor needed to hit target_weight_g.
    Returns scale factor and expected volume — does NOT modify the file.
    Pass result to your slicer or Fusion 360 script.
    """
    target_volume_cm3 = target_weight_g / alloy_density

    # Attempt to read current bounding volume from STL if trimesh is available
    current_volume_cm3 = None
    scale_factor = None

    try:
        import trimesh
        mesh = trimesh.load(stl_path)
        current_volume_cm3 = abs(mesh.volume) / 1000.0  # mm³ → cm³
        scale_factor = (target_volume_cm3 / current_volume_cm3) ** (1 / 3)
    except Exception as e:
        return {
            "error": f"Could not read STL volume: {e}",
            "tip": "Install trimesh: pip install trimesh",
        }

    return {
        "stl": stl_path,
        "target_weight_g": target_weight_g,
        "alloy_density_g_cm3": alloy_density,
        "current_volume_cm3": round(current_volume_cm3, 4),
        "target_volume_cm3": round(target_volume_cm3, 4),
        "scale_factor": round(scale_factor, 6),
        "scale_percent": round(scale_factor * 100, 2),
    }


def estimate_weight(volume_cm3: float, alloy_density: float = ALLOY_DENSITY) -> float:
    return round(volume_cm3 * alloy_density, 2)


def volume_for_weight(weight_g: float, alloy_density: float = ALLOY_DENSITY) -> float:
    return round(weight_g / alloy_density, 4)
