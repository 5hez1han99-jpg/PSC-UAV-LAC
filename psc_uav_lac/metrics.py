"""D/E accounting helpers; arithmetic mean and aggregate ratio stay distinct."""

import numpy as np


def system_energy_efficiency(completed_bits, energy):
    """Original completed bits per joule, with zero for no execution/data."""
    if energy < 0 or completed_bits < 0:
        raise ValueError("energy and completed bits must be nonnegative")
    if energy == 0:
        if completed_bits > 0:
            raise ValueError("positive completed data requires positive energy")
        return 0.0
    return float(completed_bits / energy)


def episode_energy_metrics(infos):
    """Metrics for one complete episode, in SI units (bit/J and J)."""
    if not infos:
        raise ValueError("at least one slot is required")
    energy = sum(float(np.sum(info["energy"])) for info in infos)
    bits = sum(float(np.sum(info["completed_bits"])) for info in infos)
    return {
        "energy_efficiency_bit_per_J": float(np.mean([
            info["mean_energy_efficiency"] for info in infos
        ])),
        "system_energy_efficiency_bit_per_J": system_energy_efficiency(bits, energy),
        "total_completed_bits": bits,
        "total_energy_J": energy,
    }
