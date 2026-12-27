"""Root water uptake and active root depth, with the formula CATHY uses (etran.f).

The active root depth z90 is the depth above which 90 % of the uptake occurs. It follows from ZROOT, but also
from the soil water: dry layers contribute less, so z90 moves while ZROOT stays constant.
"""
import numpy as np

import config as cfg


def feddes_stress(psi, pcana=cfg.PCANA, pcref=cfg.PCREF, pcwlt=cfg.PCWLT):
    """Uptake reduction (0 to 1): 0 when wetter than pcana, 1 down to pcref, falling to 0 at pcwlt."""
    psi = np.asarray(psi, float)
    g = np.clip((psi - pcwlt) / (pcref - pcwlt), 0.0, 1.0)
    return np.where(psi >= pcana, 0.0, g)


def root_weight(depth, zroot, pz=cfg.PZ):
    """Weight of the uptake at a depth: (1 - z/ZROOT) exp(-PZ z/ZROOT), 0 below ZROOT."""
    r = np.asarray(depth, float) / zroot
    return np.where(r < 1, (1 - r) * np.exp(-pz * r), 0.0)


def node_thickness(depth):
    """Soil thickness represented by each node of a column (depths increasing from 0)."""
    depth = np.asarray(depth, float)
    edges = np.r_[depth[0], 0.5 * (depth[1:] + depth[:-1]), depth[-1]]
    return np.diff(edges)


def uptake_profile(depth, psi, zroot, demand):
    """Uptake per depth (demand unit per m) of one column, for a transpiration demand at the surface."""
    dz = node_thickness(depth)
    w = root_weight(depth, zroot)
    return demand * w * feddes_stress(psi) / np.sum(w * dz)


def active_depth(depth, psi, zroot, fraction=0.90):
    """Depth above which `fraction` of the uptake occurs (nan without uptake)."""
    return depth_of_fraction(depth, uptake_profile(depth, psi, zroot, 1.0) * node_thickness(depth), fraction)


def depth_of_fraction(depth, uptake, fraction=0.90):
    """Depth above which `fraction` of the uptake per node occurs (nan without uptake)."""
    c = np.cumsum(uptake)
    if c[-1] <= 0:
        return np.nan
    return float(np.interp(fraction * c[-1], np.r_[0, c], np.r_[0, np.asarray(depth, float)]))


def active_depth_unstressed(zroot, fraction=0.90, pz=cfg.PZ):
    """z90 of a plant without water stress, on a fine grid: 0.61 ZROOT for PZ = 1."""
    r = np.linspace(0, 1, 5001)
    c = np.cumsum(root_weight(r, 1.0, pz))
    return float(zroot * r[np.searchsorted(c, fraction * c[-1])])
