"""The CATHY model of the line: grid, plants, soil and forcing, built with pyCATHY."""
import numpy as np
import pandas as pd

import config as cfg


def cell_x():
    """x of the CATHY cell centres along the ERT line."""
    return (np.arange(cfg.NX) + 0.5) * cfg.DX - cfg.OFFSET


def plant_map():
    """Vegetation class of each cell (NY, NX): 1 = bare soil, 6 to 10 = plants 1 to 5.

    CATHY gives a node the integer part of the mean class of the cells around it. With plants 2 to 6, an edge
    node of plant 5 would get (1 + 6) / 2 = 3, the root depth of plant 2. Here every edge falls in the classes 1
    to 5, which are all bare soil. The first cells of the line hold the classes 2 to 5, because pyCATHY writes
    blocks of any missing class over the map.
    """
    veg = np.ones((cfg.NY, cfg.NX), int)
    veg[:, :cfg.N_BARE] = np.arange(cfg.N_BARE) + 1
    for i, x in enumerate(cfg.PLANT_X):
        veg[:, np.abs(cell_x() - x) < cfg.PLANT_WIDTH / 2] = cfg.N_BARE + i + 1
    return veg


def node_class(cells):
    """Vegetation class CATHY gives to the nodes along the line (NX + 1), from the class of the cells (NX)."""
    left, right = np.r_[cells[0], cells], np.r_[cells, cells[-1]]
    return (left + right) // 2


def zroot_per_class(zroot):
    """Root depth of every vegetation class: the bare-soil classes, then the plants."""
    return [cfg.ZROOT_BARE] * cfg.N_BARE + np.asarray(zroot, float).tolist()


def feddes_table(zroot):
    """Feddes parameters of the line, one row per vegetation class (bare-soil classes first)."""
    return feddes_rows(zroot_per_class(zroot))


def feddes_rows(z):
    """Feddes parameters, one row per root depth in `z`."""
    n = len(z)
    t = pd.DataFrame({'PCANA': [cfg.PCANA] * n, 'PCREF': [cfg.PCREF] * n, 'PCWLT': [cfg.PCWLT] * n,
                      'ZROOT': z, 'PZ': [cfg.PZ] * n, 'OMGC': [cfg.OMGC] * n}, index=np.arange(1, n + 1))
    t.index.name = 'Veg nb'
    return t


def forcing_series(name, days, step_h):
    """(times, rain, demand): start of each forcing step (s), rain (m/s), daily shape of the demand (1/s).

    The demand of a surface node is its daily ET (m) times the last series, which sums to 1 over a day.
    The values hold from one time to the next; the last time only closes the run.
    """
    if cfg.RAIN_HOURS % step_h:
        raise ValueError(f'step_h must divide the rain duration ({cfg.RAIN_HOURS} h)')
    dose, every = cfg.FORCINGS[name]
    step = int(step_h * 3600)
    times = np.arange(0, days * 86400 + step, step)
    hour = (times % 86400) / 3600.0
    day = times // 86400
    a, b = cfg.DAY_START, cfg.DAY_END

    def daylight(h):                                      # integral of the half-sine up to hour h (0 to 1)
        return 0.5 * (1 - np.cos(np.pi * np.clip((h - a) / (b - a), 0, 1)))

    demand = (daylight(hour + step_h) - daylight(hour)) / step
    rainy = (day == 0) if every is None else (day % every == 0)
    rain = np.where(rainy & (hour < cfg.RAIN_HOURS), dose * 1e-3 / (cfg.RAIN_HOURS * 3600.0), 0.0)
    return times.astype(float), rain, demand


def surface_flux(node_x, rain, demand):
    """Net flux (m/s, + = rain) at the surface nodes for every forcing step: list of arrays."""
    planted = (np.abs(node_x[:, None] - cfg.PLANT_X) < cfg.PLANT_WIDTH / 2 - 1e-6).any(1)
    et = np.where(planted, cfg.ET_PLANT, cfg.ET_BARE) * 1e-3
    return [r - et * d for r, d in zip(rain, demand)]


def build(simu, forcing='weekly', days=14, step_h=3, zroot=cfg.ZROOT_TRUE, plants=None):
    """Write every CATHY input of the line in `simu` (a pyCATHY `CATHY` or `DA` object) and return its grid.

    plants: (vegetation map, Feddes table, surface flux function) of another plant layout; default: the five plants.
    """
    veg, feddes, flux = plants or (plant_map(), feddes_table(zroot), surface_flux)
    n_layers = len(cfg.LAYER_EDGES) - 1
    dem = np.full((cfg.NY, cfg.NX), 1e-3)
    dem[-1, -1] = 0.99e-3                                 # outlet
    simu.update_prepo_inputs(delta_x=cfg.DX, delta_y=cfg.DX, DEM=dem, nstr=n_layers, base=cfg.BASE, dr=cfg.DX,
                             zratio=(np.diff(cfg.LAYER_EDGES) / cfg.BASE).tolist())
    simu.update_veg_map(np.ones((cfg.NY, cfg.NX)))
    simu.update_zone(np.ones((cfg.NY, cfg.NX)))
    # the soil file must have one row per layer before the first run (the default one has 15 layers)
    simu.update_soil(PMIN=-1e35, SPP_map=cfg.SOIL, FP_map=feddes[:1])
    simu.run_preprocessor(KeepOutlet=True, verbose=False)
    simu.update_parm()
    simu.run_processor(IPRT1=3, TRAFLAG=0, verbose=False)
    simu.grid3d = simu.read_outputs('grid3d')
    grid = Grid(simu.grid3d)

    times, rain, demand = forcing_series(forcing, days, step_h)
    simu.update_ic(INDP=0, IPOND=0, pressure_head_ini=cfg.PSI_INI)
    simu.update_atmbc(HSPATM=0, IETO=1, time=times.tolist(), netValue=flux(grid.surface_x, rain, demand))
    for no_flow in (simu.update_nansfdirbc, simu.update_nansfneubc, simu.update_sfbc):
        no_flow(no_flow=True, time=times.tolist())
    simu.update_veg_map(veg, maxveg=int(veg.max()))
    simu.update_zone(np.ones((cfg.NY, cfg.NX)))
    simu.update_soil(PMIN=-1e35, SPP_map=cfg.SOIL, FP_map=feddes)
    simu.update_parm(TIMPRTi=times.tolist(), TMAX=float(times[-1]), IPRT1=2, VTKF=2,
                     DTMIN=cfg.DTMIN, DELTAT=1.0, DTMAX=cfg.DTMAX, TOLUNS=cfg.TOLUNS)
    return grid


class Grid:
    """Nodes of the CATHY grid seen as a section (x along the line, depth)."""

    def __init__(self, grid3d):
        self.nodes = np.asarray(grid3d['mesh3d_nodes'], float)
        self.tetra = np.asarray(grid3d['mesh_tetra'])[:, :4].astype(int) - 1
        n_surf = int(grid3d['nnod'])
        self.top = self.nodes[:, 2].max()
        self.surface_x = self.nodes[:n_surf, 0] - cfg.OFFSET
        self.x = np.unique((self.nodes[:, 0] - cfg.OFFSET).round(3))
        # every layer has the same number of nodes, from the surface down
        layer = np.arange(len(self.nodes)) // n_surf
        self.depth = np.array([self.top - self.nodes[layer == k, 2].mean() for k in range(layer.max() + 1)])
        self.depth -= self.depth[0]
        self._index = (layer, np.searchsorted(self.x, (self.nodes[:, 0] - cfg.OFFSET).round(3)))
        self._count = np.zeros((len(self.depth), len(self.x)))
        np.add.at(self._count, self._index, 1)

    def section(self, values):
        """Nodal values -> (n_depth, n_x) section, averaged across the line."""
        out = np.zeros_like(self._count)
        np.add.at(out, self._index, np.asarray(values, float))
        return out / self._count

    def plant_columns(self, plant):
        """Column indices of a plant (0 to 4), without its two edges, which are bare soil (see plant_map)."""
        return np.flatnonzero(np.abs(self.x - cfg.PLANT_X[plant]) < cfg.PLANT_WIDTH / 2 - 1e-6)
