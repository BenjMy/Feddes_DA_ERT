"""Water states and root uptake of a filter run (enkf, pf, open), against the truth.

pyCATHY writes the state of every member at every forcing step to <name>_states.nc: the forecast (psi) and the
state after the update (analysis), equal when there is no survey. ES-MDA runs do not write this file.
"""
import json
import os

import numpy as np
import pandas as pd
import xarray as xr

import active_depth
import config as cfg
import line_model
import run_truth


def saturation(psi):
    """Water saturation of the soil in use from the pressure head (m), van Genuchten as in CATHY."""
    n, p_sat = cfg.SOIL['VGNCELL'][0], cfg.SOIL['VGPSATCELL'][0]
    residual = cfg.SOIL['VGRMCCELL'][0] / cfg.POROSITY
    suction = np.maximum(-np.asarray(psi, float), 0)
    return residual + (1 - residual) * (1 + (suction / p_sat) ** n) ** (1 / n - 1)


class FilterRun:
    """States, estimates and truth of one run, as sections (depth, x)."""

    def __init__(self, name):
        out = os.path.join(cfg.DATA, 'da', name)
        with open(os.path.join(out, 'run.json')) as f:
            self.info = json.load(f)
        cfg.use_soil(self.info.get('soil', 'loam'))       # for the truth, the retention curve and the figures
        self.params = pd.read_csv(os.path.join(out, 'params.csv'))
        self.step_h = self.info['stepH']
        self.truth, self.grid = run_truth.load(self.info['forcing'], self.info['days'], self.step_h)
        self.states = xr.open_dataset(os.path.join(cfg.DATA, 'projects', name, f'{name}_states.nc'))
        self.times, self.rain, self.demand = line_model.forcing_series(self.info['forcing'], self.info['days'],
                                                                       self.step_h)

    def step(self, day):
        return int(round(day * 24 / self.step_h))

    def members(self, step, after=True):
        """Pressure head of the members (member, depth, x) at a forcing step (1 = end of the first)."""
        x = self.states['analysis' if after else 'psi'].sel(cycle=step).values
        return np.array([self.grid.section(m) for m in x])

    def true(self, step):
        return self.grid.section(self.truth['psi'][step])

    def zroot(self, day):
        """ZROOT of the members (member, plant) in use during the day after survey `day`."""
        t = self.params[self.params['update'] == day].sort_values('member')
        return t[[f'ZROOT{i + 1}' for i in range(cfg.N_PLANTS)]].values

    def uptake(self, day):
        """Uptake during a day (% of volume, day 1 = first 24 h): truth (depth, x), members (member, depth, x)."""
        steps = [k for k in range(self.step(day - 1), self.step(day)) if self.demand[k] > 0]
        amount = [cfg.ET_PLANT * 1e-3 * self.demand[k] * self.step_h * 3600 for k in steps]

        def total(sections, zroot):
            q = np.zeros_like(sections[0])
            for i, z in enumerate(zroot):
                for j in self.grid.plant_columns(i):
                    q[:, j] = sum(100 * active_depth.uptake_profile(self.grid.depth, s[:, j], z, a)
                                  for s, a in zip(sections, amount))
            return q

        ens = np.array([self.members(k) for k in steps])  # (step, member, depth, x)
        z = self.zroot(day - 1)
        return (total([self.true(k) for k in steps], cfg.ZROOT_TRUE),
                np.array([total(ens[:, m], z[m]) for m in range(ens.shape[1])]))

    def series(self, x, depth):
        """Pressure head at a point: times (day), truth, and members (time, member) before and after each update.

        A survey time appears twice, with the forecast and then the updated state.
        """
        i, j = np.argmin(np.abs(self.grid.depth - depth)), np.argmin(np.abs(self.grid.x - x))
        layer, column = self.grid._index
        nodes = np.flatnonzero((layer == i) & (column == j))
        before = self.states['psi'].values[:, :, nodes].mean(-1)
        after = self.states['analysis'].values[:, :, nodes].mean(-1)
        t, member = [], []
        for c, updated in enumerate(self.states['is_analysis'].values):
            day = self.times[c + 1] / 86400
            t.append(day)
            member.append(before[c])
            if updated:
                t.append(day)
                member.append(after[c])
        return np.array(t), self.times / 86400, self.truth['psi'][:, nodes].mean(1), np.array(member)
