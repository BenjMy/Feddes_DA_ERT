"""ERT on the line: survey, forward mesh, CATHY to pyGIMLi mapping, apparent and inverted conductivity."""
import copy
import os

import numpy as np
import pygimli as pg
import pygimli.meshtools as mt
import pyvista as pv
from pygimli.physics import ert

import config as cfg
from pyCATHY import meshtools as cathy_mesh
from pyCATHY.ERT import simulate_ERT
from pyCATHY.ERT.petro_Archie import Archie_rho_DA


def survey():
    """Dipole-dipole survey of the line, without the quadrupoles whose geometric factor is too large."""
    x = np.arange(cfg.N_ELEC) * cfg.ELEC_SPACING
    s = ert.createData(elecs=x, schemeName='dd')
    s['k'] = ert.createGeometricFactors(s)
    s.remove(np.abs(np.array(s['k'])) > cfg.K_MAX)
    return s


def quadrupole_centres(scheme):
    """x of the centre of the four electrodes of every quadrupole."""
    x = np.array([p[0] for p in scheme.sensorPositions()])
    return np.mean([x[np.array(scheme[k], int)] for k in 'abmn'], axis=0)


def line_mesh(scheme, cell, dx):
    """2D triangle mesh: refined at the electrodes, 2 m deep, far boundary three line lengths away."""
    plc = mt.createParaMeshPLC(scheme, quality=33, paraMaxCellSize=cell, paraDepth=cfg.BASE, boundary=3, paraDX=dx)
    return mt.createMesh(plc, quality=33)


class LineERT:
    """Files and node mapping of the forward model, written once in `folder`.

    pyCATHY needs the same mesh twice: .bms (pyGIMLi, keeps the boundary markers) and .vtk (pyvista, for the
    interpolation of the CATHY states).
    """

    def __init__(self, folder, grid):
        os.makedirs(folder, exist_ok=True)
        base = os.path.join(os.path.abspath(folder), 'line')
        self.sequence, self.bms, self.vtk = base + '.shm', base + '.bms', base + '.vtk'
        scheme = survey()
        scheme.save(self.sequence)
        mesh = line_mesh(scheme, cfg.FWD_CELL, 0.25)
        mesh.save(self.bms)
        mesh.exportVTK(self.vtk)
        self.grid = grid
        self.archie = cfg.ARCHIE                          # of the simulated surveys (run_truth.twin)
        # forward mesh nodes (x along the line, y up) in the CATHY frame; the shift keeps the surface nodes inside
        p = np.array(pv.read(self.vtk).points)
        y_mid = grid.nodes[:, 1].mean()
        self.nodes_in_cathy = np.c_[p[:, 0] + cfg.OFFSET, np.full(len(p), y_mid), p[:, 1] + grid.top - 1e-7]

    def without(self, electrodes, folder):
        """(line, kept): the same line without the quadrupoles that use these electrodes, and which were kept."""
        scheme = self.scheme
        kept = ~np.any([np.isin(np.array(scheme[c], int), electrodes) for c in 'abmn'], axis=0)
        line = copy.copy(self)
        line.sequence = os.path.join(os.path.abspath(folder), 'line_bad_electrodes.shm')
        scheme.remove(~kept)
        scheme.save(line.sequence)
        return line, kept

    @property
    def scheme(self):
        return pg.DataContainerERT(self.sequence)         # read back: pyGIMLi objects cannot go to a worker

    def meta(self):
        """Description of the forward model for the pyCATHY observations."""
        return {'data_type': '$ERT$', 'units': r'$\Omega.m$', 'data_format': 'pygimli', 'data_err_unit': 'percent',
                'forward_mesh_vtk_file': self.vtk, 'sequenceERT': self.sequence,
                'mesh_nodes_modif': self.nodes_in_cathy}

    def resistivity(self, saturation):
        """Nodal saturation of CATHY -> resistivity of the forward mesh cells (Archie, then interpolation)."""
        n = len(self.grid.nodes)
        rho = Archie_rho_DA(sat=[np.asarray(saturation, float)], porosity=[np.full(n, cfg.POROSITY)], **self.archie)
        cells = np.c_[np.full(len(self.grid.tetra), 4), self.grid.tetra].ravel()
        mesh = pv.UnstructuredGrid(cells, np.full(len(self.grid.tetra), pv.CellType.TETRA), self.grid.nodes)
        mesh.point_data['rho'] = rho
        return cathy_mesh.trace_mesh(mesh, pv.read(self.vtk), 'rho', in_nodes_mod=self.nodes_in_cathy)[0]

    def simulate(self, saturation):
        """Noise-free apparent resistivity of the survey for a CATHY saturation."""
        data = simulate_ERT.create_ERT_survey_pg(os.path.dirname(self.vtk), sequence=self.sequence, mesh=self.bms,
                                                 res0=self.resistivity(saturation), fwdNoiseLevel=0)
        return np.array(data['rhoa'])

    def data(self, rhoa, percent=cfg.NOISE_PCT):
        """pyGIMLi data container holding apparent resistivities."""
        d = pg.DataContainerERT(self.scheme)
        d['rhoa'] = np.asarray(rhoa, float)
        d['r'] = d['rhoa'] / d['k']
        d['err'] = np.full(d.size(), percent / 100)
        d['valid'] = np.ones(d.size())
        return d


def add_noise(rhoa, seed, time, percent=cfg.NOISE_PCT, persistent=0.0):
    """Relative Gaussian noise; the same seed and survey time always give the same noise.

    persistent: share of the noise variance that is the same in every survey, quadrupole by quadrupole. It is
    also the correlation of the errors of two surveys.
    """
    noise = np.random.default_rng([int(seed), int(time)]).standard_normal(len(rhoa))
    if persistent:
        fixed = np.random.default_rng([int(seed), 0]).standard_normal(len(rhoa))    # there is no survey at t = 0
        noise = np.sqrt(persistent) * fixed + np.sqrt(1 - persistent) * noise
    return np.asarray(rhoa) * (1 + percent / 100 * noise)


def invert(data, lam=10):
    """Smooth pyGIMLi inversion. Returns the node coordinates (x, depth), triangles, EC (mS/m) and chi2."""
    mgr = ert.ERTManager(data, verbose=False)
    model = mgr.invert(data, mesh=line_mesh(data, cfg.INV_CELL, 0.4), lam=lam, verbose=False)
    para = mgr.paraDomain
    nodes = np.array([[n.pos()[0], -n.pos()[1]] for n in para.nodes()])
    tri = np.array([[n.id() for n in c.nodes()] for c in para.cells()])
    return {'nodes': nodes, 'tri': tri, 'ec': 1000 / np.array(mgr.paraModel(model)), 'chi2': float(mgr.inv.chi2())}
