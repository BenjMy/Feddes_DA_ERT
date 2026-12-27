"""Settings of the virtual 2D ERT line with five plants (paper on active root depth).

Everything the other files share is here: geometry, soil, Archie law, forcing, prior and output folders.
Lengths in m, times in s unless the name says otherwise. x is the distance along the ERT line (0 = first
electrode); the CATHY grid starts OFFSET m before it.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), 'data', 'paper_active_roots')   # git-ignored
FIGURES = os.path.join(HERE, 'figures')

# --- plants -----------------------------------------------------------------------------------------------
PLANT_X = np.array([1.7, 3.2, 4.7, 6.2, 7.7])            # centres
PLANT_WIDTH = 1.0
ZROOT_TRUE = np.array([0.35, 0.70, 0.20, 0.90, 0.50])    # shuffled: the position does not give the depth away
ZROOT_BARE = 0.05                                        # bare soil: evaporation from the top layers only
N_PLANTS = len(PLANT_X)
N_BARE = N_PLANTS                                        # bare-soil vegetation classes, see line_model.plant_map

# --- CATHY grid -------------------------------------------------------------------------------------------
OFFSET = 0.30
DX = 0.10                                                # half the electrode spacing
NX, NY = 100, 1                                          # one cell across the line: a 2D problem
LAYER_EDGES = np.r_[np.arange(0, 0.10, 0.025), np.arange(0.10, 1.0, 0.05), np.arange(1.0, 2.01, 0.20)]
BASE = 2.0

# --- ERT line and forward mesh ----------------------------------------------------------------------------
N_ELEC = 48
ELEC_SPACING = 0.20
K_MAX = 400.0                                            # quadrupoles with a larger |k| (m) are not measured
FWD_CELL = 0.006                                         # largest triangle area (m2): median side about 0.06 m
INV_CELL = 0.02
NOISE_PCT = 5.0                                          # default noise of the data and error given to the DA

# --- soil -------------------------------------------------------------------------------------------------
# class means of Carsel and Parrish (1988), doi 10.1029/WR024i005p00755: porosity, residual water content,
# van Genuchten alpha (1/m) and n, saturated conductivity Ks (cm/h)
SOILS = {
    'sandy_loam': (0.41, 0.065, 7.5, 1.89, 4.42),
    'loam': (0.43, 0.078, 3.6, 1.56, 1.04),
    'silt_loam': (0.45, 0.067, 2.0, 1.41, 0.45),
    'clay_loam': (0.41, 0.095, 1.9, 1.31, 0.26),
}


def use_soil(name):
    """Make `name` the soil of every CATHY run and Archie conversion of this process (default: loam)."""
    global SOIL_NAME, SOIL, POROSITY, TOLUNS
    POROSITY, residual, alpha, n, ks = SOILS[name]
    ks = float(f'{ks * 1e-2 / 3600:.2g}')                 # m/s, two digits as in the source
    SOIL_NAME = name
    SOIL = {'PERMX': [ks], 'PERMY': [ks], 'PERMZ': [ks], 'ELSTOR': [1e-5], 'POROS': [POROSITY],
            'VGNCELL': [n], 'VGRMCCELL': [residual], 'VGPSATCELL': [1 / alpha]}
    # convergence tolerance of CATHY (m): with 1e-4 (its default) the rain on the clay loam does not converge
    TOLUNS = 1e-3 if name == 'clay_loam' else 1e-4


use_soil('loam')
PSI_INI = -1.0                                           # uniform initial pressure head

# --- harder twin: the truth differs from the model of the members (run_da.py -twin hard) -----------------
# hydraulic properties of the true soil, relative to the soil of the members
TRUE_SOIL_FACTORS = {'PERMX': 2.0, 'PERMY': 2.0, 'PERMZ': 2.0, 'VGNCELL': 0.96, 'VGPSATCELL': 0.8}
# true initial head: PSI_INI plus an uneven part with this standard deviation and correlation lengths (m)
UNEVEN_PSI_SD, UNEVEN_PSI_X, UNEVEN_PSI_Z = 0.30, 1.0, 0.30
UNEVEN_PSI_MAX = -0.1                                    # the uneven head stays unsaturated (m)
# what differs in the truth, by twin
TWINS = {'easy': (), 'hard': ('soil', 'water'), 'soil': ('soil',), 'water': ('water',), 'archie': ('archie',),
         'field': ('water', 'archie')}

# --- water uptake (Feddes) --------------------------------------------------------------------------------
PCANA, PCREF, PCWLT, PZ, OMGC = -0.3, -5.0, -80.0, 1.0, 1.0

# --- Archie law: resistivity = rFluid * porosity^-m * saturation^-n ---------------------------------------
ARCHIE = {'rFluid_Archie': [5.0], 'a_Archie': [1.0], 'm_Archie': [2.0], 'n_Archie': [2.0],
          'pert_sigma_Archie': [0.0]}

# Archie law of the truth in the twin 'archie' (the members keep ARCHIE)
TRUE_ARCHIE = dict(ARCHIE, rFluid_Archie=[5.5], n_Archie=[1.8])

# --- forcing ----------------------------------------------------------------------------------------------
ET_PLANT, ET_BARE = 5.0, 1.0                             # mm/day
DAY_START, DAY_END = 6, 20                               # half-sine demand between these hours
RAIN_HOURS = 6
FORCINGS = {                                             # rain dose (mm), days between two rains
    'weekly': (20.0, 7),
    'single': (20.0, None),                              # one rain on day 0, then a dry-down
    'frequent': (20.0 * 2 / 7, 2),                       # the same water as 'weekly', every two days
}
DTMAX = 600.0                                            # CATHY prints up to one time step late
DTMIN = 1e-2

# --- prior of the assimilation ----------------------------------------------------------------------------
PRIOR_ZROOT = (0.50, 0.20)                               # the same for the five plants
ZROOT_BOUNDS = {'min': 0.05, 'max': 1.50}
PRIOR_PSI = (PSI_INI, 0.20)
# soil parameters estimated with run_da.py -fit soil: {our name: (pyCATHY name, CATHY column, prior sd, bounds)}
# one value for the whole soil, centred on SOIL; sd of ln for Ks and psi_s (1 / alpha), of the value for n
SOIL_PRIOR = {'Ks': ('Ks', 'PERMX', 0.7, None), 'n': ('n_VG', 'VGNCELL', 0.10, (1.15, 2.20)),
              'psi_s': ('SATCELL_VG', 'VGPSATCELL', 0.3, None)}
# Archie parameters estimated with -fit archie, as SOIL_PRIOR: {name in pyCATHY: (prior sd, bounds)}, centred on ARCHIE.
# m only appears in a product with rFluid when the porosity is uniform, so it cannot be estimated as well
ARCHIE_PRIOR = {'rFluid_Archie': (0.75, (1.0, 20.0)), 'n_Archie': (0.20, (1.3, 3.0))}
# run_da.py -start uneven: share of the variance of the uneven head kept by the patterns given to the members
START_VARIANCE = 0.95
PSI_BOUNDS = (-150.0, -0.01)                             # analysed heads are kept unsaturated

TOLERANCE = 0.05                                         # success: |estimate - truth| within one CATHY layer
