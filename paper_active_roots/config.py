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
NOISE_PCT = 5.0                                          # noise of the data and error given to the DA

# --- soil: loam, Carsel and Parrish (1988) ----------------------------------------------------------------
SOIL = {'PERMX': [2.9e-6], 'PERMY': [2.9e-6], 'PERMZ': [2.9e-6], 'ELSTOR': [1e-5], 'POROS': [0.43],
        'VGNCELL': [1.56], 'VGRMCCELL': [0.078], 'VGPSATCELL': [1 / 3.6]}
POROSITY = SOIL['POROS'][0]
PSI_INI = -1.0                                           # uniform initial pressure head

# --- water uptake (Feddes) --------------------------------------------------------------------------------
PCANA, PCREF, PCWLT, PZ, OMGC = -0.3, -5.0, -80.0, 1.0, 1.0

# --- Archie law: resistivity = rFluid * porosity^-m * saturation^-n ---------------------------------------
ARCHIE = {'rFluid_Archie': [5.0], 'a_Archie': [1.0], 'm_Archie': [2.0], 'n_Archie': [2.0],
          'pert_sigma_Archie': [0.0]}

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
PSI_BOUNDS = (-150.0, -0.01)                             # analysed heads are kept unsaturated

TOLERANCE = 0.05                                         # success: |estimate - truth| within one CATHY layer
