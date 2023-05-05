
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Feb  7 19:16:01 2022

@author: ben
"""

import pyCATHY 
from pyCATHY.cathy_tools import CATHY
from pyCATHY.plotters import cathy_plots as pltCT
from pyCATHY.importers import cathy_outputs as out_CT
from pyCATHY.importers import cathy_inputs as in_CT

import os 
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms


import pickle

def simu_plots_ph(simu, time=[0],**kwargs):
   
    for t in time:
        pltCT.show_vtk(unit='pressure',
                          timeStep=t,
                          notebook=True, 
                          path=os.path.join(simu.workdir,simu.project_name + '/vtk/'),
                          savefig=True,
                          **kwargs)


def simu_plots_ph_TL(simu, time=[0],**kwargs):
      
    pltCT.show_vtk_TL(unit='pressure',
                      notebook=True, 
                      path=os.path.join(simu.workdir,simu.project_name + '/vtk/'),
                      savefig=True,show=False,
                      **kwargs)

def simu_plots_sw(simu, time=[0],**kwargs):
   
    for t in time:
            
        pltCT.show_vtk(unit='saturation',timeStep=t,
                          notebook=False, 
                          path=os.path.join(simu.workdir,simu.project_name + '/vtk/'),
                          savefig=True,
                          **kwargs)
        

def simu_plots_sw_TL(simu, time=[0],**kwargs):
      
    pltCT.show_vtk_TL(unit='saturation',
                      notebook=False, 
                      path=os.path.join(simu.workdir,simu.project_name + '/vtk/'),
                      savefig=True,show=False,
                      **kwargs)

    

id2plot = 0
noiseLevel = 10
freq = 1
sol_names = [
            'model_uni_root_ArchiePert0',
            'model_het_root_ArchiePert0',
            ]

# Solution results 
# ---------------------------------------------------------

path_2_sol = '/home/ben/Documents/GitHub/BenjMy/Feddes_DA_ERT/data/rhizo_models_paper/'
prj_name_sol = sol_names[id2plot] + '_f' + str(freq) +  '_noise'+ str(noiseLevel)

# model_het_root_ArchiePert0_f1_noise5

   # /home/ben/Documents/CATHY/pyCATHY/rhizo_models/ref_scenario_no_root_irr/
   
simu = CATHY(dirName=path_2_sol, prj_name=prj_name_sol, notebook=True) #
results = simu.load_pickle_backup(path_2_sol + prj_name_sol + '/' + prj_name_sol + '.pkl')
df_psi_sol = out_CT.read_psi(path_2_sol + prj_name_sol + '/output/psi')
df_sw_sol = out_CT.read_sw(path_2_sol + prj_name_sol + '/output/sw')
grid3d=in_CT.read_grid3d(path_2_sol + prj_name_sol)    

times = [0,25,71]
# times = [5,20]
simu_plots_ph(simu, time=times)
# simu_plots_ph_TL(simu,clim=[-10,0],x_units='days')


# simu_plots_sw(simu, time=times,clim=[0.25,0.35])
# simu_plots_sw_TL(simu, clim=[0.3,0.5],x_units='days')

# #%%  Hydrological model results

# try:
#     simu_plots(simu, ens_nb=[50], time=[5,50],clim=[0.3,0.5])
# except:
#     pass
    

