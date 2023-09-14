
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

import pyvista as pv

import pickle


sargs = dict(height=0.25, 
             width=0.05,
             vertical=True, 
             position_x=0.75, 
             position_y=0.05,
             title_font_size=15,
             label_font_size=15,
             # title=att_str
             )
            
def simu_plots_ph(simu, time=[0],**kwargs):
   
    path= os.path.join(simu.workdir,simu.project_name + '/vtk/')
    for t in time:
        
        offscreen = True
        plotter = pv.Plotter(
            notebook=False,
            off_screen=offscreen,
        )
        pltCT.show_vtk(unit='pressure',
                          timeStep=t,
                          # notebook=False, 
                          path=path,
                          savefig=False,
                          ax=plotter,
                          scalar_bar_args=sargs,
                          clim=[-25,-5],
                          legend=False,
                          **kwargs
                          )
        plotter.view_xz()
        # ax.save_graphic(
        #     os.path.join(path, filename + unit + ".svg"),
        #     title="",
        #     raster=True,
        #     painter=True,
        # )
        plotter.show_bounds()
        # print("figure saved" + os.path.join(path, filename + ".svg"))
        cpos = plotter.show(screenshot= os.path.join(path, str(t) + 'pressure' + ".png"))
        # print("figure saved" + os.path.join(path, filename + unit + ".png"))
        plotter.close()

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

    

ref_model_id_2plot = 0
noiseLevel = 5
freq = 1
ArchiePert = 0

sol_names = [
            'model_uni_root_ArchiePert0',
            'model_het_root_ArchiePert0',
            ]

# Solution results 
# ---------------------------------------------------------

path_2_sol = '/home/ben/Documents/GitHub/BenjMy/Feddes_DA_ERT/data/rhizo_models_paper/'
prj_name_sol = sol_names[ref_model_id_2plot] + '_f' + str(freq) +  '_noise'+ str(noiseLevel)

# model_het_root_ArchiePert0_f1_noise5

   # /home/ben/Documents/CATHY/pyCATHY/rhizo_models/ref_scenario_no_root_irr/
   
simu = CATHY(dirName=path_2_sol, prj_name=prj_name_sol, notebook=True) #


# pickle2read = path_2_sol + prj_name_sol + '/' + prj_name_sol + '.pkl'

# # with open(pickle2read, 'rb') as f:
# #     # x = pickle.load(f)

# import pandas as pd
# #     df = pd.read_pickle(f)

# all_names = [
#     "meta_DA",
#     "dict_parm_pert",
#     "df_DA",
#     "dict_obs",
#     "df_performance",
#     "Archie",
# ]
# backup_list = []
# names =[ ]
# with open(pickle2read, "rb") as f:
#     # while True:
#         # print(all_names[i])
#         # print(i)
#         for i in range(len(all_names)):
#             try:
#                 print(i)
#                 df = pd.read_pickle(f)
#                 backup_list.append(df)
#                 # backup_list.append(pickle.load(f))
#                 names.append(all_names[i])
#                 # i += 1
#             except:
#                 pass
# f.close()
        
        
results = simu.load_pickle_backup(path_2_sol + prj_name_sol + '/' + prj_name_sol + '.pkl')
df_psi_sol = out_CT.read_psi(path_2_sol + prj_name_sol + '/output/psi')
df_sw_sol = out_CT.read_sw(path_2_sol + prj_name_sol + '/output/sw')
# grid3d=in_CT.read_grid3d(path_2_sol + prj_name_sol)    
grid3d=simu.read_outputs('grid3d')    

times = [[0,10,25,40,55,71],[0,12,25]]
times = times[0]
# times = [5,20]

simu_plots_ph(simu, time=times)
# simu_plots_ph_TL(simu,clim=[-10,0],x_units='days')


# time = simu.parm['time'].unique()
# shift=1
# ax.plot(time, solution[shift:len(time)+shift,nodes_of_interest],
#          color='red',
#          label='solution')

        

simu_plots_sw(simu, time=times,clim=[0.25,0.35])
# simu_plots_sw_TL(simu, clim=[0.3,0.5],x_units='days')

# #%%  Hydrological model results

# try:
#     simu_plots(simu, ens_nb=[50], time=[5,50],clim=[0.3,0.5])
# except:
#     pass
    

