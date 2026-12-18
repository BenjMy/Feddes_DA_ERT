
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Feb  7 19:16:01 2022

@author: ben
"""

import os 
from pyCATHY.cathy_tools import CATHY
from results_io import load_results, assimilation_times, ert_data_err
from pyCATHY.plotters import cathy_plots as pltCT
from pyCATHY.importers import cathy_outputs as out_CT
import pyvista as pv
from prepare_rhizo_plot_paper import (
                                        nodes_of_interest,
                                        get_nodeofinterest,
                                    )
import matplotlib.pyplot as plt
#%%

sargs = dict(height=0.25, 
             width=0.05,
             vertical=True, 
             position_x=0.75, 
             position_y=0.05,
             title_font_size=15,
             label_font_size=15,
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
                          path=path,
                          savefig=False,
                          ax=plotter,
                          scalar_bar_args=sargs,
                          clim=[-25,-5],
                          legend=False,
                          **kwargs
                          )
        plotter.view_xz()
        plotter.show_bounds()
        cpos = plotter.show(screenshot= os.path.join(path, 
                                                     str(t) + 'pressure' + ".png")
                            )
        plotter.close()

def simu_plots_ph_TL(simu, time=[0],**kwargs):
      
    pltCT.show_vtk_TL(unit='pressure',
                      notebook=True, 
                      path=os.path.join(simu.workdir,simu.project_name + '/vtk/'),
                      savefig=True,show=False,
                      **kwargs)

def simu_plots_sw(simu, time=[0],**kwargs):
   
    for t in time:
            
        pltCT.show_vtk(unit='saturation',
                       timeStep=t,
                        notebook=False, 
                        path=os.path.join(simu.workdir,
                                            simu.project_name + '/vtk/'),
                        # savefig=True,
                        **kwargs
                          )
        

def simu_plots_sw_TL(simu, time=[0],**kwargs):
      
    pltCT.show_vtk_TL(unit='saturation',
                      notebook=False, 
                      path=os.path.join(simu.workdir,simu.project_name + '/vtk/'),
                      savefig=True,show=False,
                      **kwargs)

    
#%%
ref_model_id_2plot = 0
noiseLevel = 5
freq = 1
ArchiePert = 0

sol_names = [
            'model_uni_root_ArchiePert0_f1_noise5',
            'model_uni_root_ArchiePert0_f1_noise10',
            'model_uni_root_ArchiePert0.45_f1_noise5',
            'model_uni_root_withCompensation_ArchiePert0_f1_noise5',
            # 'model_het_root_ArchiePert0',

            ]

#%% Solution results 
# ---------------------------------------------------------

path_2_sol = '../data/rhizo_models_paper/'
prj_name_sol = sol_names[ref_model_id_2plot]

   
simu = CATHY(dirName=path_2_sol, 
             prj_name=prj_name_sol, 
             notebook=True
             ) 

results = load_results(simu, path_2_sol + prj_name_sol + '/' + prj_name_sol + '.pkl')
df_psi_sol = out_CT.read_psi(path_2_sol + prj_name_sol + '/output/psi')
df_sw_sol = out_CT.read_sw(path_2_sol + prj_name_sol + '/output/sw')
grid3d=simu.read_outputs('grid3d')    

times = [[0,10,25,40,55,71],[0,12,25]]
times = times[0]

# simu_plots_ph(simu, 
#               time=times
#               )

# import pyvista as pv

# pl = pv.Plotter()
# simu_plots_sw(simu, 
#               time=times,
#               # clim=[0.25,0.35],
#               ax=pl,
#               show_edges=True,
#               opacity=0.1,
#               color='green'
#               )
# pl.show()

#%%

# mesh2read = os.path.join(simu.workdir,
#                          simu.project_name,
#                          'vtk',
#                          simu.project_name + '.vtk',
#                          )
# meshpv = pv.read(mesh2read)
# pl = pv.Plotter()
# pl.add_mesh(meshpv,
#             show_edges=True,
#             opacity=0.3,
#             color='red',
#             # wireframe=True
#             )
# _ = pl.add_bounding_box(line_width=3, 
#                         color="black"
#                         )
# # Show axes with labels
# # pl.set_scale(yscale=1.6)


# pl.show_grid()
# pl.add_axes()

# pl.show_bounds(
#     # grid='back',
#     # location='origin',
#     # ticks='both',
#     n_xlabels=3,
#     n_ylabels=0,
#     n_zlabels=3,
#     fmt='%.2f',
#     xtitle='x [m]',
#     ytitle='y [m]',
#     ztitle='z [m]',
# )
# # pl.view_xy()

# # Manually set the y-axis ticks (first and last bounds)
# # y_ticks = [meshpv.bounds[2], meshpv.bounds[3]]
# # pl.y_ticks = y_ticks
# # pl.show_grid()
# pl.show()



    
#%%
nodes_of_interest()
nodes_selected = get_nodeofinterest(3)
simu.grid3d

grid3d = simu.read_outputs('grid3d')

for node in nodes_selected:
    closest_idx, closest = simu.find_nearest_node(node,
                                                  grid3d=grid3d
                                                  ) 

# closest_idx

df_psi_sol.loc[:,closest_idx].plot()
# df_sw_sol

