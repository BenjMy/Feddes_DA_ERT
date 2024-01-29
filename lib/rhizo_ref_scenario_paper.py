# -*- coding: utf-8 -*-
"""
Simulate reference scenario, given SPP parameters
3 days hydrogeological simulation within a rhizotron type medium.
Saturation water are transform to ER using Archie, and ER are used as initial values model for
the forward modelling of ERapp. 
The ERapp are used in the DA process (in another code) to show how ERT can help to infer Feddes parameters
Outputs: ER data (observations) for the true values of Feddes parameters
"""

# import pygimli as pg 
import pygimli as pg


import os
import numpy as np
import shutil
import pandas as pd
import matplotlib.pyplot as plt

from pyCATHY import cathy_tools 
from pyCATHY.importers import cathy_inputs as  in_CT
from pyCATHY.plotters import cathy_plots as  cplt

from pyCATHY import petro
from pyCATHY import meshtools as mt 
from pyCATHY.meshtools import CATHY_2_pg

import pyvista as pv
from pyCATHY.ERT import petro_Archie as Archie
from pyCATHY.ERT import simulate_ERT as simuERT
import pickle 

from prepare_ref_scenario_paper import (build_atmbc_input_ref_synthetic, 
                                        ERT_fwd_modelling_ref,
                                        update_inputs_ref_model
                                        )
import rhizo_tools

#%% Define reference model Feddes and Soil Hydraulic properties
# ----------------------------------------------------------------------------

df_feddes = petro.Feddes_litterature(crop='Corn')
# OMGC root water uptake compensation, if = 1 no compensation



# Use value from weil et al
# -------------------------
VGP_predict_CATHY_pastauthor = petro.past_authors(0) # Sand, silt, and clay

# Other ways to get soil information from lit.
# -------------------------------------------
# df_VGN_CP, _ , VGP_predict_CATHY_CP = petro.Carsel_Parrish_1988(soilTexture='S')
# df_VGN_CP, _ , VGP_predict_CATHY_CP = utils.Carsel_Parrish_1988(soilTexture='C')
# VGP_predict_CATHY_rosetta = utils.predict_unsat_soil_hydr_param(data=[[95,5,0]]) # Sand, silt, and clay
# VGP_predict_CATHY_pastauthor = utils.past_authors(3) # Sand, silt, and clay
# VGP_predict_CATHY_pastauthor = petro.past_authors(0) # Sand, silt, and clay

# Assign to HV soil properties
HV = VGP_predict_CATHY_pastauthor
# HV = VGP_predict_CATHY_CP

# add elastastic storage value
ELSTOR = 1e-3
ELSTOR2 = ELSTOR # only for heteregeneous soil

# Add Normal perturbation of Archie parameters in the solution
pert_sigma_Archie = 0 #0/0.45

# Frequency (every hour)
freq = 1
nb_of_days = 3

# ERT fwd modelling noise level
noise_level = 15

compensation_factor = 0.75
# %% Choose here the model to simulate 
# ------------------------------------
model_type = 0

models = {             
                          
             'model_uni_root': {'pmin':-1.0e20,'forcing':-5.5e-08, 'nb_of_days':nb_of_days, 'delta_t':3600*freq, 
                                                      'het_soil':False, 'het_root':False, 

                                                        'INDP':0, 'IPOND':0, 'WTPOSITION':'','pressure_head_ini':df_feddes['PCREF'],
                                                       
                                                        'PERMX':[HV['PERMX']],
                                                        'ELSTOR':[ELSTOR],'POROS':[HV['POROS']],
                                                        'VGNCELL':[HV['VGNCELL']],
                                                        'VGRMCCELL':[HV['VGRMCCELL']],
                                                        'VGPSATCELL':[HV['VGPSATCELL']],
                                                           
                                                       'PCANA':[df_feddes['PCANA']], 'PCREF':[df_feddes['PCREF']], 'PCWLT':[df_feddes['PCWLT']],
                                                       'ZROOT':[0.4], 'PZ':[1], 'OMGC':[1],
                                                       'rFluid_Archie':[1], 'a_Archie':[1.0], 'm_Archie':[2.0], 'n_Archie':[2.0], 'pert_sigma_Archie':[pert_sigma_Archie],
                                                       'noise_level_ERT':noise_level,
                                            },
             
             'model_uni_root_HighT': {'pmin':-1.0e20,'forcing':-5.5e-07, 'nb_of_days':nb_of_days, 'delta_t':3600*freq, 
                                                      'het_soil':False, 'het_root':False, 

                                                        'INDP':0, 'IPOND':0, 'WTPOSITION':'','pressure_head_ini':df_feddes['PCREF'],
                                                       
                                                        'PERMX':[HV['PERMX']],
                                                        'ELSTOR':[ELSTOR],'POROS':[HV['POROS']],
                                                        'VGNCELL':[HV['VGNCELL']],
                                                        'VGRMCCELL':[HV['VGRMCCELL']],
                                                        'VGPSATCELL':[HV['VGPSATCELL']],
                                                           
                                                       'PCANA':[df_feddes['PCANA']], 'PCREF':[df_feddes['PCREF']], 'PCWLT':[df_feddes['PCWLT']],
                                                       'ZROOT':[0.4], 'PZ':[1], 'OMGC':[1],
                                                       'rFluid_Archie':[1], 'a_Archie':[1.0], 'm_Archie':[2.0], 'n_Archie':[2.0], 'pert_sigma_Archie':[pert_sigma_Archie],
                                                       'noise_level_ERT':noise_level,
                                            },
                         
             
             'model_uni_root_withCompensation': {'pmin':-1.0e20,'forcing':-5.5e-07, 'nb_of_days':nb_of_days, 'delta_t':3600*freq, 
                                                      'het_soil':False, 'het_root':False, 

                                                        'INDP':0, 'IPOND':0, 'WTPOSITION':'','pressure_head_ini':df_feddes['PCREF'],
                                                       
                                                        'PERMX':[HV['PERMX']],
                                                        'ELSTOR':[ELSTOR],'POROS':[HV['POROS']],
                                                        'VGNCELL':[HV['VGNCELL']],
                                                        'VGRMCCELL':[HV['VGRMCCELL']],
                                                        'VGPSATCELL':[HV['VGPSATCELL']],
                                                           
                                                       'PCANA':[df_feddes['PCANA']], 'PCREF':[df_feddes['PCREF']], 'PCWLT':[df_feddes['PCWLT']],
                                                       'ZROOT':[0.4], 'PZ':[1], 'OMGC':[compensation_factor],
                                                       'rFluid_Archie':[1], 'a_Archie':[1.0], 'm_Archie':[2.0], 'n_Archie':[2.0], 'pert_sigma_Archie':[pert_sigma_Archie],
                                                       'noise_level_ERT':noise_level,
                                            },
             
             'model_het_root': {'pmin':-1.0e20,'forcing':-5.5e-08, 'nb_of_days':nb_of_days, 'delta_t':3600*freq, 
                                                'het_soil':False, 'het_root':True, 
                                                  'INDP':0, 'IPOND':0, 'WTPOSITION':'','pressure_head_ini':df_feddes['PCREF'],
                                                 
                                                  'PERMX':[HV['PERMX']],
                                                  'ELSTOR':[ELSTOR],'POROS':[HV['POROS']],
                                                  'VGNCELL':[HV['VGNCELL']],
                                                  'VGRMCCELL':[HV['VGRMCCELL']],
                                                  'VGPSATCELL':[HV['VGPSATCELL']],
                                                     
                                                 'PCANA':[df_feddes['PCANA']], 'PCREF':[df_feddes['PCREF']], 'PCWLT':[df_feddes['PCWLT']],
                                                 # 'ZROOT':[0.4], 
                                                 'ZROOT':[0.001,0.4],                                                
                                                 'PZ':[1], 'OMGC':[1],
                                                 'rFluid_Archie':[1], 'a_Archie':[1.0], 'm_Archie':[2.0], 'n_Archie':[2.0], 'pert_sigma_Archie':[pert_sigma_Archie],
                                                 'noise_level_ERT':noise_level,
                                                       },
             
             'model_uni_root_het_soil': {'pmin':-1.0e20,'forcing':-5.5e-08, 'nb_of_days':nb_of_days, 'delta_t':3600*freq, 
                                                'het_soil':True, 'het_root':True, 

                                                  'INDP':0, 'IPOND':0, 'WTPOSITION':'','pressure_head_ini':df_feddes['PCREF'],
                                                 
                                                            'PERMX':[HV['PERMX'],HV['PERMX']],
                                                            'ELSTOR':[ELSTOR,ELSTOR2],'POROS':[HV['POROS'],HV['POROS']],
                                                            'VGNCELL':[HV['VGNCELL'],HV['VGNCELL']],
                                                            'VGRMCCELL':[HV['VGRMCCELL'],HV['VGRMCCELL']],
                                                            'VGPSATCELL':[HV['VGPSATCELL'],HV['VGPSATCELL']],
                                                     
                                                 'PCANA':[df_feddes['PCANA']], 'PCREF':[df_feddes['PCREF']], 'PCWLT':[df_feddes['PCWLT']],
                                                 'ZROOT':[0.4], 'PZ':[1], 'OMGC':[1],
                                                 'rFluid_Archie':[1], 'a_Archie':[1.0], 'm_Archie':[2.0], 'n_Archie':[2.0], 'pert_sigma_Archie':[pert_sigma_Archie],
                                                 'noise_level_ERT':noise_level,
                                                       },
             
             }


path2prj ='../data/rhizo_models_paper'
name_old = list(models)[model_type]
name = name_old
name += '_ArchiePert' + str(pert_sigma_Archie)
name += '_f' + str(freq)
name += '_noise' + str(noise_level)
models[name] = models.pop(name_old)
sc = models[name]

print(name)

#%% Create CATHY object

simu = cathy_tools.CATHY(dirName=path2prj, prj_name=name, notebook=False) #

#%% Build the DEM
# -----------------------------------------------------------------------------
# xnb = 19 # 9
# ynb = 20  # 10
# dx = 0.05/2 # 0.05

# xnb = 21 # 9
# ynb = 10  # 10
# dx = 0.05/2 # 0.05
# dz = 0.025 # 0.05


ynb = 9 # 9
xnb = 10  # 10
dx = 0.05 # 0.05
# dz = 0.025 # 0.05

dem_synth=np.ones([xnb,ynb])*1e-3
dem_synth[-1,-1]=0.99e-3
# zb = np.arange(0,0.5,dz)

zb = np.linspace(0,0.5,15)


nstr=len(zb)
zr=list((np.ones(len(zb)))/(nstr))

veg_map = np.ones([xnb,ynb])
# simu.update_veg_map(indice_veg=veg_map,show=True)

# simu.update_dem_parameters()
simu.update_prepo_inputs(delta_x=dx,
                         delta_y=0.003, 
                         DEM=dem_synth,
                         # N=np.shape(dem_synth)[0],
                         # M=np.shape(dem_synth)[1],
                         # N_celle=np.shape(dem_synth)[0]*np.shape(dem_synth)[1],
                         nstr=nstr, zratio=zr,  base=max(zb),
                         dr=dx,
                         show=True
                         )

sc['dem_parameters'] = simu.dem_parameters
simu.update_veg_map(show=True)


#%% Run preprocessor and build the 3d grid
# -----------------------------------------------------------------------------
simu.run_preprocessor(verbose=True,KeepOutlet=True) #,show=True)
# Build the grid 3d with arbitrary values
simu.update_parm()
# simu.update_soil()
# simu.update_zone()
#%%
simu.run_processor(IPRT1=3,TRAFLAG=0,verbose=True)
# grid = in_CT.read_grid3d(name)
grid = simu.read_outputs('grid3d')

#%% build atmbc input ref synthetic
# -----------------------------------------------------------------------------
time_of_interest, values = build_atmbc_input_ref_synthetic(sc,sc['forcing'],name)

fig, ax = plt.subplots(1)
simu.update_atmbc(HSPATM=1,IETO=1,time=time_of_interest,
                netValue=values,
                show=True,x_units='hours',
                ax=ax) # just read new file and update parm and cathyH
fig.savefig('atmbc_'+ name + '.png')


#%% Update inputs
# -----------------------------------------------------------------------------
# Initial conditions
# The medium is saturated
# simu.update_ic(INDP=2,IPOND=0)
simu.update_ic(INDP=sc['INDP'],
               IPOND=sc['IPOND'],
               WTPOSITION=sc['WTPOSITION'],
               pressure_head_ini=sc['pressure_head_ini'])

#%%
# stop
# simu.soil
simu.update_soil()
sc = update_inputs_ref_model(simu,time_of_interest,sc,values,sc['pmin'])

#%% run processor
# -----------------------------------------------------------------------------
sc['DTMIN'] = 1e-2
sc['DELTAT'] = 10
sc['parm'] = simu.parm
sc['soil'] = simu.soil


simu.update_parm(IPRT1=2,
                 VTKF=2,
                 TIMPRTi=time_of_interest,
                 DTMIN=1e-4,
                 DTMAX=10,
                 DELTAT=1e-1,
                 )

#%%
# backup scenario parameters
with open(os.path.join(os.getcwd(), name, name + '.pkl'), 'wb') as f:
    pickle.dump(sc,f)
    
#%%

# with open(os.path.join(os.getcwd(), name, name + 'simuobj.pkl'), 'wb') as f:
#     pickle.dump(simu,f)
    
    
#%%
simu.run_processor(verbose=True,
                    IPRT1=2,
                    TRAFLAG=0,
                    ) 

#TMAX=simu_time_max
# cplt.COCumflowvol(workdir=simu.workdir,project_name=prj)


    
#%% Explore outputs
# -----------------------------------------------------------------------------
# for tt in range(len(time_of_interest)-2):
#     cplt.show_vtk(unit='pressure',timeStep=tt,notebook=False, path='./' + name + '/vtk/', savefig=True)

# for tt in range(len(time_of_interest)-2):
#     cplt.show_vtk(unit='saturation',timeStep=tt,notebook=False, path='./' + name + '/vtk/', 
#                   savefig=True)
# cplt.show_vtk_TL(unit='pressure', path='./' + name + '/vtk/',notebook=True,
#                 savefig=True,
#                 x_units='hours')
# cplt.show_vtk_TL(unit='saturation', path='./' + name + '/vtk/',notebook=False,
                # savefig=True,
                # x_units='hours',
                # # clim=[0.0,0.1]
                # )
    
#%% ERT
# -----------------------------------------------------------------------------
# ERT settings
# pathERT = '/home/ben/Documents/CATHY/pyCATHY/ERT_fwd_DA_sol_rhizo/'
sc['pathERT_results'] = os.path.join(simu.workdir, 'ERT_fwd_sol_rhizo')
pathERT_results = sc['pathERT_results']
# path_inputs_rhizo = '/home/ben/Documents/CATHY/pyCATHY/inputs_rhizo/'
# path_inputs_rhizo = '/home/ben/Documents/GitHub/BenjMy/Feddes_DA_ERT/inputs_rhizo/'
path_inputs_rhizo = '/run/media/z0272571a/LVM_16Tb/Ben/Feddes_DA_ERT/inputs_rhizo/'

# /home/ben/Documents/GitHub/BenjMy/Feddes_DA_ERT/inputs_rhizo/mesh/

# meshERT = path_inputs_rhizo + 'mesh/mesh_rhizo_resipy.msh'
# # BaseRhizo_Vrte
meshERT_pg = path_inputs_rhizo + 'mesh/BaseRhizo.msh'
sequenceERT = path_inputs_rhizo +  'sequences/ERT72.csv'
sequenceERT_pg = path_inputs_rhizo +  'sequences/SequenceERT_Rhizo_71Elecs.shm'
# elecs= np.genfromtxt(path_inputs_rhizo + 'mesh/elecsXYZ.csv', delimiter=",",skip_header=1)

meshERT = path_inputs_rhizo + 'mesh/BaseRhizo.vtk'


# simu.atmbc
sc['forward_mesh_vtk_file']=meshERT


    # sc['data_type']
ERT_meta    = {
        'data_type': '$ERT$', # units
        'units': '$\Ohm$', # units transfer_resistances
        'forward_mesh_vtk_file': meshERT, # units transfer_resistances
        'sequenceERT': sequenceERT, # units transfer_resistances
        'instrument': 'Syscal', # units transfer_resistances
        'data_format': 'pygimli', # units transfer_resistances
    }
    
        
# simu_DA.create_mesh_vtk()
in_nodes_mod, in_nodes_mod_m = rhizo_tools.adjust_mesh_positionning(simu,
                                                        mesh_OUT=ERT_meta['forward_mesh_vtk_file'],
                                                        )
sc['mesh_nodes_modif']=in_nodes_mod_m
    
sc.update(ERT_meta)

ERT_fwd_modelling_ref(simu,sc,
                          time_of_interest,
                          path_inputs_rhizo,
                          pathERT_results,
                          sequenceERT_pg,
                          meshERT_pg,
                          sequenceERT,
                          metaERT=ERT_meta,
                          )
