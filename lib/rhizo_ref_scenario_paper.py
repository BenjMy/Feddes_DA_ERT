# -*- coding: utf-8 -*-
"""
Simulate reference scenario, given SPP parameters
3 days hydrogeological simulation within a rhizotron type medium.
Saturation water are transform to ER using Archie, and ER are used as initial values model for
the forward modelling of ERapp. 
The ERapp are used in the DA process (in another code) to show how ERT can help to infer Feddes parameters
Outputs: ER data (observations) for the true values of Feddes parameters
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from pyCATHY import cathy_tools 
from pyCATHY import petro
import pickle 
import rhizo_tools

from prepare_ref_scenario_paper import (build_atmbc_input_ref_synthetic, build_atmbc_realistic, FORCINGS,
                                        ERT_fwd_modelling_ref,
                                        update_inputs_ref_model
                                        )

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
# pert_sigma_Archie = 0.45 #0/0.45
pert_sigma_Archie = 0 #0/0.45

# Frequency (every hour)
freq = 1
nb_of_days = 3

# ERT fwd modelling noise level
noise_level = 5

compensation_factor = 0.75
# compensation_factor = 1

# %% Choose here the model to simulate 
# ------------------------------------
model_type = 0

models = {             
                          
             'model_uni_root': {'pmin':-1.0e20,
                                'forcing':-5.5e-08, 
                                'nb_of_days':nb_of_days, 
                                'delta_t':3600*freq,
                                'het_soil':False, 
                                'het_root':False,
                                'INDP':0, 
                                'IPOND':0, 
                                'WTPOSITION':'',
                                'pressure_head_ini':df_feddes['PCREF'], 

                                # Soil parameters 
                                # ---------------------------------------------
                                'PERMX':[HV['PERMX']],
                                'ELSTOR':[ELSTOR],'POROS':[HV['POROS']],
                                'VGNCELL':[HV['VGNCELL']],
                                'VGRMCCELL':[HV['VGRMCCELL']],
                                'VGPSATCELL':[HV['VGPSATCELL']],

                                # Feddes parameters 
                                # ---------------------------------------------
                                'PCANA':[df_feddes['PCANA']], 
                                'PCREF':[df_feddes['PCREF']], 
                                'PCWLT':[df_feddes['PCWLT']],
                                'ZROOT':[0.4], 
                                'PZ':[1], 
                                'OMGC':[1],
                                
                                # Archie parameters 
                                # ---------------------------------------------
                                'rFluid_Archie':[1], 
                                'a_Archie':[1.0], 
                                'm_Archie':[2.0], 
                                'n_Archie':[2.0], 
                                'pert_sigma_Archie':[pert_sigma_Archie],
                                'noise_level_ERT':noise_level,
                            },
             
             
             'model_uni_root_withCompensation': {
                 
                                                 'pmin':-1.0e20,
                                                 'forcing':-5.5e-07, 
                                                 'nb_of_days':nb_of_days, 
                                                 'delta_t':3600*freq, 
                                                 'het_soil':False, 
                                                 'het_root':False, 

                                                 'INDP':0, 
                                                 'IPOND':0, 
                                                 'WTPOSITION':'',
                                                 'pressure_head_ini':df_feddes['PCREF'],
                                                 
                                # Soil parameters 
                                # ---------------------------------------------    
                                                 'PERMX':[HV['PERMX']],
                                                 'ELSTOR':[ELSTOR],'POROS':[HV['POROS']],
                                                 'VGNCELL':[HV['VGNCELL']],
                                                 'VGRMCCELL':[HV['VGRMCCELL']],
                                                 'VGPSATCELL':[HV['VGPSATCELL']],
                                # Feddes parameters 
                                # ---------------------------------------------
                                                 'PCANA':[df_feddes['PCANA']],
                                                 'PCREF':[df_feddes['PCREF']],
                                                 'PCWLT':[df_feddes['PCWLT']],
                                                 'ZROOT':[0.4], 
                                                 'PZ':[1], 
                                                 'OMGC':[compensation_factor],
                                # Archie parameters 
                                # ---------------------------------------------
                                                 'rFluid_Archie':[1], 
                                                 'a_Archie':[1.0],
                                                 'm_Archie':[2.0], 
                                                 'n_Archie':[2.0], 
                                                 'pert_sigma_Archie':[pert_sigma_Archie],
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


# command line (optional): -model <name in models> -forcing paper|F1|F2
import argparse
_p = argparse.ArgumentParser()
_p.add_argument('-model', default=list(models)[model_type])
_p.add_argument('-forcing', default='paper', choices=['paper'] + list(FORCINGS))
_cli, _ = _p.parse_known_args()

path2prj ='../data/rhizo_models_paper'
name_old = _cli.model
name = name_old
name += '_ArchiePert' + str(pert_sigma_Archie)
name += '_f' + str(freq)
name += '_noise' + str(noise_level)
if _cli.forcing != 'paper':
    # realistic forcing (prepare_ref_scenario_paper.FORCINGS); the name ends in the forcing key
    models[name_old].update(FORCINGS[_cli.forcing], forcing_key=_cli.forcing, delta_t=3600 * freq)
    name += '_' + _cli.forcing
models[name] = models.pop(name_old)
sc = models[name]

print(name)

#%% Create CATHY object

simu = cathy_tools.CATHY(dirName=path2prj, 
                         prj_name=name, 
                         notebook=False
                         ) #

#%% Build the DEM
# -----------------------------------------------------------------------------
ynb = 9
xnb = 10  
dx = 0.05 

dem_synth=np.ones([xnb,ynb])*1e-3
dem_synth[-1,-1]=0.99e-3
zb = np.linspace(0,0.5,15)


nstr=len(zb)
zr=list((np.ones(len(zb)))/(nstr))

veg_map = np.ones([xnb,ynb])
simu.update_prepo_inputs(delta_x=dx,
                         delta_y=0.003, 
                         DEM=dem_synth,
                         nstr=nstr, 
                         zratio=zr,  
                         base=max(zb),
                         dr=dx,
                         show=True
                         )

sc['dem_parameters'] = simu.dem_parameters
simu.update_veg_map(show=True)


#%% Run preprocessor and build the 3d grid
# -----------------------------------------------------------------------------
simu.run_preprocessor(verbose=True,KeepOutlet=True) 
simu.update_parm()
simu.run_processor(IPRT1=3,TRAFLAG=0,verbose=True)
grid = simu.read_outputs('grid3d')

#%% build atmbc input ref synthetic
# -----------------------------------------------------------------------------
if sc.get('forcing_key'):
    time_of_interest, values = build_atmbc_realistic(sc['nb_of_days'], sc['delta_t'], sc['et_mm_day'],
                                                     sc['dose_mm'], sc['dose_every_days'])
else:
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
simu.update_ic(INDP=sc['INDP'],
               IPOND=sc['IPOND'],
               WTPOSITION=sc['WTPOSITION'],
               pressure_head_ini=sc['pressure_head_ini'])

simu.update_soil(PMIN=-1e35)
sc = update_inputs_ref_model(simu,
                             time_of_interest,
                             sc,
                             values,
                             sc['pmin']
                             )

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

#%% backup scenario parameters
with open(os.path.join(os.getcwd(), name, name + '.pkl'), 'wb') as f:
    pickle.dump(sc,f)
    
#%% Run hydrological model
simu.run_processor(verbose=True,
                    IPRT1=2,
                    TRAFLAG=0,
                    ) 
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
sc['pathERT_results'] = os.path.join(simu.workdir, 'ERT_fwd_sol_rhizo')
pathERT_results = sc['pathERT_results']
path_inputs_rhizo = '../../inputs_rhizo/'
meshERT_pg = path_inputs_rhizo + 'mesh/BaseRhizo_light.msh'
sequenceERT = path_inputs_rhizo +  'sequences/ERT72.csv'
sequenceERT_pg = path_inputs_rhizo +  'sequences/SequenceERT_Rhizo_71Elecs.shm'
meshERT = path_inputs_rhizo + 'mesh/BaseRhizo_light.vtk'
sc['forward_mesh_vtk_file']=meshERT

ERT_meta    = {
        'data_type': '$ERT$', # units
        'units': '$\Ohm$', # units transfer_resistances
        'forward_mesh_vtk_file': meshERT, # units transfer_resistances
        'sequenceERT': sequenceERT, # units transfer_resistances
        'instrument': 'Syscal', # units transfer_resistances
        'data_format': 'pygimli', # units transfer_resistances
    }
    

#%%
in_nodes_mod, in_nodes_mod_m = rhizo_tools.adjust_mesh_positionning(simu,
                                                        mesh_OUT=ERT_meta['forward_mesh_vtk_file'],
                                                        )
sc['mesh_nodes_modif']=in_nodes_mod_m
sc.update(ERT_meta)

#%%
# import pygimli as pg
# meshERT_pg = path_inputs_rhizo + 'mesh/BaseRhizo_light.msh'
# # mespgtosave = pg.load(meshERT_pg)
# # mespgtosave.exportVTK('testtt.vtk')
# # meshERT = path_inputs_rhizo + 'mesh/BaseRhizo.vtk'
# # meshERT = path_inputs_rhizo + 'mesh/test.vtk'

# pg.load(meshERT)
# pg.load(meshERT)

#%% ERT fwd modelling
ERT_fwd_modelling_ref(simu,sc,
                          time_of_interest,
                          path_inputs_rhizo,
                          pathERT_results,
                          sequenceERT_pg,
                          meshERT_pg,
                          sequenceERT,
                          metaERT=ERT_meta,
                          )
