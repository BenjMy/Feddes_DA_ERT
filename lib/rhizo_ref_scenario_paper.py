# -*- coding: utf-8 -*-
"""
Simulate reference scenario
Outputs: ER data (observations) for the true values of Feddes parameters
"""

import os
import numpy as np
import shutil
import pandas as pd
import matplotlib.pyplot as plt

from pyCATHY import cathy_tools 
from pyCATHY.importers import cathy_inputs as  in_CT
from pyCATHY import petro
from pyCATHY import meshtools as mt 
from pyCATHY.meshtools import CATHY_2_pg

import pyvista as pv
from pyCATHY.ERT import petro_Archie as Archie
from pyCATHY.ERT import simulate_ERT as simuERT
import pickle 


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
pert_sigma_Archie = 0 #0.45

# Frequency (every hour)
freq = 1
nb_of_days = 3

# ERT fwd modelling noise level
noise_level = 5


# %% Choose here the model to simulate 
# ------------------------------------
model_type = 1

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


path2prj ='rhizo_models_paper'
name_old = list(models)[model_type]
name = name_old
name += '_ArchiePert' + str(pert_sigma_Archie)
name += '_f' + str(freq)
name += '_noise' + str(noise_level)
models[name] = models.pop(name_old)
sc = models[name]


#%% Generate pressure head data

import numpy as np 

pmin = sc['pmin']
rFluid_Archie = sc['rFluid_Archie']
# os.getcwd()

"""We initiate a CATHY object; if the the CATHY src files are not included within the 'path2prj', they are automatically fetched from the gitbucket (providing the notebook is initiate locally with an internet connection)"""

forcing = sc['forcing']
nb_of_days = sc['nb_of_days']
delta_t = sc['delta_t']
simu = cathy_tools.CATHY(dirName=path2prj, prj_name=name, notebook=False) #


"""## Rhizotron DEM

### Build the grid 3d with arbitrary values
"""

dem_synth=np.ones([9,10])*1e-3
dem_synth[-1,-1]=0.99e-3
zb = np.arange(0,0.5+0.1,0.05)
nstr=len(zb)-1
zr=list((np.ones(len(zb)))/(nstr))

simu.update_prepo_inputs(delta_x=0.05,delta_y=0.003, DEM=dem_synth,
                          N=np.shape(dem_synth)[1],
                          M=np.shape(dem_synth)[0],
                          N_celle=np.shape(dem_synth)[0]*np.shape(dem_synth)[1],
                          nstr=nstr, zratio=zr,  base=max(zb),dr=0.05,
                          show=True)

"""### Run preprocessor"""

simu.workdir

simu.run_preprocessor(verbose=True,KeepOutlet=True) #,show=True)

"""Build the grid 3d with arbitrary values"""

simu.update_parm()
simu.update_veg_map()
simu.update_soil()
simu.run_processor(IPRT1=3,TRAFLAG=0,verbose=False)
grid = in_CT.read_grid3d(name)

"""## Simulation inputs

### 1- Initial conditions
"""

# The medium is saturated
# simu.update_ic(INDP=2,IPOND=0)
simu.update_ic(INDP=sc['INDP'],
               IPOND=sc['IPOND'],
               WTPOSITION=sc['WTPOSITION'],
               pressure_head_ini=sc['pressure_head_ini'])

#%%
import numpy as np
time_of_interest = list(np.arange(0,sc['nb_of_days']*86400,sc['delta_t']))
values = np.ones(len(time_of_interest))*forcing

period = 1
if 'f1' in name:
    period = 2
if 'f2' in name:
    period = 1

idm = 6
cycle = idm*period
values[0:idm*period-4] = 0

values[idm*period-4:idm*period+period] = 4e-8
values[idm+1*period+period:idm+2*period+period+1] = 6e-8
values[idm+2*period+period:idm+3*period+period+1] = 6e-8
values[idm+3*period+period:idm+4*period+period] = 4e-8
    
values[cycle+cycle*1:cycle+cycle*2] = 0
values[cycle+cycle*3:cycle+cycle*3+cycle] = 0
values[cycle+cycle*5:cycle+cycle*5+cycle] = 0


values


pl, ax = simu.update_atmbc(HSPATM=1,IETO=1,time=time_of_interest,
                            VALUE=values,
                            show=True,x_units='hours') # just read new file and update parm and cathyH
#%%
sc['forcing'] = values

# plt, ax = simu.update_atmbc(HSPATM=1,IETO=1,TIME=time_of_interest,
#                             VALUE=[np.zeros(len(time_of_interest)),np.ones(len(time_of_interest))*flux],
#                             show=True,x_units='hours',diff=True) # just read new file and update parm and cathyH
pl.savefig('atmbc_'+ name + '.png')

"""### 3- Boundary conditions"""

simu.update_nansfdirbc(no_flow=True,time=time_of_interest) # Dirichlet uniform by default
simu.update_nansfneubc(time=time_of_interest,no_flow=True) # Neumann (rain)
simu.update_sfbc(time=time_of_interest,no_flow=True)

"""### 4- Soil and roots inputs"""

PERMX = PERMY = PERMZ =sc['PERMX']
ELSTOR = sc['ELSTOR']
POROS = sc['POROS']
VGNCELL = sc['VGNCELL']
VGRMCCELL = sc['VGRMCCELL']
VGPSATCELL =  sc['VGPSATCELL']

SoilPhysProp = {'PERMX':PERMX,'PERMY':PERMY,'PERMZ':PERMZ,
                'ELSTOR':ELSTOR,'POROS':POROS,
                'VGNCELL':VGNCELL,'VGRMCCELL':VGRMCCELL,'VGPSATCELL':VGPSATCELL}

"""We could also used the predefined Van-Genuchten function (located in cathy_utils) to generate a set of soil physical properties"""

#SoilPhysProp = utils.VanG()

"""The trick to defining a heterogeneous density of roots into the 3d medium from a single plant, we defined different vegetation areas which are independent with varying root depth and Feddes parameters."""


veg_map = np.ones([int(simu.hapin['M']),int(simu.hapin['N'])])

if sc['het_root']:
    # veg_map[:,[0,9]]=1
    # veg_map[:,[1,8]]=2
    # veg_map[:,[2,7]]=3
    # veg_map[:,[3,6]]=4
    # veg_map[:,[4,5]]=5
    
    veg_map[:,[0,9]]=1
    veg_map[:,5:10]=2
    
nb_of_veg = len(np.unique(veg_map))
if sc['het_root']:
    PCANA= list(np.ones(nb_of_veg)*sc['PCANA'])
    sc['PCANA'] = PCANA
    PCREF= list(np.ones(nb_of_veg)*sc['PCREF'])  
    sc['PCREF'] = PCREF
    PCWLT= list(np.ones(nb_of_veg)*sc['PCWLT'])
    sc['PCWLT'] = PCWLT

    ZROOT=sc['ZROOT']
    # sc['ZROOT']=ZROOT
    PZ = list(np.ones(nb_of_veg)*sc['PZ'])
    sc['PZ'] = PZ
    OMGC = list(np.ones(nb_of_veg)*sc['OMGC']) 
    sc['OMGC'] = OMGC

else:
    PCANA=[sc['PCANA']]     
    PCREF=[sc['PCREF']]
    PCWLT=[sc['PCWLT']]
    ZROOT=[sc['ZROOT']]
    PZ = [sc['PZ']]
    OMGC =[sc['OMGC']]

FeddesParam = {'PCANA':PCANA,'PCREF':PCREF,'PCWLT':PCWLT,
                'ZROOT':ZROOT,'PZ':PZ,
                'OMGC':OMGC}

simu.update_veg_map(indice_veg=veg_map, show=True)
# cplt.indice_veg_plot(veg_map)
sc['veg_map'] = veg_map

soil_zone_map = np.ones([int(simu.hapin['M']),int(simu.hapin['N'])])

if sc['het_soil']:
    # soil_zone_map[list(np.arange(3,9)),:]=2
    # --------------------------------
    # Vertical heteregeneity
    # ----------------------------
    soil_zone_map[:,5:]=2
    # --------------------------------
    # Layered heteregeneity
    # ----------------------------
    soil_zone_map[:,:]=1
    # SoilPhysProp --> 3d matrice?

    
# np.shape(soil_zone_map)
simu.update_zone(soil_zone_map)
sc['soil_zone_map']=soil_zone_map
sc['SoilPhysProp']=SoilPhysProp


#%% ERT settings

# pathERT = '/home/ben/Documents/CATHY/pyCATHY/ERT_fwd_DA_sol_rhizo/'


sc['pathERT_results'] = os.path.join(simu.workdir, 'ERT_fwd_sol_rhizo')
pathERT_results = sc['pathERT_results']

path_inputs_rhizo = '/home/ben/Documents/CATHY/pyCATHY/inputs_rhizo/'
# meshERT = path_inputs_rhizo + 'mesh/mesh_rhizo_resipy.msh'


# # BaseRhizo_Vrte
meshERT_pg = path_inputs_rhizo + 'mesh/BaseRhizo.msh'
sequenceERT = path_inputs_rhizo +  'sequences/ERT72.csv'
sequenceERT_pg = path_inputs_rhizo +  'sequences/SequenceERT_Rhizo_71Elecs.shm'
# elecs= np.genfromtxt(path_inputs_rhizo + 'mesh/elecsXYZ.csv', delimiter=",",skip_header=1)


    
#%%
"""The choice of PMIN conditionne the switching condition"""

simu.update_soil(PMIN=pmin,
                  SPP_map=SoilPhysProp,
                  FP_map=FeddesParam,
                  verbose=True)

"""### run processor """

# times_of_interest = [1,80000,89000] #t_atmbc
simu_time_max = time_of_interest[-1]+1
nveg = len(np.unique(veg_map))


sc['DTMIN'] = 100
sc['DELTAT'] = 100

#%%

with open(os.path.join(os.getcwd(), name, name + '.pkl'), 'wb') as f:
    pickle.dump(sc,f)
    

simu.run_processor(verbose=True,
                    IPRT1=2,
                    DTMIN=sc['DTMIN'],DELTAT=sc['DELTAT']) #TMAX=simu_time_max

# cplt.COCumflowvol(workdir=simu.workdir,project_name=prj)


#%%
"""## Explore outputs"""

import os
os.getcwd()


# for tt in range(len(time_of_interest)-2):
#     cplt.show_vtk(unit='pressure',timeStep=tt,notebook=False, path='./' + name + '/vtk/', savefig=True)

# for tt in range(len(time_of_interest)-2):
#     cplt.show_vtk(unit='saturation',timeStep=tt,notebook=False, path='./' + name + '/vtk/', 
#                   savefig=True)


#%%
# cplt.show_vtk_TL(unit='pressure', path='./' + name + '/vtk/',notebook=True,
#                 savefig=True,
#                 x_units='hours')

# cplt.show_vtk_TL(unit='saturation', path='./' + name + '/vtk/',notebook=False,
#                 savefig=True,
#                 x_units='hours',
#                 clim=[0.0,0.1])


    
#%% 
TERT = time_of_interest

# read OUT mesh (forward mesh)
# ------------------
path_Resipy = path_inputs_rhizo + '/ERT_fwdmodel/invdir/fwd/'
mesh_Resipy = pv.read(path_Resipy + 'forward_model.vtk')
mesh_pg = pv.read(path_inputs_rhizo + '/mesh/BaseRhizo.vtk')
mesh_pg_load = pv.read(path_inputs_rhizo + '/mesh/BaseRhizo.vtk')
# df_psi = simu.read_outputs(filename='psi')
df_sw = simu.read_outputs(filename='sw')


isExist = os.path.exists(os.path.join(pathERT_results, simu.project_name))
if not isExist:
    os.makedirs(os.path.join(pathERT_results, simu.project_name))
        
ER_converted_ti_noNoise = Archie.Archie_rho_DA(rFluid_Archie=rFluid_Archie, 
                                      sat = [df_sw],
                                      porosity=[POROS[0]], 
                                      a_Archie=sc['a_Archie'], m_Archie=sc['m_Archie'], n_Archie=sc['n_Archie'],
                                      pert_sigma_Archie=[0]
                                      )
ER_converted_ti = Archie.Archie_rho_DA(rFluid_Archie=rFluid_Archie, 
                                      sat = [df_sw],
                                      porosity=[POROS[0]], 
                                      a_Archie=sc['a_Archie'], m_Archie=sc['m_Archie'], n_Archie=sc['n_Archie'],
                                      pert_sigma_Archie=sc['pert_sigma_Archie']
                                      )

# plt.scatter((df_sw[0]),(ER_converted_ti[0]))
# plt.scatter((df_sw[1]),(ER_converted_ti[1]))
            
Archie_simu_sol = pd.DataFrame([
                                np.hstack(df_sw[:]),    
                                np.hstack(ER_converted_ti_noNoise[:]),
                                np.hstack(ER_converted_ti[:])
                                 ]
                                 ).transpose()



fig, ax = plt.subplots()
Archie_simu_sol.columns = ['sw','rho','rho_noise']
Archie_simu_sol.plot.scatter(x='sw',y='rho_noise', color='red',ax=ax)
Archie_simu_sol.plot.scatter(x='sw',y='rho',ax=ax)

plt.savefig(os.path.join(pathERT_results, simu.project_name, 'Archie.png'),dpi=300)
Archie_simu_sol.to_csv(os.path.join(pathERT_results, simu.project_name, 'Archie'))


#%%
for i, tt in enumerate(time_of_interest):

    # read in CATHY mesh data
    # ------------------------------------------------------------------------
    path_CATHY = os.path.join(simu.workdir, simu.project_name , 'vtk/')
    if i<10:    
        filename = "10" + str(i) + ".vtk"
    elif i<100:
        filename = "1" + str(i) + ".vtk"
    elif i<200:
        newnb = [int(x) for x in str(i)]
        filename = "2" + str(newnb[1]) + str(newnb[2])  + ".vtk"
    elif i<300:
        newnb = [int(x) for x in str(i)]
        filename = "3" + str(newnb[1]) + str(newnb[2])  + ".vtk"
        
    # add attribute converted to CATHY mesh
    # ------------------------------------------------------------------------
    (mesh_CATHY_new_attr, 
     mesh_CATHY_new_attr_name) = mt.add_attribute_2mesh(ER_converted_ti[i,:],
                                                        path_CATHY+ filename,
                                                        'ER_converted_CATHYmsh',
                                                        overwrite=True, 
                                                        path = path_CATHY, #+ '10' + str(i) + '.vtk',
                                                        time=i)
                                                        
    
    # copy attribute to resipy mesh
    # ------------------------------------------------------------------------
    mesh_pg_new_attr, scalar_new = CATHY_2_pg(mesh_CATHY_new_attr,
                                              path_inputs_rhizo + '/mesh/BaseRhizo.vtk',
                                              scalar=mesh_CATHY_new_attr_name,
                                              show=False,
                                              time=i, 
                                              path= os.path.join(simu.workdir, 
                                                                 simu.project_name, 
                                                                 'vtk/'),
                                              )  

    # USING PYGIMLI
    # ------------------------------------------------------------------------
    res0 = mesh_pg_new_attr.get_array(scalar_new)
    len(res0)

    ERT_predicted = simuERT.create_ERT_survey_pg(os.path.join(pathERT_results, 
                                                              simu.project_name + '_pg_FOP',
                                                              'pg_ER_predicted_sol_t'+ str(i)), 
                                                sequenceERT_pg, 
                                                meshERT_pg, 
                                                res0=res0,
                                                noise_level=sc['noise_level_ERT'])
    # ERT_predicted = simuERT.fwd_ERT_survey(ERT_predicted, noise=10)
    # df_2_save = ERT_predicted['a','b']
    # ERT_predicted.save('test.dat')
    # ERT_predicted['rhoa']
    d = {'a':ERT_predicted['a'], 
          'b':ERT_predicted['b'], 
          'k':ERT_predicted['k'], 
          'm':ERT_predicted['m'], 
          'n':ERT_predicted['n'], 
          'rhoa':ERT_predicted['rhoa'], 
          'valid':ERT_predicted['valid']}
    df_2_save = pd.DataFrame(data=d)

    # save to dataframe and export file
    # ------------------------------------------------------------------------
    filename = 'ER_predicted_sol_t' + str(i) +  '.csv'
    
    df_2_save.to_csv(os.path.join(pathERT_results, simu.project_name, filename))
    
    shutil.copy(src=sequenceERT, 
                dst=os.path.join(
                     pathERT_results, 
                     simu.project_name, 'ER_predicted_sol_t'+ str(i)
                     )
                )
    shutil.copy(src=path_inputs_rhizo + 'mesh/elecsXYZ.csv', 
                dst=os.path.join(
                     pathERT_results, 
                     simu.project_name, 'ER_predicted_sol_t'+ str(i)
                     )
                )

    df_2_save.to_csv(os.path.join(pathERT_results, simu.project_name, filename))
    


        
