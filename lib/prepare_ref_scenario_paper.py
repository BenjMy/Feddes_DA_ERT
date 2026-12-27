#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Feddes DA modules 

"""
import numpy as np
import pyvista as pv
import os 
import pandas as pd 
import matplotlib.pyplot as plt
import shutil

from pyCATHY import meshtools as mt 
from pyCATHY.ERT import petro_Archie as Archie
from pyCATHY.meshtools import CATHY_2_pg
from pyCATHY.ERT import simulate_ERT as simuERT


def build_atmbc_input_ref_synthetic(sc,forcing,name):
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
    
    return time_of_interest, values



# Realistic forcings without partial root-zone drying (Ben, 22 Dec 2026): uniform irrigation of the whole
# surface on a weekly cycle, as in the 2023 rhizotron experiment (doses 13-29 mm, transpiration ~5 mm/day,
# Mary et al. 2023, Biogeosciences), and potential ET with a day/night cycle.
FORCINGS = {
    'F1': dict(nb_of_days=14, et_mm_day=5.0, dose_mm=20.0, dose_every_days=7),   # experiment-like
    'F2': dict(nb_of_days=14, et_mm_day=8.0, dose_mm=20.0, dose_every_days=7),   # high demand
    'F1L': dict(nb_of_days=28, et_mm_day=5.0, dose_mm=20.0, dose_every_days=7),  # F1 over 4 weeks (23 Dec)
}


def build_atmbc_realistic(nb_of_days, delta_t=3600, et_mm_day=5.0, dose_mm=20.0, dose_every_days=7,
                          dose_hour=8, dose_hours=1, day_start=6, day_end=20):
    """Net atmospheric flux (m/s, CATHY sign: + = water in) on a regular grid of step delta_t (s).

    Potential ET: half-sine between day_start and day_end h each day, et_mm_day per day in total
    (zero at night). Irrigation: dose_mm over dose_hours from dose_hour, every dose_every_days days from
    day 0; it replaces the ET of those hours.
    """
    t = np.arange(0, nb_of_days * 86400, delta_t)
    hour = (t % 86400) / 3600.0 + 0.5 * delta_t / 3600.0     # step centre (h)
    shape = np.where((hour > day_start) & (hour < day_end),
                     np.sin(np.pi * (hour - day_start) / (day_end - day_start)), 0.0)
    steps_per_day = int(round(86400 / delta_t))
    daily = shape[:steps_per_day].sum() * delta_t             # integral of the shape over a day (s)
    values = -(et_mm_day * 1e-3) * shape / daily              # m/s
    day = (t // 86400).astype(int)
    dose = (day % dose_every_days == 0) & ((t % 86400) / 3600.0 >= dose_hour) & \
           ((t % 86400) / 3600.0 < dose_hour + dose_hours)
    values[dose] = dose_mm * 1e-3 / (dose_hours * 3600.0)
    return list(t.astype(float)), values


def update_inputs_ref_model(simu,time_of_interest,sc,values,
                            pmin):
    sc['forcing'] = values
    
    # plt, ax = simu.update_atmbc(HSPATM=1,IETO=1,TIME=time_of_interest,
    #                             VALUE=[np.zeros(len(time_of_interest)),np.ones(len(time_of_interest))*flux],
    #                             show=True,x_units='hours',diff=True) # just read new file and update parm and cathyH

    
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
        
        veg_map[:,:]=1
        veg_map[:,4:9]=2
        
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
        # PCANA=[sc['PCANA']]     
        # PCREF=[sc['PCREF']]
        # PCWLT=[sc['PCWLT']]
        # ZROOT=[sc['ZROOT']]
        # PZ = [sc['PZ']]
        # OMGC =[sc['OMGC']]
        
        PCANA=sc['PCANA']     
        PCREF=sc['PCREF']
        PCWLT=sc['PCWLT']
        ZROOT=sc['ZROOT']
        PZ = sc['PZ']
        OMGC =sc['OMGC']
    
    FeddesParam = {'PCANA':PCANA,'PCREF':PCREF,'PCWLT':PCWLT,
                    'ZROOT':ZROOT,'PZ':PZ,
                    'OMGC':OMGC}
    
    simu.update_veg_map(indice_veg=veg_map, show=True,
                         maxveg=int(np.max(veg_map)))  # MAXVEG is sticky in pyCATHY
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
    
    #%%
    # """The choice of PMIN conditionne the switching condition"""
    # pyCATHY reads FP_map[col].loc[iveg]: pass a table indexed by veg class 1..n
    from rhizo_tools import feddes_table
    simu.update_soil(PMIN=pmin,
                      SPP_map=SoilPhysProp,
                      FP_map=feddes_table(FeddesParam),
                      verbose=True)
    #%%
    
    # times_of_interest = [1,80000,89000] #t_atmbc
    simu_time_max = time_of_interest[-1]+1
    nveg = len(np.unique(veg_map))


    return sc



def ERT_fwd_modelling_ref(simu,sc,
                          time_of_interest,
                          path_inputs_rhizo,
                          pathERT_results,
                          sequenceERT_pg,
                          meshERT_pg,
                          sequenceERT,
                          **kwargs,
                          ):
    
    
    rFluid_Archie = sc['rFluid_Archie']
    POROS = sc['POROS']

    # read OUT mesh (forward mesh)
    # ------------------
    # df_psi = simu.read_outputs(filename='psi')
    df_sw, _ = simu.read_outputs(filename='sw')
    # df_sw.iloc[1,:]
    df_sw = df_sw.drop(df_sw.index[1]) # drop line 1 as it is not in time of interest

    isExist = os.path.exists(os.path.join(pathERT_results, simu.project_name))
    if not isExist:
        os.makedirs(os.path.join(pathERT_results, simu.project_name))
            
    ER_converted_ti_noNoise = Archie.Archie_rho_DA(rFluid_Archie=rFluid_Archie, 
                                                   sat = [df_sw.values],
                                                   porosity=[POROS[0]], 
                                                   a_Archie=sc['a_Archie'], 
                                                   m_Archie=sc['m_Archie'], 
                                                   n_Archie=sc['n_Archie'],
                                                   pert_sigma_Archie=[0]
                                          )
    ER_converted_ti = Archie.Archie_rho_DA(rFluid_Archie=rFluid_Archie, 
                                          sat = [df_sw.values],
                                          porosity=[POROS[0]], 
                                          a_Archie=sc['a_Archie'],
                                          m_Archie=sc['m_Archie'],
                                          n_Archie=sc['n_Archie'],
                                          pert_sigma_Archie=sc['pert_sigma_Archie']
                                          )
                
    Archie_simu_sol = pd.DataFrame([
                                    np.hstack(df_sw.values),    
                                    np.hstack(ER_converted_ti_noNoise[:]),
                                    np.hstack(ER_converted_ti[:])
                                     ]
                                     ).transpose()


    fig, ax = plt.subplots()
    Archie_simu_sol.columns = ['sw','rho','rho_noise']
    Archie_simu_sol.plot.scatter(x='sw',y='rho_noise', color='red',ax=ax)
    Archie_simu_sol.plot.scatter(x='sw',y='rho',ax=ax)
    plt.savefig(os.path.join(pathERT_results, simu.project_name, 'Archie.png'),dpi=300)
    Archie_simu_sol.to_csv(os.path.join(pathERT_results, simu.project_name, 'Archie.csv'))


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
        
        ERT_meta_dict = sc                                                           
        mesh_pg_new_attr, scalar_new = CATHY_2_pg(mesh_CATHY_new_attr,
                                                  ERT_meta_dict,
                                                  scalar=mesh_CATHY_new_attr_name,
                                                  show=False,
                                                  time=i, 
                                                  path= os.path.join(simu.workdir, 
                                                                     simu.project_name, 
                                                                     'vtk/'),
                                                  # **kwargs
                                                  )  
        
        

        # USING PYGIMLI
        # ------------------------------------------------------------------------
        res0 = mesh_pg_new_attr.get_array(scalar_new)
        ERT_predicted = simuERT.create_ERT_survey_pg(os.path.join(pathERT_results, 
                                                                  simu.project_name + '_pg_FOP',
                                                                  'pg_ER_predicted_sol_t'+ str(i)), 
                                                    sequenceERT_pg, 
                                                    meshERT_pg, 
                                                    res0=res0,
                                                    noise_level=sc['noise_level_ERT'],
                                                    # pyCATHY only reads fwdNoiseLevel (default 5 %)
                                                    fwdNoiseLevel=sc['noise_level_ERT'])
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
        # filename = 'ER_predicted_sol_t' + str(i) +  '.csv'
        ERT_predicted.save(os.path.join(
                                     pathERT_results, 
                                     simu.project_name, 'ER_predicted_sol_t'+ str(i) + '.data'
                                     )
            )
        
        
        # df_2_save.to_csv(os.path.join(pathERT_results, simu.project_name, filename))
        
        # shutil.copy(src=sequenceERT, 
        #             dst=os.path.join(
        #                  pathERT_results, 
        #                  simu.project_name, 'ER_predicted_sol_t'+ str(i)
        #                  )
        #             )
        # shutil.copy(src=path_inputs_rhizo + 'mesh/elecsXYZ.csv', 
        #             dst=os.path.join(
        #                  pathERT_results, 
        #                  simu.project_name, 'ER_predicted_sol_t'+ str(i)
        #                  )
        #             )

        # df_2_save.to_csv(os.path.join(pathERT_results, simu.project_name, filename))
        


        
