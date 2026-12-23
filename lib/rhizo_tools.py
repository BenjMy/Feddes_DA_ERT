# -*- coding: utf-8 -*-
"""
@author: bmary
"""
from __future__ import print_function
import numpy as np

# from pyCATHY import cathy_tools as CT
from pyCATHY.plotters import cathy_plots as pltCT
from pyCATHY import meshtools as mt
from pyCATHY.importers import cathy_inputs as in_CT
from pyCATHY.importers import cathy_outputs as out_CT

# from pyCATHY.DA.cathy_DA import DA


import matplotlib.pyplot as plt


import os
import pyvista as pv
# import pygimli as pg
import pandas as pd
#from rhizo_scenarii.DA_scenarii import load_scenario 
from datetime import datetime


class rhizotron(object):
    '''rhizotron class'''
    
    def __init__(self):
        
        # survey
        # ---------------------------
        self.dates_rhizo = []

        # Petrophysics 
        # ---------------------------
        self.Archie_rhizo = []
        self.VGN_rhizo = []
        
        # Potential evapotranspiration
        # ---------------------------
        self.weight_rhizo = []
        self.day_temperature = []
        self.relative_humidity = []
        self.timeOnLight = []
        self.timeOffLight = []
        self.photoperiod = []


        pass


    # Petrophysical relationships
    # -------------------------------------------------------------------------
    def Archie_rhizo(self):
        pass
    
    def VGN_rhizo(self):
        pass
    
    
    

        
    # ETa and ETp estimation
    # -------------------------------------------------------------------------
    
    def set_photoperiod(self):
        self.timeOnLight = 7 #%
        self.timeOffLight = 19 #%
        self.photoperiod = self.timeOffLight - self.timeOnLight # in hours
    def set_global_radiation(self):
        self.global_radiation = [300,350] # micromol - PAR m^-2 s^-1 (equivalent to ~150–175 W m^2)
    def set_relative_humidity(self):
        self.relative_humidity = 60 #%
    def set_day_temperature(self):
        self.day_temperature = [20,25] # ° Celcius
    def estimated_ETp_PenmanMonteith(self):
        # empiricall values from Guarrigues : 10.1007/s11104-004-7903-0
        # see https://arww.razi.ac.ir/article_792_b4a7c50314adca55aadfe74b33ef1584.pdf 
        # for equations of PenmanMonteith
        self.ETp_mm_day = 3.6 #mm.day^-1       
    def import_porometer_data(self):
        # porometer
        pass
    
    def estimate_daily_ETp(self):
        self.set_photoperiod()
        self.set_global_radiation()
        self.set_relative_humidity()
        self.set_day_temperature()
        self.estimated_ETp_PenmanMonteith()
        self.import_porometer_data()
        

    def estimate_hourly_ETp(self):
        self.df_weight['ETp_mm_hours'] = np.zeros(len(self.df_weight['abs_date_new']))
        for d in self.df_weight['diurn']:
            if d:
                self.df_weight['ETp_mm_s'] = (self.ETp_mm_day/self.photoperiod) * (1/86400)    
    def estimate_hourly_ETa(self):
        self.df_weight['ETa_mm_hours'] = np.zeros(len(self.df_weight['abs_date_new']))
        for d in self.df_weight['abs_date_new']:
            self.df_weight['ETa_mm_hours'] = self.df_weight['diff']
                
                
                
    # weight sensors
    # -------------------------------------------------------------------------
    
    def filter_date_range(self, date0=None,date1=None):
        if date0 is None:
            date0 = self.df_weight['abs_date_new'][0]
            date1 = self.df_weight['abs_date_new'].iloc[-1]
            # delta = date1 - date0
        
        #mask = (self.df_weight['abs_date_new'] > date0) & (self.df_weight['abs_date_new'] <= date1)
        #self.df_weight = self.df_weight['weight (kg)'].loc[mask]
    def resample_weight_dates(self,sampling='1H'):
        ''' https://towardsdatascience.com/pandas-resample-tricks-you-should-know-for-manipulating-time-series-data-7e9643a7e7f3 '''
        
        # self.df_weight.plot.scatter(x='elapsed_time_s', y='weight (kg)')
        self.df_weight = self.df_weight.set_index('abs_date_new').resample(sampling).sum()
        self.df_weight.reset_index(inplace=True)
        # self.df_weight.plot('weight (kg)')
        self.df_weight=self.df_weight.drop(self.df_weight.index[[0]])
        self.df_weight.plot.scatter(x='elapsed_time_s', y='weight (kg)')

        # self.df_weight
        
    def add_elapsed_time_s(self):
        self.df_weight['elapsed_time_s'] = (self.df_weight['abs_date_new'] - self.df_weight['abs_date_new'].min()).dt.total_seconds()
        # boolean = self.df_weight['elapsed_time_s'].duplicated().any() # True
        # boolean = self.df_weight['abs_date_new'].duplicated().any() # True
        
            
    def concat_weight_dates(self,sheet_name, sheet_id, initial_date):
        list_data_scale = []
        # sheet_id = sheet_id
        
        for sn in sheet_name:
            url = f'https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv&sheet={sn}'
            data_scale_i = pd.read_csv(url, decimal=',')
            
            data_scale_i['abs_date'] = pd.to_datetime(data_scale_i['date'] + " " + data_scale_i['time'],
                                                infer_datetime_format=True)             
            # datestr = data_scale_i['date'] + " " + data_scale_i['time']
            data_scale_i['abs_date'] = pd.to_datetime(data_scale_i['date'] + " " + data_scale_i['time'],
                                            format="%d/%m/%Y %H:%M") 
            if initial_date is None:
                initial_date = data_scale_i['abs_date'][0]
            
            dates = []
            for i in range(len(data_scale_i['time'])):
                dates.append(initial_date + pd.Timedelta(seconds=data_scale_i['sec'][i]))
                
            date_time = [t.strftime("%Y-%m-%d %H:%M:%S") for t in dates]
            data_scale_i['abs_date_new']=date_time
            data_scale_i['abs_date_new']= pd.to_datetime(data_scale_i['abs_date_new'])
            list_data_scale.append(data_scale_i)
            
            self.df_weight = pd.concat(list_data_scale, axis=0, ignore_index=False)
            
        self.add_elapsed_time_s()
            
        

    def add_diurn_flag(self):
        diurn=[]
        for d in self.df_weight['abs_date_new']:
            if int(d.strftime('%H'))>=self.timeOnLight and int(d.strftime('%H'))<=self.timeOffLight:
                diurn.append(True)
            else:
                diurn.append(False)
        
        self.df_weight['diurn'] = diurn  


    def read_irr_log(self):
        sheet_id = '1nz2wS5vuyXZ0Kk-oMOPZ5QFrpMoC4o1OC2w7jzWYkQ4'
        sheet_name = 'PRD0'
        url = f'https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv&sheet={sheet_name}'
        # self.drip_loc_df = pd.read_csv(url,on_bad_lines='skip')
        self.drip_loc_df = pd.read_csv('/home/ben/Downloads/data.csv', delimiter=',',infer_datetime_format=True)
        self.drip_loc_df['abs_date_new'] = pd.to_datetime(self.drip_loc_df['Date'],
                                            infer_datetime_format=True)  
        

    def set_irr_patern(self):
        # date, position
        self.read_irr_log()       
        self.dict_drip_loc_xyz = {
                                        'Hole1': [0.1,0.025,0],
                                        'Hole2': [0.4,0.025,0],            
                                }
        
    def check_nb_irrigation(self, irr):
        # date, position
        true_count = sum(irr)
        if true_count == len(self.drip_loc_df):
            valid_nb = True
        else:
            valid_nb = False
        return valid_nb
    
    
    def add_irr_flag(self, threshold=3e-1):
        self.set_irr_patern()
        irr=[]
        valid_nb = False
        while valid_nb is False:
            for d in self.df_weight['diff']:
                if d>threshold:
                    irr.append(True)
                else:
                    irr.append(False)
            valid_nb  = self.check_nb_irrigation(irr)
            
            # -------------------------------+
            # This is a test implementation
            valid_nb = True
        self.df_weight['irr_flag'] = irr 
        
        
        # self.df_weight['diff'].max()

        # merge.describe()
        
        # self.df_weight['abs_date_new'][self.df_weight['irr_flag']==True]
        
                
        d = {'abs_date_new': list(self.df_weight['abs_date_new'][self.df_weight['irr_flag']==True][:]),
              'position': ['Hole1']}
        self.drip_loc_df = pd.DataFrame(data=d)
        
        # self.drip_loc_df['abs_date_new'] = pd.to_datetime(self.drip_loc_df['Date'],
        #                                     infer_datetime_format=True)  
        
        
        # merge on dates
        # ----------------------       
        self.df_weight = pd.merge(self.df_weight,
                                  self.drip_loc_df, 
                                  how='outer', 
                                  on='abs_date_new')
        
        df_weight_test = self.df_weight
        
        # merge on closest dates
        # ----------------------
        # df = pd.merge_asof(self.df_weight, self.drip_loc_df, on='abs_date_new')




    def estimate_hourly_ETa(self):   
        #rhizo_surface_m2 = 0.03*0.5
        single_leaf_surface_area = 5e-3*5e-3
        nb_of_leaves = 10
        leaf_surf_area = single_leaf_surface_area*nb_of_leaves

        #elapsed_time_seconds= self.df_weight['weight (kg)'].elapsed.dt.total_seconds() 
        self.df_weight['ETa_irr_mm_s'] = (self.df_weight['weight (kg)'])/leaf_surf_area
    
    def estimate_uncertainties_weight(self):
        # Add error estimates on measurements
        pass
        
    def process_weight_sensor(self):
        '''
        Discriminate between irrigation and evapotranspiration from scale data
        Assuming that plant growth is negligeable
        '''            
        self.df_weight['cumweight'] = self.df_weight['weight (kg)'].cumsum()
        self.df_weight['rolling'] = self.df_weight['weight (kg)'].rolling(12).mean()
        self.df_weight['rolling_std'] = self.df_weight['weight (kg)'].rolling(12).std()
        self.df_weight['diff'] = self.df_weight['weight (kg)'].diff()
        
        # df_weight_pos_diff = self.df_weight[self.df_weight['weight_diff'] >=0]
        
        self.add_diurn_flag()
        self.add_irr_flag()
        self.estimate_hourly_ETa()
        self.estimate_uncertainties_weight()



    
    def import_weight_sensor_data(self,initial_date=None):
        '''
        Import from google datasheet directly
        '''
        sheet_id = '1GqDKU8fC0Pw_DQpUD-MBLpN-AXWrAzLuO1hABxxYIhc'
        # sheet_name = ['apr_6-11','apr_11-13','apr_13-21','apr_21-26','apr_28-may_2']
        sheet_name = ['apr_13-21']
        self.concat_weight_dates(sheet_name, sheet_id, initial_date)
        self.filter_date_range()
        self.resample_weight_dates()
        self.process_weight_sensor()

        
    def add_irr_patern(self):
        masse_vol_water = 1e3 # kg.m^3
        drip_hole_surf = 1e-2*1e-2
        elapsed_time_seconds = self.df_weight['sec'].diff() 
        
        self.df_weight['irr_mm_s']  = np.zeros(len(self.df_weight['sec']))
        
        drip_loc = np.empty(len(self.df_weight['sec']))
        drip_loc[:] = np.nan
        self.df_weight['drip_loc']  = drip_loc

        for i, d in enumerate(self.df_weight['irr_flag']):
            if d:
                self.df_weight['irr_mm_s'].iloc[i] = ( 
                                                    (self.df_weight['diff'].iloc[i] / masse_vol_water) *
                                                    (drip_hole_surf/elapsed_time_seconds.iloc[i]) * 1e3
                                                )
                
                # # -------------------------------+
                # # This is a test implementation
                # if (i % 2) == 0: 
                #     self.df_weight['drip_loc'].iloc[i] = self.drip_loc_df['drip_loc'][0]
                # else:
                #     self.df_weight['drip_loc'].iloc[i] = self.drip_loc_df['drip_loc'][1]  
        pass

    def net_flux(self):
        self.df_weight['ETp_net'] = self.df_weight['irr_mm_s'] - self.df_weight['ETp_mm_s']

    def prepare_atmbc_from_weight(self, simu):
        self.estimate_daily_ETp()
        self.import_weight_sensor_data()
        self.estimate_hourly_ETp()
        self.add_irr_patern()
        self.net_flux()
        
        # self.estimate_hourly_ETa()
        
        return self.df_weight
        
        
    def set_defaults(self,simu):
        
        # MESH 
        # *****
        
        dem_synth=np.ones([9,10])*1e-3
        dem_synth[-1,-1]=0.99e-3
        zb = np.arange(0,0.5+0.1,0.05)
        nstr=len(zb)#-1
        zr=list((np.ones(len(zb)))/(nstr))
        simu.update_prepo_inputs(delta_x=0.05,delta_y=0.003, DEM=dem_synth,
                                  N=np.shape(dem_synth)[1],
                                  M=np.shape(dem_synth)[0],
                                  N_celle=np.shape(dem_synth)[0]*np.shape(dem_synth)[1],
                                  nstr=nstr, zratio=zr,  base=max(zb),dr=0.05,show=True)
        simu.run_preprocessor(verbose=True,
                                  KeepOutlet=False) #,show=True)
        simu.update_parm()
        simu.update_veg_map()
        simu.update_soil()
        
        self.make_mesh(simu)

        return self.grid
    
    
    def make_mesh(self,simu):
        simu.run_processor(IPRT1=3,
                           TRAFLAG=0,
                           verbose=False)
        # read_grid3d lives in cathy_outputs and takes the path of output/grid3d
        self.grid = out_CT.read_grid3d(os.path.join(simu.workdir,
                                                    simu.project_name,
                                                    'output', 'grid3d'))
        
        pass
    
    
    def prepare_nansfneubc(self,simu):
        
    
        nearest_nodes = []
        for nn in self.dict_drip_loc_xyz:
            nearest_nodes.append(simu.find_nearest_node(self.dict_drip_loc_xyz[nn], 
                                                        self.grid)[0])
            
        # see atmbc for values of fluxes
        
        self.neumann_surf_nodes_xyz = []
            
        pass
        
    
    def update_boundary_cond(self, simu, time_of_interest):
        
        # dripper holes for irrigation
        # space around trunck
        
        # self.dict_drip_loc_xyz
        
        self.dict_drip_loc_xyz
        
        
        # simu.mesh_bound_cond_df
        # update_boundary_cond
        
        simu.init_boundary_conditions(time_of_interest)
        simu.mesh_bound_cond_df

        
        simu.update_nansfdirbc(
                                no_flow=True,
                                time=time_of_interest,
                                # DIR_nodes = [],
                                # DIR_nodes_vals = []                                
                                ) 
        # Dirichlet uniform by default
        
        
        simu.update_nansfneubc(noflow=True,
                                time=time_of_interest) # Neumann (rain)
        simu.update_sfbc(noflow=True,
                          time=time_of_interest)
        
        
        # simu.update_nansfdirbc(noflow=True,TIME=self.df_weight['elapsed_time_s']) # Dirichlet uniform by default
        
        # self.prepare_nansfneubc()
        # simu.update_nansfneubc(TIME=self.df_weight['elapsed_time_s']) # Neumann (rain)
        
        # simu.update_sfbc(TIME=self.df_weight['elapsed_time_s'])
        
        # self.df_weight
        
        
        
        
        pass
        
        
        
    def update_inputs_PRD(self,simu):
        '''   
        '''  
        """### 1- ic"""
        simu.update_ic(
                        INDP=0,
                        IPOND=0,
                        pressure_head_ini=-5
                    )
        
        time_of_interest = self.df_weight['elapsed_time_s'].to_list()


        """### 3- Boundary conditions"""
        
        
        self.update_boundary_cond(simu,time_of_interest)


        """### 2- Atmbc conditions"""

        
        # simu.update_atmbc(HSPATM=1,IETO=1,TIME=time_of_interest,
        #                   VALUE=np.ones(len(time_of_interest))*1e-8,
        #                   show=True,x_units='hours') # just read new file and update parm and cathyH
        
        self.update_atmbc_PRD(simu)
        # nodes_vp = nearest_nodes
        # nodes_vp.append(nearest_nodes

        # simu_DA.update_atmbc(HSPATM=1,IETO=1,TIME=time_of_interest,
        #                   VALUE=[np.zeros(len(time_of_interest)),np.ones(len(time_of_interest))*flux],
        #                   show=True,x_units='hours',diff=True) # just read new file and update parm and cathyH
        
    

        
        """### 4- Soil and roots inputs"""
        
        # Unbiased scenario
        # -------------------------------
        PERMX = PERMY = PERMZ = 1e-5
        ELSTOR = 1.000e-05 
        POROS = 5.500e-01 
        VGNCELL = 1.460e+00 
        VGRMCCELL = 1.500e-01 
        VGPSATCELL =  3.125e-02
        
        # biased scenario
        # -------------------------------
        # if 'Ks' in kwargs:
        #     PERMX = PERMY = PERMZ = kwargs['Ks']
    
        
        SoilPhysProp = {'PERMX':PERMX,'PERMY':PERMY,'PERMZ':PERMZ,
                        'ELSTOR':ELSTOR,'POROS':POROS,
                        'VGNCELL':VGNCELL,'VGRMCCELL':VGRMCCELL,'VGPSATCELL':VGPSATCELL}
        
        """We could also used the predefined Van-Genuchten function
        (located in cathy_utils) 
        to generate a set of soil physical properties"""
        
        #SoilPhysProp = utils.VanG()
        
        """The trick to defining a heterogeneous density of roots 
        into the 3d medium from a single plant, 
        we defined different vegetation areas which are independent 
        with varying root depth and Feddes parameters."""
        
        PCANA= [-3.000e-01]      
        PCREF=[-5.000e+00] 
        PCWLT= [-8.000e+01] 
        ZROOT= [4.000e-01] 
        PZ = [1.000e+00] 
        OMGC = [1.000e+00] 
        
        # if 'ZROOT' in kwargs:
        #     ZROOT=[kwargs['ZROOT']]
            
        # if 'PCREF' in kwargs:
        #     PCREF=[kwargs['PCREF']]     
            
        FeddesParam = {'PCANA':PCANA,'PCREF':PCREF,'PCWLT':PCWLT,
                        'ZROOT':ZROOT,'PZ':PZ,
                        'OMGC':OMGC}
        
        veg_map = np.ones([int(simu.hapin['M']),int(simu.hapin['N'])])
        
            
        simu.update_veg_map(indice_veg=veg_map, show=True)
        
        """The choice of PMIN conditionne the switching condition"""
        
        pmin = -1e+20
        
        
        
        soil_zone_map = np.ones([int(simu.hapin['M']),int(simu.hapin['N'])])
        
        if isinstance(PERMX, float):
            PERMX = [PERMX]
            

        simu.update_zone(soil_zone_map)
    
        simu.update_soil(  PMIN=pmin,
                              SPP=SoilPhysProp,
                              FP=FeddesParam,
                              verbose=True
                              
                            )
        
        simu.update_parm(
                            TIMPRTi=as_python_numbers(time_of_interest),
                            TMAX=as_python_numbers(time_of_interest[-1]),
                            IPRT1=2,
                            # NODVP=nodes_vp,
                            # NUMVP=len(nodes_vp)
                        )
        
        pass
            
    def update_atmbc_PRD(self,simu):
        '''   
        '''  

        zmesh = self.grid["nodes_idxyz"][:, 3]
    
        HSPATM = 0 # for spatially variable atmospheric boundary condition inputs
        IETO = 0
    
        totarea = 1  # 0.0
        
        nearest_nodes = []
        for nn in self.dict_drip_loc_xyz:
            nearest_nodes.append(simu.find_nearest_node(self.dict_drip_loc_xyz[nn], 
                                                        self.grid)[0])
            
        with open(os.path.join(simu.workdir, simu.project_name, "input/atmbc"), "w+") as atmbcfile:

            atmbcfile.write(
                str(HSPATM) + "\t" + str(IETO) + "\t" + "HSPATM" + "\t" + "IETO" + "\n"
            )
            atmbcfile.close()

        atmbc2write = ''
        # loop over assimilation times (as atmbc are time and space dependant)
        # --------------------------------------
        for i, t in enumerate(self.df_weight['elapsed_time_s']):
            atmbc2write += (str(t) + "\t" + "TIME" + "\n")
            # print(t)
            # print(self.df_weight['elapsed_time_s'].max())
            
            # loop over the nodes of the mesh
            # --------------------------------------
            for ni in range(int(self.grid["nnod3"])):
                if round(zmesh[ni], 3) == round(max(zmesh), 3): # check if node is in surface
                    if ni in np.array(nearest_nodes)[:]:
                        if self.df_weight['irr_flag'].iloc[i]:
                            atmbc2write += (str(self.df_weight['irr_mm_s'].iloc[i]) + "\n")
                            # atmbcfile.write(str(float(0)) + "\n")
                        else:
                            atmbc2write += (str(self.df_weight['ETp_net'].iloc[i]) + "\n")
                            # atmbcfile.write(str(float(0)) + "\n")
                    else:
                        atmbc2write += (str(float(0)) + "\n")
                else:
                    pass    

        with open(os.path.join(simu.workdir, simu.project_name, "input/atmbc"), "w+") as atmbcfile:

            atmbcfile.write(atmbc2write)
            atmbcfile.close()
            
        
        return nearest_nodes
    

    def plot_results(self, simu):
    
        df_psi_PRD = simu.read_outputs('psi')
        df_sw_PRD = simu.read_outputs('sw')
            
        nodes_of_interest = self.dict_drip_loc_xyz
        closest_idx, closest = simu.find_nearest_node(nodes_of_interest,
                                                      grid3d=self.grid)
        
        fig = plt.figure()
        for i, c in enumerate(closest_idx):
            plt.scatter(
                        self.df_weight['elapsed_time_s'][0:np.shape(df_sw_PRD)[0]],
                        df_sw_PRD[:,closest_idx[i]],
                        label='node xyz: ' + str(list(closest[i]))
                        )
            plt.xlabel('time (s)')
            plt.ylabel(r'$sw$ (-)')
            plt.legend()
            # plt.close()
            
        fig = plt.figure()
        for i, c in enumerate(closest_idx):
            plt.scatter(
                        self.df_weight['elapsed_time_s'][0:np.shape(df_psi_PRD)[0]],
                        df_psi_PRD[:,closest_idx[i]],
                        label='node xyz: ' + str(list(closest[i]))
                        )
            plt.xlabel('time (s)')
            plt.ylabel(r'$\psi$ (m)')
            plt.legend()
            # plt.close()

    
    # def update_atmbc_PRD(self, simu):

        # simu.grid3d
        # self.update_atmbc_PRD(simu.workdir,
        #                       simu.project_name,
        #                       simu.grid)
        # self.root_surface_area()
        # self.set_drippers()
        # self.create_infitration()
        # self.update_rhizo_inputs()
        # self.perturbate()

    

def atmbc_PRD_synth(self,workdir,project_name,dict_PRD,show=False,**kwargs):
    '''
    Synthetic PRD
    

    Parameters
    ----------
    workdir : TYPE
        DESCRIPTION.
    project_name : TYPE
        DESCRIPTION.
    dict_PRD : TYPE
        DESCRIPTION.
    show : TYPE, optional
        DESCRIPTION. The default is False.
    **kwargs : TYPE
        DESCRIPTION.

    Returns
    -------
    t_irr : TYPE
        DESCRIPTION.
    t_atmbc : TYPE
        DESCRIPTION.
    v_atmbc : TYPE
        DESCRIPTION.

    '''

    
    grid = dict_PRD['grid']
    time_drying0 = dict_PRD['time_drying0']
    irr_days = dict_PRD['irr_days']
    flux = dict_PRD['flux']
    lg_PRD = dict_PRD['lg_PRD']

    
    x_min = max(grid["nodes_idxyz"][:, 1]) / 2
    x_max = max(grid["nodes_idxyz"][:, 1])
    y_min = min(grid["nodes_idxyz"][:, 2])
    y_max = max(grid["nodes_idxyz"][:, 2])

    nodes_xyz = grid["nodes_idxyz"]

    xmesh = grid["nodes_idxyz"][:, 1]
    ymesh = grid["nodes_idxyz"][:, 2]
    zmesh = grid["nodes_idxyz"][:, 3]

    HSPATM = 0
    IETO = 0

    # flux = 1.11111E-06
    totarea = 1  # 0.0

    sec_h = 3600
    days2sec = 24 * 3600



    time_drying0 = (time_drying0 * sec_h)  # days2sec # let the system dry out during 30days
    # irr_days = 1 # irrigate on left side during 10days
    # lg_PRD = 2 # 2 hours length of irrigation during the morning
    no_irr = 0
    t_irr = time_drying0  # initiate t_irr
    t_atmbc = [0]
    v_atmbc = [0]

    with open(os.path.join(workdir, project_name, "input/atmbc"), "w+") as atmbcfile:

        # write no irrigation during the first delta_drying0 days
        atmbcfile.write(
            str(HSPATM) + "\t" + str(IETO) + "\t" + "HSPATM" + "\t" + "IETO" + "\n"
        )
        atmbcfile.write(str(0) + "\t" + "TIME" + "\n")

        count_nmax = 0
        for i in range(int(grid["nnod3"])):
            if round(zmesh[i], 3) == round(max(zmesh), 3):
                count_nmax += 1
        print(count_nmax)

        # loop over the nodes of the mesh
        count = 0
        for i in range(int(grid["nnod3"])):
            if round(zmesh[i], 3) == round(max(zmesh), 3):
                # if i==max(range(int(grid['nnod3']))):
                if count == count_nmax:
                    # atmbcfile.write('0'.format('%f'))
                    atmbcfile.write(str(no_irr))
                else:
                    # atmbcfile.write('0'.format('%f')+ "\n")
                    atmbcfile.write(str(no_irr) + "\n")
            # atmbcfile.write('0'.format('%f')+ "\n")
            # atmbcfile.write(str(no_irr))

        # write irrigation once a day during 2h lasting 10 irr_days
        for k in range(irr_days):
            atmbcfile.write(str(t_irr) + "\t" + "TIME" + "\n")

            # loop over the nodes of the mesh
            count = 0
            for i in range(int(grid["nnod3"])):
                if round(zmesh[i], 3) == round(max(zmesh), 3):
                    count += 1
                    # loop over right or left side (odd or not)
                    if (k % 2) == 0:
                        if ((xmesh[i] > x_min) and (xmesh[i] < x_max)) and (
                            (ymesh[i] > y_min) and (ymesh[i] < y_max)
                        ):
                            # if count==count_nmax:
                            #     atmbcfile.write(str(flux/totarea))
                            # else:
                            atmbcfile.write(str(flux / totarea) + "\n")
                        else:
                            # if count==count_nmax:
                            #     atmbcfile.write(str(no_irr))
                            # else:
                            atmbcfile.write(str(no_irr) + "\n")

                    else:
                        if ((xmesh[i] > x_min) and (xmesh[i] < x_max)) and (
                            (ymesh[i] > y_min) and (ymesh[i] < y_max)
                        ):
                            # if count==count_nmax:
                            #     atmbcfile.write(str(no_irr))
                            # else:
                            atmbcfile.write(str(no_irr) + "\n")
                        else:
                            # if count==count_nmax:
                            #     atmbcfile.write(str(flux/totarea))
                            # else:
                            atmbcfile.write(str(flux / totarea) + "\n")

            t_atmbc.append(t_irr)
            t_irr += lg_PRD * sec_h
            v_atmbc.append(flux / totarea)

            # break irrigation during the rest of the day i.e. 24h -2h = 22h
            # atmbcfile.write("\n")
            atmbcfile.write(str(t_irr) + "\t" + "TIME" + "\n")
            t_atmbc.append(t_irr)
            # break during the resting hours
            count = 0
            for i in range(int(grid["nnod3"])):
                if round(zmesh[i], 3) == round(max(zmesh), 3):
                    count += 1
                    # if count==count_nmax:
                    #     atmbcfile.write(str(no_irr))
                    # else:
                    atmbcfile.write(str(no_irr) + "\n")

                    # atmbcfile.write(str(no_irr) +  "\n")

            v_atmbc.append(no_irr)
            t_irr += (24 - lg_PRD) * sec_h
            # t_atmbc.append(t_irr)
            # atmbcfile.write(str(no_irr) +  "\n")

        atmbcfile.close()

    if show == True:
        x_units = "sec"
        for key, value in kwargs.items():
            if key == "x_units":
                x_units = value
          
        pltCT.show_atmbc(
            t_atmbc, [v_atmbc, np.zeros(len(v_atmbc))], x_units=x_units)

    return t_irr, t_atmbc, v_atmbc
    
    
def ETp_synth(workdir,project_name,dict_ETp,show=False,**kwargs):
    
    '''
    https://plantmethods.biomedcentral.com/articles/10.1186/s13007-019-0409-9
    https://journals.ashs.org/hortsci/view/journals/hortsci/46/12/article-p1677.xml
    https://www.researchgate.net/publication/321734175_Root_growth_water_uptake_and_sap_flow_of_winter_wheat_in_response_to_different_soil_water_availability/figures?lo=1
    https://en.bio-protocol.org/e3190
    '''
    pass

    

        

def as_python_numbers(x):
    """Plain Python number(s) from numpy scalars / arrays / lists.

    pyCATHY writes the parm file with str(): with numpy >= 2 a numpy scalar is
    written as e.g. 'np.int64(255600)', which CATHY cannot read.
    """
    return np.asarray(x).tolist()


def feddes_table(feddes_param):
    """Feddes parameters (dict of one value or one list per vegetation class) as the
    table pyCATHY uses (rows = vegetation classes 1..n, 'Veg nb').

    The DA updates the table in place by row position (param_tables._set_feddes_value),
    which fails on a dict.
    """
    cols = {k: list(np.atleast_1d(as_python_numbers(v))) for k, v in feddes_param.items()}
    nveg = max(len(v) for v in cols.values())
    for k, v in cols.items():
        if len(v) == 1 and nveg > 1:
            cols[k] = v * nveg
    table = pd.DataFrame(cols, index=np.arange(1, nveg + 1))
    table.index.name = 'Veg nb'
    return table


STATE_UPDATE = 'St. var.'


def expand_update_names(list_update, list_pert):
    """Names of listUpdateParm as the keys pyCATHY really builds.

    The paper scenarios list 'ZROOT', 'PCREF' ...; pyCATHY now builds one key per
    vegetation class ('ZROOT0', 'ZROOT1' ...) and refuses names that were not built.
    A name that is not a built key is replaced by all the built keys '<name><digits>'
    (left as is when there is none, so that pyCATHY's check reports it).
    """
    built = [e['type_parm'] for e in list_pert]
    out = []
    for name in list_update:
        if STATE_UPDATE in str(name) or name in built:
            matches = [name]
        else:
            matches = [b for b in built
                       if b.startswith(name) and b[len(name):].isdigit()] or [name]
        out.extend(m for m in matches if m not in out)
    return out


def perturbate_scenario(simu, scenario, nens, **kwargs):
    """`perturbate.perturbate` for a paper scenario.

    Returns (list_pert, list_parm2update), listUpdateParm being mapped to the
    built keys (see expand_update_names) and then checked by pyCATHY.
    """
    from pyCATHY.DA import perturbate
    from pyCATHY.DA.scenario import check_update_parameters

    list_update = list(scenario.get('listUpdateParm', [STATE_UPDATE]))
    # build without the name check (done below, on the mapped names)
    list_pert = perturbate.perturbate(simu,
                                      {**scenario, 'listUpdateParm': [STATE_UPDATE]},
                                      nens, **kwargs)
    list_parm2update = expand_update_names(list_update, list_pert)
    check_update_parameters(list_pert, list_parm2update)
    return list_pert, list_parm2update


def make_mesh(simu):
    # print('!!!!!!!!make_mesh is redundant with make_mesh defined in the class! this should only be temporary!!!!!!!!')
    
    simu.run_preprocessor(verbose=True,
                       )
    
    simu.run_processor(IPRT1=3,
                       TRAFLAG=0,
                       verbose=True,
                       )
    
    simu.grid = out_CT.read_grid3d(os.path.join(simu.workdir,
                                                simu.project_name, 
                                                  'output', 'grid3d')
                                   )
    
    pass

def update_rhizo_inputs_from_solution(simu_DA, nb_of_days,solution,**kwargs):
    '''
    Update rhizotron simulation input parameters 
    '''
    # # MESH 
    # # *****
    
    # dem_synth=np.ones([9,10])*1e-3
    # dem_synth[-1,-1]=0.99e-3
    # zb = np.arange(0,0.5+0.1,0.05)
    # nstr=len(zb)-1
    # zr=list((np.ones(len(zb)))/(nstr))
    # simu_DA.update_prepo_inputs(delta_x=0.05,delta_y=0.003, DEM=dem_synth,
    #                           N=np.shape(dem_synth)[1],
    #                           M=np.shape(dem_synth)[0],
    #                           N_celle=np.shape(dem_synth)[0]*np.shape(dem_synth)[1],
    #                           nstr=nstr, zratio=zr,  base=max(zb),dr=0.05,show=True)
    # simu_DA.run_preprocessor(verbose=True,
    #                          KeepOutlet=False) #,show=True)
    # simu_DA.update_parm()
    # simu_DA.update_veg_map()
    # simu_DA.update_soil()
    #%%
    ynb = 9 # 9
    xnb = 10  # 10
    dx = 0.05 # 0.05
    dem_synth=np.ones([xnb,ynb])*1e-3
    dem_synth[-1,-1]=0.99e-3
    zb = np.linspace(0,0.5,15)

    # dem_synth=np.ones([9,10])*1e-3
    # dem_synth[-1,-1]=0.99e-3
    # zb = np.arange(0,0.5+0.1,0.05)
    nstr=len(zb)#-1
    zr=list((np.ones(len(zb)))/(nstr))
    
    # sum(zr)
    simu_DA.update_prepo_inputs(delta_x=dx,delta_y=0.003, DEM=dem_synth,
                              # N=np.shape(dem_synth)[0],
                              # M=np.shape(dem_synth)[1],
                              # N_celle=np.shape(dem_synth)[0]*np.shape(dem_synth)[1],
                              nstr=nstr, zratio=zr,  base=max(zb),
                              dr=dx,
                              show=True)

    # the veg map is checked against the DEM on disk: write it AFTER the DEM
    # (as in rhizo_ref_scenario_paper.py), not before (default 20x20 DEM)
    veg_map = solution['veg_map'] 
    simu_DA.update_veg_map(indice_veg=veg_map,
                           maxveg=int(np.max(veg_map)))  # MAXVEG is sticky in pyCATHY
    
    #%%
    simu_DA.run_preprocessor(verbose=True,
                              KeepOutlet=False) #,show=True)
    simu_DA.update_parm()
    simu_DA.update_soil()
    simu_DA.update_veg_map()

    make_mesh(simu_DA)
    
    if 'tobs' in kwargs:
        time_of_interest=kwargs['tobs']       
    else:
        time_of_interest = list(np.arange(0,nb_of_days*3600,3600))
    
    
    # INITIAL CONDITIONS
    # ******************
    # Unbiased scenario
    # -------------------------------
    simu_DA.update_ic(INDP=solution['INDP'],
                      IPOND=solution['IPOND'],
                      WTPOSITION=solution['WTPOSITION'],
                      pressure_head_ini=solution['pressure_head_ini']
                      )
    
    # biased scenario
    # -------------------------------
    # ATMBC CONDITIONS
    # ******************
    # simu_DA.update_atmbc(HSPATM=1,IETO=1,time=time_of_interest,
    #                   VALUE=np.ones(len(time_of_interest))*solution['forcing'],
    #                   show=True,x_units='hours') # just read new file and update parm and cathyH
    
    
    simu_DA.update_atmbc(HSPATM=1,IETO=1,time=time_of_interest,
                         netValue=list(solution['forcing']),
                         show=True,x_units='hours') # just read new file and update parm and cathyH
    

    """### 3- Boundary conditions"""
    
    simu_DA.update_nansfdirbc(no_flow=True,time=time_of_interest) # Dirichlet uniform by default
    simu_DA.update_nansfneubc(no_flow=True,time=time_of_interest) # Neumann (rain)
    simu_DA.update_sfbc(no_flow=True,time=time_of_interest)
    
    
    """### 4- Soil and roots inputs"""
    
    # Unbiased scenario
    # -------------------------------
    PERMX = PERMY = PERMZ = solution['PERMX']
    ELSTOR = solution['ELSTOR']
    POROS = solution['POROS']
    VGNCELL = solution['VGNCELL']
    VGRMCCELL = solution['VGRMCCELL']
    VGPSATCELL =  solution['VGPSATCELL']
    
    # biased scenario
    # -------------------------------
    # if 'Ks' in kwargs:
    #     PERMX = PERMY = PERMZ = kwargs['Ks']

    
    SoilPhysProp = {'PERMX':PERMX,'PERMY':PERMY,'PERMZ':PERMZ,
                    'ELSTOR':ELSTOR,'POROS':POROS,
                    'VGNCELL':VGNCELL,'VGRMCCELL':VGRMCCELL,'VGPSATCELL':VGPSATCELL}
    
    """We could also used the predefined Van-Genuchten function
    (located in cathy_utils) 
    to generate a set of soil physical properties"""
    
    #SoilPhysProp = utils.VanG()
    
    """The trick to defining a heterogeneous density of roots 
    into the 3d medium from a single plant, 
    we defined different vegetation areas which are independent 
    with varying root depth and Feddes parameters."""
    
    PCANA=solution['PCANA']       
    PCREF=solution['PCREF']
    PCWLT=solution['PCWLT']
    ZROOT=solution['ZROOT']
    PZ = solution['PZ']
    OMGC = solution['OMGC']
    
    # if 'ZROOT' in kwargs:
    #     ZROOT=[kwargs['ZROOT']]
        
    # if 'PCREF' in kwargs:
    #     PCREF=[kwargs['PCREF']]     
        
    FeddesParam = {'PCANA':PCANA,'PCREF':PCREF,'PCWLT':PCWLT,
                   'ZROOT':ZROOT,'PZ':PZ,
                   'OMGC':OMGC}
    
    # veg_map = np.ones([int(simu_DA.hapin['M']),int(simu_DA.hapin['N'])])
    
    if isinstance(solution['ZROOT'], float):
        solution['ZROOT'] = [solution['ZROOT']]
    
    # solution['veg_map']
    # if hasattr(solution,'veg_map'):
    # try:
    veg_map = solution['veg_map'] 
    # except:
        # pass
    # if len(solution['ZROOT'])>1:
    #     veg_map[:,[0,9]]=1
    #     veg_map[:,[1,8]]=2
    #     veg_map[:,[2,7]]=3
    #     veg_map[:,[3,6]]=4
    #     veg_map[:,[4,5]]=5
        
        
    simu_DA.update_veg_map(indice_veg=veg_map, show=True,
                           maxveg=int(np.max(veg_map)))
    
    """The choice of PMIN conditionne the switching condition"""
    
    pmin = solution['pmin']

    soil_zone_map = np.ones([int(simu_DA.hapin['M']),int(simu_DA.hapin['N'])])
    
    if isinstance(PERMX, float):
        PERMX = [PERMX]
        
    if len(PERMX)>1:
        # soil_zone_map[list(np.arange(5,10)),:]=2
        # soil_zone_map[list(np.arange(5,9)),:]=2
        soil_zone_map=solution['soil_zone_map']
        simu_DA.update_zone(soil_zone_map)

    simu_DA.update_soil(  PMIN=pmin,
                          SPP_map=SoilPhysProp,
                          FP_map=feddes_table(FeddesParam),
                          verbose=True
                        )
    
    # df_SPP, df_FP = simu_DA.read_inputs('soil')

    simu_DA.update_parm(TIMPRTi=as_python_numbers(time_of_interest),
                        TMAX=as_python_numbers(time_of_interest[-1]),
                        IPRT1=2)
    

    return simu_DA


def adjust_mesh_positionning(simuInfiltration,
                             mesh_OUT):
    ''' Adjust positionning between ERT and hydro mesh'''
    mesh_OUT = pv.read(mesh_OUT)
    # mesh_IN = simuInfiltration.read_outputs('grid3d')
    # swap y and z axis as CATHY and pg have different convention for axis
    # ------------------------------------------------------------------------    
    mesh2read = os.path.join(simuInfiltration.workdir, 
                             simuInfiltration.project_name, 
                             'vtk', 
                             simuInfiltration.project_name + '.vtk'
                             )
    meshCATHY = pv.read(mesh2read)
    mesh_OUT_new = mesh_OUT.copy()
        
    points = mesh_OUT.points.copy()
    mesh_OUT_new = mesh_OUT.copy()

    transform_matrix = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    transformed_points_meshOUT = np.dot(points, transform_matrix)
    transformed_points_meshOUT[:,1] =  transformed_points_meshOUT[:,1] - transformed_points_meshOUT[:,1].min()
    mesh_OUT_new.points = transformed_points_meshOUT
    
    plotter=pv.Plotter(off_screen=True)
    # plotter=pv.Plotter()
    plotter.add_mesh(meshCATHY, 
                      opacity=0.3,
                      color='blue'
                      )
    plotter.add_mesh(mesh_OUT_new, 
                      opacity=0.3,
                      color='red'
                      )
    plotter.show_grid()
    plotter.show()
    

    return mesh_OUT.points, mesh_OUT_new.points

#%% meshes interpolation

def plot_scatter_mesh_nodes(mesh_OUT,in_nodes_mod_m):
    

    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')

    ax.scatter(
                in_nodes_mod_m[:,0],
                in_nodes_mod_m[:,1],
                in_nodes_mod_m[:,2]
                )
    ax.scatter(
                np.array(mesh_OUT.points)[:,0],
                np.array(mesh_OUT.points)[:,1],
                np.array(mesh_OUT.points)[:,2]
                )
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    plt.show()
    
    
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')

    ax.scatter(
                in_nodes_mod_m[:,0],
                in_nodes_mod_m[:,1],
                in_nodes_mod_m[:,2]
                )
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')

    ax.scatter(
                np.array(mesh_OUT.points)[:,0],
                np.array(mesh_OUT.points)[:,1],
                np.array(mesh_OUT.points)[:,2]
                )
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    
    
    pass

# -------------------------------------------------------------------#
#%% Infitration DATA

def create_infitration(self, dirfiles):
    self.set_drippers(dirfiles)

    pass

def set_drippers(self, dirfiles, drip_pos="drippers.txt"):

    print(os.getcwd())
    if isinstance(drip_pos, str):
        self.drippers = np.loadtxt(
            os.path.join(self.project_name, dirfiles, drip_pos),
            skiprows=1,
            delimiter=",",
        )
    else:
        self.drippers = drip_pos

    # check drippers position against DEM
    self.hapin
    mesh_x_max = float(self.hapin["xllcorner"]) + float(
        self.hapin["delta_x"]
    ) * float(self.hapin["N"])
    mesh_y_max = float(self.hapin["yllcorner"]) + float(
        self.hapin["delta_y"]
    ) * float(self.hapin["M"])

    mesh_x = []
    for xx in range(int(self.hapin["N"])):
        mesh_x.append(
            float(self.hapin["xllcorner"]) + float(self.hapin["delta_x"]) * xx
        )

    mesh_y = []
    for yy in range(int(self.hapin["M"])):
        mesh_y.append(
            float(self.hapin["yllcorner"]) + float(self.hapin["delta_y"]) * yy
        )

    print(mesh_x)
    print(mesh_y)

    print(mesh_x_max)
    print(max(self.drippers[:, 0]))



    if mesh_x_max < max(self.drippers[:, 0]):
        print(
            "Error: max mesh_x="
            + str(mesh_x_max)
            + "; max dripper x pos="
            + str(max(self.drippers[:, 0]))
        )

    if mesh_y_max < max(self.drippers[:, 1]):
        print(
            "Error: max mesh_x="
            + str(mesh_y_max)
            + "; max dripper y pos="
            + str(max(self.drippers[:, 1]))
        )

    # for dd in self.drippers:
    #     dd==

    #  (A==B).all()

    self.drippers_nodes = []

    pass





def create_project_dir(args):

    path2prj ='rhizo_models'    
    scenarii = load_scenario(study=args.study)
    
    Snb = int(args.sc) # 3 # -1
    NENS = int(args.nens) #128 128*2
    open_loop_run = bool(args.openLoop)
    parallel = bool(args.parallel)
    DA_type = args.DAtype
    prj_name = list(scenarii)[Snb] 
    
    #%% Create new project dir to save DA results
    
    
    prj_name = (list(scenarii)[Snb] +
              '_F' + str(args.freq) +
              '_OL' + str(args.openLoop) +
              '_NENS' + str(args.nens) +
              '_DAtyp' + args.DAtype + 
              '_alpha' + str(args.damping) +
              '_DataErr' + str(args.dataErr) 
              )
    
    if 'inflation' in args.DAtype:
        prj_name += '_alpha' + str(args.damping)
    
    return prj_name, scenarii
    
    



def next_project_id(log_ids, path2prj='../data/'):
    """New project id: above every id of simuDAlog.csv AND every numeric project folder.

    Runs whose log line was dropped (e.g. smoke tests restore simuDAlog.csv) still own their
    folder; reusing that id would run a new DA inside another run's project."""
    ids = [int(i) for i in pd.to_numeric(pd.Series(list(log_ids)), errors='coerce').dropna()]
    if os.path.isdir(path2prj):
        ids += [int(d) for d in os.listdir(path2prj)
                if d.isdigit() and os.path.isdir(os.path.join(path2prj, d))]
    return max(ids, default=-1) + 1


def backup_simulog_DA(DAinputs,scenarii, Snb, path2prj='../data/'):

    DAinputs = vars(DAinputs)
    results_df = pd.read_csv('simuDAlog.csv',index_col=0)
    now = str(datetime.now())
    results_df_cols = DAinputs.keys()
    results_df_new = pd.DataFrame([DAinputs])
    results_df_new['sol_noise_level']= 0.05
    if 'ArchiePert' in scenarii[list(scenarii)[Snb]]['ref_scenario']:
        results_df_new['ArchiePert']= True
    else:
        results_df_new['ArchiePert']= False
    results_df_new['listUpdateParm']= ' '.join(scenarii[list(scenarii)[Snb]]['listUpdateParm'])
    results_df_new['ref_scenario']= scenarii[list(scenarii)[Snb]]['ref_scenario']

    # check if already exist
    cols2check = list(DAinputs.keys())
    for c in cols2check:  # new CLI options (e.g. seed): old lines have no value, so never match
        if c not in results_df.columns:
            results_df[c] = np.nan
    if 'fwdNoiseLevel' in results_df.columns:  # ... except the forward noise: pyCATHY's default 5 %
        results_df['fwdNoiseLevel'] = results_df['fwdNoiseLevel'].fillna(5.0)
    if 'locC' in results_df.columns:  # lines before -locC existed: no localisation
        results_df['locC'] = results_df['locC'].fillna(0.0)
    if 'noStateUpdate' in results_df.columns:  # lines before -noStateUpdate existed: states updated
        results_df['noStateUpdate'] = results_df['noStateUpdate'].fillna(0)
    if 'locType' in results_df.columns:  # lines before -locType existed: covariance localisation
        results_df['locType'] = results_df['locType'].fillna('corr')
    if 'dtmin' in results_df.columns:  # lines before -dtmin existed: 100 s
        results_df['dtmin'] = results_df['dtmin'].fillna(1e2)
    if 'capHead' in results_df.columns:  # lines before -capHead existed: no cap
        results_df['capHead'] = results_df['capHead'].fillna(1e9)
    values = results_df_new[cols2check].values
    print((results_df[cols2check] == values).T)    
    matching_index = results_df.index[(results_df[cols2check] == values).all(axis=1)].tolist()
    if len(matching_index)>0:
        now = str(datetime.now())  # str column (Arrow string dtype in pandas >= 3)
        results_df.loc[matching_index, 'datetime'] = now
        matching_index_id = results_df['id'][matching_index].values[0]
    else:
        print('not existing')
        results_df_new['datetime']=now
        results_df_new['id']=next_project_id(results_df['id'], path2prj)
        results_df = pd.concat([results_df,results_df_new],ignore_index=True)
        matching_index_id = results_df_new['id'].values[0]

    results_df.to_csv('simuDAlog.csv')

    return results_df, matching_index_id