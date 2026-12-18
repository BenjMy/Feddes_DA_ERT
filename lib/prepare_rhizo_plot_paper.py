#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 15 10:21:55 2022
@author: ben
"""
from pyCATHY.plotters import cathy_plots as pltCT
import matplotlib.pyplot as plt
import os
import numpy as np
import pickle

def fetch_results(id2sol,id2plot):
    
    sol_names = [

                 'model_het_root_PCREF4_Archie_ArchiePert0_f2',
                 'model_uni_root_PCREF4_Archie_ArchiePert0_f4_noise5',
                 'model_uni_root_PCREF4_Archie_ArchiePert0_f4_noise10',
                 'model_uni_root_PCREF4_Archie_ArchiePert0_f4_noise15',
                 'model_uni_root_PCREF4_Archie_f4_ArchiePert',
                 'model_het_root_PCREF4_Archie_ArchiePert0_f2',
                 'model_het_root_PCREF4_Archie_f4',

                 
                 ]
    prj_names = {
        
        
                        # ''''''''''''''''''''''''''''''''
                        # model_uni_root_PCREF4_Archie_f2
                        # ''''''''''''''''''''''''''''''''
                    0:
                    [
                        'uniroot_ic_PCREF_ZROOT_updPCREF_ZROOT_f2_F1_OL0_NENS32_DAtypenkf_Evensen2009_Sakov_alpha1_DataErr0.05',
                     ], 
                    
                        # ''''''''''''''''''''''''''''''''
                        # model_uni_root_PCREF4_Archie_ArchiePert0_f4_noise5
                        # ''''''''''''''''''''''''''''''''
                    1:
                    [
                        'uniroot_ic_f4_F1_OL0_NENS32_DAtypenkf_Evensen2009_Sakov_alpha1_DataErr0.05',
                        'uniroot_ic_PCREF_ZROOT_f4_F1_OL0_NENS32_DAtypenkf_Evensen2009_Sakov_alpha1_DataErr0.05',
                        'uniroot_ic_PCREF_ZROOT_updPCREF_ZROOT_f4_F1_OL0_NENS32_DAtypenkf_Evensen2009_Sakov_alpha1_DataErr0.05',
                        'uniroot_ic_PCREF_ZROOT_updPCREF_ZROOT_f4_F1_OL0_NENS64_DAtypenkf_Evensen2009_Sakov_alpha1_DataErr0.05',
                     ], 
                    
                    
                        # ''''''''''''''''''''''''''''''''
                        # model_uni_root_PCREF4_Archie_ArchiePert0_f4_noise10
                        # ''''''''''''''''''''''''''''''''
                    2:
                    [
                     ], 
                    
                    
                        # ''''''''''''''''''''''''''''''''
                        # model_uni_root_PCREF4_Archie_ArchiePert0_f4_noise15
                        # ''''''''''''''''''''''''''''''''
                    3:
                    [
                        'uniroot_ic_PCREF_ZROOT_f4_noise15_F1_OL0_NENS32_DAtypenkf_Evensen2009_Sakov_alpha1_DataErr0.05',
                        'uniroot_ic_PCREF_ZROOT_f4_noise15_F1_OL0_NENS32_DAtypenkf_Evensen2009_Sakov_alpha1_DataErr0.1',
                        'uniroot_ic_PCREF_ZROOT_f4_noise15_F1_OL0_NENS32_DAtypenkf_Evensen2009_Sakov_alpha1_DataErr0.15',
                     ], 
                    
                        # ''''''''''''''''''''''''''''''''
                        # model_uni_root_PCREF4_Archie_f4_ArchiePert
                        # ''''''''''''''''''''''''''''''''
                    4:
                    [
                        'uniroot_archie_ic_f4_withPert_F1_OL0_NENS32_DAtypenkf_Evensen2009_Sakov_alpha1_DataErr0.05',
                        'uniroot_archie_f4_a_por_rfluid_F1_OL0_NENS32_DAtypenkf_Evensen2009_Sakov_alpha1_DataErr0.05',
                        'uniroot_archie_f4_a_por_rfluid_withUpd_F1_OL0_NENS32_DAtypenkf_Evensen2009_Sakov_alpha1_DataErr0.05',
                     ], 

                        # ''''''''''''''''''''''''''''''''
                        # model_het_root_PCREF4_Archie_ArchiePert0_f2
                        # ''''''''''''''''''''''''''''''''
                    5:
                    [
                        'hetroot_f2_ic_PCREF_ZROOT_updPCREF_ZROOT_unbiased_mean_F1_OL0_NENS32_DAtypenkf_Evensen2009_Sakov_alpha1_DataErr0.05',
                     ], 
                    
                        # ''''''''''''''''''''''''''''''''
                        # model_het_root_PCREF4_Archie_f4
                        # ''''''''''''''''''''''''''''''''
                    6:
                    [
                        'hetroot_ic_f4_F1_OL0_NENS32_DAtypenkf_Evensen2009_Sakov_alpha1_DataErr0.05',
                        'hetroot_f4_ic_PCREF_ZROOT_unbiased_mean_F1_OL0_NENS32_DAtypenkf_Evensen2009_Sakov_alpha1_DataErr0.05',
                        'hetroot_f4_ic_PCREF_ZROOT_updPCREF_ZROOT_unbiased_mean_F1_OL0_NENS32_DAtypenkf_Evensen2009_Sakov_alpha1_DataErr0.05',
                        'hetroot_f4_ic_PCREF_ZROOT_updPCREF_ZROOT_unbiased_mean_F1_OL0_NENS32_DAtypenkf_Evensen2009_Sakov_alpha1_DataErr0.25',
                        
                        'hetroot_f4_ic_PCREF_ZROOT_updPCREF_ZROOT_unbiased_mean_F1_OL0_NENS32_DAtypenkf_analysis_inflation_alpha1_DataErr0.05_alpha1',
                        
                     ], 
                    
                }
    
    # Solution results 
    # ---------------------------------------------------------
    prj_name_sol = sol_names[id2sol]
    prj_name = prj_names[id2sol][id2plot]
    
    return prj_name, prj_name_sol


def unpickle_sol(path_2_sol,prj_name_sol):
    with open(os.path.join(path_2_sol, 
                            prj_name_sol, 
                            prj_name_sol + '.pkl'), 'rb') as f:
        solution_parm = pickle.load(f)   
        
        solution_parm['ks'] = solution_parm['PERMX']
        solution_parm['porosity'] = solution_parm['POROS']
    return solution_parm
    
def simu_plots(simu, ens_nb=[1], time=[0],**kwargs):
   
    for ens_i in ens_nb:
        for t in time:
            try:
                pltCT.show_vtk(unit='pressure',timeStep=t,
                                  notebook=False, 
                                  path=os.path.join(simu.workdir,simu.project_name,
                                                    'DA_Ensemble/cathy_' + str(ens_i) + '/vtk/'),
                                  savefig=True,
                                  **kwargs)
            
                pltCT.show_vtk(unit='saturation',timeStep=t,
                                  notebook=False, 
                                  path=os.path.join(simu.workdir,simu.project_name,
                                                    'DA_Ensemble/cathy_' + str(ens_i) + '/vtk/'),
                                  savefig=True,
                                  **kwargs)
            except:
                pass
    pass
    

def DA_plot_time_dynamic(df_DA,state,
                         nodes_of_interest,
                         solution=None,
                         obs2plot=None,
                         ax=None,
                         **kwargs):
    
    if ax == None:
        fig, ax = plt.subplots()

    pltCT.DA_plot_time_dynamic(df_DA,
                                state,
                                nodes_of_interest,
                                savefig=False,
                                legend=False,
                                ax=ax,
                                **kwargs
                                )
    
    if solution is not None:
        # time = df_DA['time'].unique()
        # shift= len(solution) - len(time[0:-1])
        # ax.plot(time[0:-1], solution.iloc[shift:len(time)+shift,
        #                                   nodes_of_interest[0]
        #                                   ],
        #          color='red',
        #          label='solution'
        #          )
        ax.plot(solution.index/3600, solution.iloc[:,
                                          nodes_of_interest[0]
                                          ],
                 color='red',
                 label='solution'
                 )
    
    ax2 = []
    if obs2plot:
        ax2 = ax.twinx()

    
    return plt, ax, ax2

def DA_plot_Archie(df_Archie,savefig=False,**kwargs):
    
    ax = pltCT.DA_plot_Archie(df_Archie,
                              savefig=False,
                              **kwargs)
    return ax    




def DA_plot_parm_dynamic_hist(parm = 'ks', 
                         dict_parm_pert={}, 
                         list_assimilation_times = [],
                         parm_solution=None,
                         savefig=False, 
                         **kwargs):

    ini_distribution=True 
    if 'ini_distribution' in kwargs:
        ini_distribution = kwargs['ini_distribution']
        
    if ini_distribution:
        ax = pltCT.DA_plot_parm_dynamic(parm = parm, 
                                         dict_parm_pert=dict_parm_pert, 
                                         list_assimilation_times = list_assimilation_times,
                                         savefig=False, 
                                         **kwargs)

        ax.set_title(parm)
        plt.show()
    
    

def DA_plot_parm_dynamic(parm = 'ks', 
                         dict_parm_pert={}, 
                         list_assimilation_times = [],
                         parm_solution=None,
                         savefig=False, 
                         **kwargs):
    
    
    if 'ax' in kwargs:
        ax = kwargs.pop('ax')
    else:
        fig, ax = plt.subplots()

    # else:

    pltCT.DA_plot_parm_dynamic_scatter(parm = parm, 
                                        dict_parm_pert=dict_parm_pert, 
                                        list_assimilation_times = list_assimilation_times,
                                        savefig=False, 
                                        ax=ax,
                                        **kwargs
                                             )
    
    if parm_solution is not None:
        ax.plot(np.arange(0,len(list_assimilation_times)),
                np.ones(len(list_assimilation_times))*parm_solution,
                color='r')
    ax.set_xticks(np.arange(0,len(list_assimilation_times), 3))

   
    savename = 'showDA_parm_dynamic'
    
    savepath = '.'
    if 'savepath' in kwargs:
        savepath = kwargs['savepath']
    
    # savefig = False
    # if savefig:
    #     fig.savefig(savepath + savename +'.png', dpi=300)
        
    # ax = pltCT.DA_plot_parm_dynamic_seaborn(parm = parm, 
    #                                          dict_parm_pert=dict_parm_pert, 
    #                                          list_assimilation_times = list_assimilation_times,
    #                                          savefig=False, 
    #                                          **kwargs)

    
    return ax


def DA_RMS(df_performance,sensorName,**kwargs):

    ax, plt = pltCT.DA_RMS(df_performance,sensorName,**kwargs)
    return plt


def nodes_of_interest(print_dict=True):
    
    nodes_of_interest = {
        
                            1: [
                                [
                                    [0.25,0,-0.05],
                                    [0.25,0,-0.15],
                                    [0.25,0,-0.25]
                                ],
                                [   
                                    [0,0,-0.15],
                                    [0.15,0,-0.15],
                                    [0.25,0,-0.15]
                                ]
                            ],
                            
                            2: [ 
                                    [0.25,0,-0.05],
                                    # [0.25,0,-0.15],
                                    [0.25,0,-0.35],
                            ],
                                
                            3: [
                                    [0.05,0,-0.05],
                                    [0.45,0,-0.05],
                            ],
                            
                                
                            4:  [
                                    [0.05,0,-0.15],
                                    [0.45,0,-0.15],
                            ],
        
                    }
    if print_dict:
        print(nodes_of_interest)
    return nodes_of_interest


def get_nodeofinterest(id=3):
    
    nodes_list = nodes_of_interest(print_dict=False)
    
    return nodes_list[id]