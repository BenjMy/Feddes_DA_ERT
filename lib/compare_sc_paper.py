#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 15 10:19:37 2022
@author: ben
"""

import pandas as pd
import matplotlib.pyplot as plt
import pyCATHY 
from pyCATHY.cathy_tools import CATHY
from pyCATHY.cathy_utils import dictObs_2pd

from pyCATHY.importers import cathy_outputs as out_CT
from pyCATHY.importers import cathy_inputs as in_CT
from pyCATHY.ERT import petro_Archie
from prepare_rhizo_plot_paper import (
                                        fetch_results, 
                                        DA_plot_parm_dynamic,
                                        DA_plot_parm_dynamic_hist,
                                        DA_RMS,
                                        DA_plot_time_dynamic,
                                        DA_plot_Archie,
                                        get_nodeofinterest,
                                        unpickle_sol,
                                    )
import os
import re
import matplotlib.transforms as mtransforms
import numpy as np
from matplotlib.pyplot import cm

from numpy import matlib

import argparse

figpath = '../results/'

def get_cmd():
    parser = argparse.ArgumentParser(description='Process')
    # parser.add_argument('sc', type=int, help='scenario nb')
    #  #Feddes_irr, ref_scenario_irr_het_soil_f5, hetsoil_irr, Archie, Feddes_RWU
    # -------------------------------------------------------------------------------------------------------
    # parser.add_argument('-idSimus','--idSimus', nargs='+', help='simu to plot and compare', required=False, 
    #                     default=[4,5,6])
    parser.add_argument('-idSimus','--idSimus', 
                        nargs='+', 
                        help='simu to plot and compare', 
                        required=False, 
                        default=[3,4],
                        # default=[7,8,9,11])
                        # default=[16]
                        )
    args = parser.parse_args()

    return(args)

#%%

def merge_results():
    # read log file and pickle file to get the results and merge 
    # ---------------------------------------------------------
    
    
    simuNames = []
    simuNames_sols = []
    solution_parms = []
    results = []
    df_psi_sols = []
    df_sw_sols = []
    df_atmbcs = []
    
    # log_simu.set_index('id',inplace=True)

    for sci in id2plot:
        # infer project name and reference modeling solution
        # --------------------------------------------------
        simuName = str(log_simu.index[sci])
        simuName_sol = log_simu['ref_scenario'].iloc[sci]
        
        # infer ref solution simulation parameters
        # --------------------------------------------------
        solution_parm = unpickle_sol(path_2_sol,
                                     simuName_sol
                                     )


        simuNames.append(simuName)
        simuNames_sols.append(simuName_sol)
        solution_parm = unpickle_sol(path_2_sol,simuName_sol)
        solution_parms.append(solution_parm)
        
        # create a CATHY object to read results
        # ----------------------------------------------
        print(simuName)
        path2prj ='../data/'    
        # path2prj ='/media/ben/Backup_Ben/Feddes/data/'

        simu = CATHY(dirName=path2prj, 
                     prj_name=simuName
                     ) 
        test = simu.load_pickle_backup()
        
        results.append(simu.load_pickle_backup())
        
        # read pressure heads and stack
        df_psi_sols.append(out_CT.read_psi(path_2_sol + simuName_sol + '/output/psi'))
        
        # read saturation water and stack
        sw_tmp, _ = out_CT.read_sw(path_2_sol + simuName_sol + '/output/sw')
        df_sw_sols.append(sw_tmp)
        
        # read atmbc and stack
        atmbc, _, _ = in_CT.read_atmbc(os.path.join(simu.workdir,
                                     simu.project_name,
                                     'DA_Ensemble/cathy_origin/input/atmbc')
                                       )
        df_atmbcs.append(atmbc)
        
    # grid3d=in_CT.read_grid3d(simuName)    
    # os.chdir('../')
    return     ( 
                simu,
                simuNames, 
                simuNames_sols, 
                solution_parms, 
                results, 
                df_psi_sols, 
                df_sw_sols,
                df_atmbcs
                )
                
        

#%% Performance

def create_legend(id2plot):
    
    nens_list = log_simu['nens'].iloc[id2plot]
    sol_noise_level = log_simu['sol_noise_level'].iloc[id2plot]
    dataErr = log_simu['dataErr'].iloc[id2plot]
    
    # if 'Archie' in simuName_sol:
    Archie_pert = log_simu['ArchiePert'].iloc[id2plot]

    # log_simu.keys()
    # for i in range(len(id2plot)):
    legend_list = [ 'N:' + str(nens_list[id2plot[i]]) + 
                   ' Model err:' + str(sol_noise_level[id2plot[i]]) +
                   ' Data err:' + str(dataErr[id2plot[i]]) +
                   ' Arch pert:' + str(Archie_pert[id2plot[i]])
                   for i in range(len(id2plot))
                   ]
    return legend_list
    
    
def plot_performance(id2plot): 
    
    # results[0]['df_performance']
    # results[1]['df_performance']
    # ri = 1
    fig, ax = plt.subplots(2,1)
    for ri in range(len(results)):
        
        obs_pd = dictObs_2pd(results[ri]['dict_obs'])
        list_assimilation_times = obs_pd.index.get_level_values('assimilation time').to_list()
        results[ri]['df_performance'].time = list_assimilation_times
        
        DA_RMS(results[ri]['df_performance'],'ERT',ax=ax,
               # start_date=
               # atmbc_times
               )
        ax[0].set_ylabel('$RMSE_{ERT}$')
        ax[1].set_ylabel('$NRMSE_{ERT}$')
    # DA_RMS(results[1]['df_performance'],'ERT',ax=ax)
        if ri < len(results):
            ax[0].legend('')
    # DA_RMS(results[2]['df_performance'],'ERT',ax=ax)
    
    # Remove legend from all subplots
    for axi in ax.flatten():
        legend = axi.get_legend()
        if legend is not None:
            legend.remove()
        

    legend_list = create_legend(id2plot)
    
    plt.legend(legend_list)
    # ax[1].legend(legend_list,bbox_to_anchor=(1.05, 1), loc='upper left')   
    fig.savefig(figpath + str(id2plot) + 'performance.png', dpi=300)


#%%  Parameters dynamic
def plot_parm_dynamic(id2plot):
    
        # atmbc, _, _ = in_CT.read_atmbc(os.path.join(simu.workdir,
        #                              simu.project_name,
        #                              'DA_Ensemble/cathy_origin/input/atmbc')
        #                                )
        
        # results[1]['df_DA'].keys()
        # results[i]['dict_obs']
        
        

        log = False
        legend_list = create_legend(id2plot)

        for l in results[0]['dict_parm_pert'].keys():
            if len(results[0]['meta_DA']['listUpdatedparm'])>1:
                print(l)
                if l in ['ic']:
                    print('ic')
                else:
                    colors = ['r','b']
                    fig, axs = plt.subplots(len(id2plot),1, sharey=True,
                                            sharex=False)


                    for i in range(len(id2plot)):
                        
                            if len(id2plot)==1:
                                axi_selec = axs
                            else:
                                axi_selec = axs[i]
                            
                            if hasattr(results[i]['dict_parm_pert'], 'update'):
                                lsplit = re.split('(\d+)', l)
                                if len(lsplit)>1:
                                    parm_solution = solution_parms[i][lsplit[0]][int(lsplit[1])]
                                else:
                                    parm_solution = solution_parms[i][lsplit[0]]
                                if 'ks' in l:
                                    log = False
                                
                                obs_pd = dictObs_2pd(results[i]['dict_obs'])
                                list_assimilation_times = obs_pd.index.get_level_values('assimilation time').to_list()

                                # idass = list(np.arange(0,len(results[i]['df_DA']['time'].unique()),2))
                                DA_plot_parm_dynamic(l, 
                                                    results[i]['dict_parm_pert'],
                                                    list_assimilation_times = list_assimilation_times,
                                                    parm_solution=parm_solution,
                                                    savefig=True,
                                                    log=log,
                                                    ax=axi_selec,
                                                    color='k'
                                                    )
                                nens_list = log_simu['nens'].iloc[id2plot[i]]
                                if i != len(id2plot):
                                    axi_selec.get_xaxis().set_ticks([])
                                    axi_selec.set_xlabel('')

    
                                axi_selec.legend([legend_list[i]])
                                
                    fig.savefig(figpath + str(id2plot) + 'Assimilation_subplots_' + l +'.png', dpi=300)
        
        
        for l in results[0]['dict_parm_pert'].keys():

            if l in ['ic']:
                print('ic')
            else:
                fig, axs = plt.subplots(2,1)
                for i in range(len(id2plot)):
                    if hasattr(results[0]['dict_parm_pert'], 'update'):
                        lsplit = re.split('(\d+)', l)
                        if len(lsplit)>1:
                            parm_solution = solution_parms[i][lsplit[0]][int(lsplit[1])]
                        else:
                            parm_solution = solution_parms[i][lsplit[0]]
                    DA_plot_parm_dynamic_hist(l, 
                                          results[i]['dict_parm_pert'],
                                          list_assimilation_times =[1,40,71],
                                          parm_solution=parm_solution,
                                          savefig=False,
                                          log=log,
                                          ax=axs[i],
                                          # color='r'
                                          )
#%%  state variables dynamic


def plot_psi_sw_dynamic(simu,id2plot, id_node=2):

    nodes_of_interest = get_nodeofinterest(id_node)
    color=iter(cm.rainbow(np.linspace(0,1,len(results))))
    
    
    for s in ['psi','sw']:
        
        fig = plt.figure(figsize=(9,len(nodes_of_interest)),constrained_layout=True)
        mosaic = "ABC"
        mosaic_plot = mosaic[0:len(nodes_of_interest)]
        axs = fig.subplot_mosaic(mosaic_plot,sharey=True)
        colors = ['b','y','grey']
        for i in range(len(results)):
            # os.chdir(figpath+simuNames[i])      
            # c=next(color)
            colors_minmax=colors[i]
    
            if 'psi' in s:
                df_sol = df_psi_sols[i]
            else:
                df_sol = df_sw_sols[i]
                
           
            for axzip, node  in zip(axs.items(), nodes_of_interest):
                
                
                
                # Choose nodes
                closest_idx, closest = simu.find_nearest_node(node)
                results_DA_selected = results[i]['df_DA']
                _ , ax, ax2 = DA_plot_time_dynamic(results_DA_selected,
                                                     state=s,
                                                     nodes_of_interest=closest_idx,
                                                     solution=df_sol,
                                                     obs2plot=[],
                                                     ax=axzip[1],
                                                     colors_minmax=colors_minmax,
                                                     )
                trans = mtransforms.ScaledTranslation(-20/72, 7/72, fig.dpi_scale_trans)
                axzip[1].text(0.0, 1.0, axzip[0], transform=axzip[1].transAxes + trans,
                        fontsize='medium', va='bottom', fontfamily='serif')
                axzip[1].set_title('['+
                                   str(np.around(closest[0][0],2)) + ';' +
                                   str(np.around(closest[0][1],2)) + ';' +
                                   str(np.around(closest[0][2],2)) + ']')
                ax.grid()

            
            
            lines, labels = axzip[1].get_legend_handles_labels()
            
            if sum(results_DA_selected['OL']==1)!=0:
                good_indices = [3,4,7,8]
            else:
                good_indices = [3,4]

            linessel = [lines[i] for i in good_indices]
            labelssel = [labels[i] for i in good_indices]
            ax.legend(linessel, labelssel,  bbox_to_anchor=(1.05, 1), loc='upper left')
            # plt.legend(handles=[p1, p2], title='title', bbox_to_anchor=(1.05, 1), loc='upper left', prop=fontP)
            # axzip[1].legend(['Ens. spread',None,[],'OL', [], [], 'Sol'])
            # axzip[1].legend(['Ens. spread',None,[],'OL', [], [], 'Sol'])
            # axzip[1].legend()
            # https://blog.rtwilson.com/easily-hiding-items-from-the-legend-in-matplotlib/
            
            # savename = 'showDA_dynamic' + s
        savename = figpath + 'showDA_dynamic' + s + 'id' + str(id2plot) +'.png'
        fig.savefig(savename, dpi=300)
            
            
            
            
                
                
                
                
                
                
                
        #         # Choose nodes
        #         # grid3d = grid3d.grid
        #         closest_idx, closest = simu.find_nearest_node(node)
        #         results_DA_selected = results[i]['df_DA']
                
        #         # create new column
        #         results_DA_selected['err_' + s] = ''
        #         if len(df_sol)<len(list(results_DA_selected['time'].unique())):
        #             cond = results_DA_selected.time > len(list(results_DA_selected['time'].unique()))
        #             results_DA_selected = results_DA_selected.drop(results_DA_selected[cond].index)
                
        #         key2plot = 'sw_bef_update_'
        #         if 'psi' in s:
        #             key2plot = 'psi_bef_update'
    
        #         for ind, t in enumerate(list(results_DA_selected['time'].unique())):
        #             sol_ens = np.hstack(np.matlib.repmat(df_sol[ind],len(results_DA_selected['Ensemble_nb'].unique()),1))
        #             time_cond = results_DA_selected['time']==t
        #             results_DA_selected['err_' + s][time_cond] = results_DA_selected[time_cond][key2plot]-sol_ens
                
                
        #         results_DA_selected.plot.scatter(x='time',y='err_' + s,ax=axzip[1], label=str(i))
    
        # # axzip[1].legend()
        # savename = 'showDA_dynamic' + s
        # fig.savefig(savename +'.png', dpi=300)
            

#%%
if __name__ == '__main__':
    
    args = get_cmd()  
    
    
    # read log table 
    # ----------------------------------------
    path_2_sol = '../data/rhizo_models_paper/'
    # path2prj ='../data/'    
    path2prj ='/media/ben/Backup_Ben/Feddes/data/'

    # log_simu = pd.read_csv('log_simu_done.csv')
    log_simu = pd.read_csv('simuDAlog.csv',index_col='id')
    
    # Define the simulation index to plot
    # ----------------------------------------
    # id2plot = args.idSimus 
    id2plot = [int(ids) -1 for ids in args.idSimus]
    # id2plot[0]
    # list_update_parm = ['ks','ZROOT','PCREF','ic', 'a_Archie', 'rFluid_Archie',
    #                     'n_Archie','m_Archie']
    
    list_update_parm = ['ks','ZROOT','PCREF','ic', 'a_Archie', 'rFluid_Archie',
                        'n_Archie','m_Archie']
    
    ( 
     simu,
     simuNames, 
     simuNames_sols, 
     solution_parms, 
     results, 
     df_psi_sols, 
     df_sw_sols,
     df_atmbcs
               ) = merge_results()
    
    
    #%% plot performance 
    plot_performance(id2plot)

    #%% plot parm dynamic
    # test
    plot_parm_dynamic(id2plot)

    #%% plot psi sw dynamic
    # test
    plot_psi_sw_dynamic(simu,id2plot,id_node=2)
        
        

    