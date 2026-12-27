#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Feb  7 19:16:01 2022

@author: ben
"""

from pyCATHY.cathy_tools import CATHY
from results_io import load_results, assimilation_times, ert_data_err
from pyCATHY.importers import cathy_outputs as out_CT
from pyCATHY.importers import cathy_inputs as in_CT
import pandas as pd

from pyCATHY.ERT import petro_Archie



import re

import os 
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from prepare_rhizo_plot_paper import (
                                        DA_plot_parm_dynamic,
                                        DA_RMS,
                                        DA_plot_time_dynamic,
                                        DA_plot_Archie,
                                        nodes_of_interest,
                                        get_nodeofinterest,
                                        unpickle_sol,
                                    )
                                      

import argparse


def get_cmd():
    parser = argparse.ArgumentParser(description='Process')
    # parser.add_argument('sc', type=int, help='scenario nb')
    #  #Feddes_irr, ref_scenario_irr_het_soil_f5, hetsoil_irr, Archie, Feddes_RWU
    # -------------------------------------------------------------------------------------------------------
    parser.add_argument('-idSimu','--idSimu', type=int, 
                        help='simu to plot', 
                        required=False, 
                        default=21
                        )
    args = parser.parse_args()

    return(args)


if __name__ == '__main__':
    
    # plt.close('all')
    args = get_cmd()  
    
    # read log table 
    # ----------------------------------------
    path_2_sol = '../data/rhizo_models_paper/'
    path2prj ='../data/'    
    # path2prj ='/media/ben/Backup_Ben/Feddes/data/'

    # log_simu = pd.read_csv('log_simu_done.csv')
    log_simu = pd.read_csv('simuDAlog.csv',index_col='id')
    # log_simu.rename(columns={log_simu.columns[0]: 'id'}, 
    #                 inplace=True
    #                 )
    # log_simu.set_index('id', 
    #                    inplace=True
    #                    )
    # log_simu.columns
    
    # Define the simulation index to plot
    # ----------------------------------------
    id2plot = args.idSimu
    
    # infer project name and reference modeling solution
    # --------------------------------------------------
    # log_simu.set_index('id',inplace=True)
    prj_name_sol = log_simu['ref_scenario'].loc[id2plot]
    
    # infer ref solution simulation parameters
    # --------------------------------------------------
    solution_parm = unpickle_sol(path_2_sol,
                                 prj_name_sol
                                 )

    #%%
    # create a CATHY object
    # --------------------------------------------------
    simu = CATHY(dirName=path2prj, 
                 prj_name=str(args.idSimu), 
                 notebook=False
                 )
    
    #%%

    # Load results of the DA saved in a pickle file
    # --------------------------------------------------
    try:
        results = load_results(simu)
    except:
        # log_simu['full_run'].loc[id2plot] = False
        # log_simu.to_csv('log_simu_done.csv',index=False)
        raise ValueError('can''t import pkl simu file')
    #%%
    print('NbEns:' + str(max(results['df_DA'].Ensemble_nb.unique())+1))
    print('DataErr:' + str(ert_data_err(results)))
    print('ParmPert:' + str(results['dict_parm_pert'].keys()))
    # print('Freq:' + str(list(results['dict_parm_pert']['PCREF0'].keys())[-1]))
    print('prj_name_sol:' + prj_name_sol)
    
    # stop
    #%%
    
    # Read state values, atmbc and grid for the solution
    # --------------------------------------------------
    df_psi_sol = out_CT.read_psi(path_2_sol + prj_name_sol + '/output/psi')
    df_sw_sol, _ = out_CT.read_sw(path_2_sol + prj_name_sol + '/output/sw')
    df_atmbc,_,_= in_CT.read_atmbc(os.path.join(simu.workdir,
                                 simu.project_name,
                                 'DA_Ensemble/cathy_origin/input/atmbc'))
    # grid3d=out_CT.read_grid3d(os.path.join(simu.workdir,
    #                              simu.project_name)  
    #                          )
    grid3d=simu.read_outputs('grid3d')
    
    # Plot reference (solution) atmbc
    # --------------------------------------------------
    fig = plt.figure()
    ax = fig.add_subplot()
    tass = np.arange(0,len(df_atmbc['time']))
    ax.bar(tass,
            df_atmbc['value'].to_numpy(), 
            color='k',label='ETp',
            )
    ax.set_ylabel('ETp (mm/h)')
    ax.grid(True)
    #plt.show()
    



    #%%  search errors
    # --------------------------------------------------
   
    err = results['df_DA'].set_index(['time','Ensemble_nb'])
    err[err['analysis'].isna()]


    #%%  fill out the log csv
    # --------------------------------------------------

    if len(np.unique(results['df_DA']['time'])) == len(df_atmbc['time']):
        log_simu['full_run'].loc[id2plot] = True
    # len((err.xs(len(df_atmbc['time']),0)['rejected']==1))/len(np.unique(results['df_DA']['Ensemble_nb']))
    
    #%%  Parameters dynamic
    # --------------------------------------------------

    
    # Equivalent nomenclature
    # --------------------------------------------------
    solution_parm['ks'] = solution_parm['PERMX']
    solution_parm['porosity'] = solution_parm['POROS'] * sum('porosity' in key for key in results['dict_parm_pert'].keys())
    log = False
    
    
    # Loop through perturbated parameters keys and plot their time dynamic
    # --------------------------------------------------------------------
    for l in results['dict_parm_pert'].keys():
        print(l)

        if l in ['St. var.','ic']:
            pass
        else:
            
            fig, ax = plt.subplots(figsize=(5,3))
            plt.tight_layout()
            if hasattr(results['dict_parm_pert'], 'update'):
                # try:
                lsplit = re.split('(\d+)', l)
                if len(lsplit)>1:
                    parm_solution = solution_parm[lsplit[0]][int(lsplit[1])]
                else:
                    parm_solution = solution_parm[lsplit[0]]
                
                if 'ks' in l:
                    log = False
    
                DA_plot_parm_dynamic(l, 
                                    results['dict_parm_pert'],
                                    # list_assimilation_times = list(results['df_DA']['time'].unique()),
                                    list_assimilation_times = np.arange(0,len(results['df_DA']['time'].unique()),6),
                                    parm_solution=parm_solution,
                                    log=log,
                                    ax=ax
                                    )
                # except:
                #     pass
            
            print('x'*30)
            print(os.getcwd())
            savepath = os.path.join(simu.workdir,
                                    simu.project_name, 
                                    l + '.png')
            print(savepath)
            fig.savefig(savepath, 
                        bbox_inches = 'tight',
                        dpi=400
                        )

        
    # df_sw_sol.loc[:,325].plot()
    # df_sw_sol.loc[:,1315].plot()
    
    #%%  State variable time dynamic
    # --------------------------------------------------

    os.chdir(os.path.join(simu.workdir,
                                 simu.project_name)  
             )      

    # choose the nodes of interest within the dict
    # --------------------------------------------
    nodes_of_interest()
    nodes_selected = get_nodeofinterest(2)
    
    mosaic = "abc"
    mosaic_plot = mosaic[0:len(nodes_selected)]
    
    labels_y = ['$\Psi$ [m]','$SW$ [-]']    
    # Plot state psi and sw for each nodes selected
    # --------------------------------------------
    for k, s in enumerate(['psi','sw']):

        fig = plt.figure(figsize=(6,len(nodes_selected)),
                         constrained_layout=True,
                         )
        axs = fig.subplot_mosaic(mosaic_plot,
                                 sharey=True)
    
        if 'psi' in s:
            df_sol = df_psi_sol
        else:
            df_sol = df_sw_sol

    
        for axzip, node  in zip(axs.items(), nodes_selected):
            
            # Choose nodes
            closest_idx, closest = simu.find_nearest_node(node,
                                                          grid3d=grid3d
                                                          )
            # print(closest_idx)

            results_DA_selected = results['df_DA']
            plt, ax, ax2 = DA_plot_time_dynamic(results_DA_selected,
                                                 state=s,
                                                 nodes_of_interest=closest_idx,
                                                 solution=df_sol,
                                                 obs2plot=[],
                                                 ax=axzip[1],
                                                 )
            trans = mtransforms.ScaledTranslation(-20/72, 7/72, fig.dpi_scale_trans)
            axzip[1].text(0.0, 1.0, axzip[0], transform=axzip[1].transAxes + trans,
                    fontsize='medium', va='bottom', fontfamily='serif')
            axzip[1].set_title(f'{str(np.around(closest[0][2]*100,0))}cm',
                               fontsize=10)
            ax.grid()

        
        
        lines, labels = axzip[1].get_legend_handles_labels()
        
        if sum(results_DA_selected['OL']==1)!=0:
            good_indices = [3,4,7,8]
        else:
            good_indices = [3,4]

        linessel = [lines[i] for i in good_indices]
        labelssel = [labels[i] for i in good_indices]
        # ax.legend(linessel, labelssel,  
        #           # bbox_to_anchor=(1.05, 1), 
        #           bbox_to_anchor=(0.2, 1), 
        #           loc='upper left'
        #           )
        axs['a'].set_ylabel(labels_y[k])
        # plt.legend(handles=[p1, p2], title='title', bbox_to_anchor=(1.05, 1), loc='upper left', prop=fontP)
        # axzip[1].legend(['Ens. spread',None,[],'OL', [], [], 'Sol'])
        # axzip[1].legend(['Ens. spread',None,[],'OL', [], [], 'Sol'])
        # axzip[1].legend()
        # https://blog.rtwilson.com/easily-hiding-items-from-the-legend-in-matplotlib/
        
        print('y'*30)
        print(os.getcwd())
        savename = 'showDA_dynamic' + s
        fig.savefig(savename +'.png', dpi=300)
    
    #%% Performance
    # --------------------------------------------------
    fig, axs = plt.subplots(2)
    DA_RMS(results['df_performance'],'ERT',ax=axs)
    # log_simu['RMS_final'].loc[id2plot] = results['df_performance']['RMSE_avg'].loc[-1]    
    fig.savefig('performance.png', dpi=300)

    #%% Hydrological model results
    # --------------------------------------------------
    # simu_plots(simu, ens_nb=[1], time=[0,60],clim=[0.20,0.45])

        
    #%%  Archie
    # --------------------------------------------------

    # plot saturation = f(ER converted) for all ensembles
    # --------------------------------------------------
    # results['Archie'].keys()
    # results['Archie'].ens_nbi
    # results['Archie'].time
    
    if 'Archie' in results.keys():
        # ax.scatter(df_Archie["sw"], df_Archie["ER_converted"])
        fig, ax = plt.subplots(constrained_layout=True)
        DA_plot_Archie(results['Archie'],ax=ax)
        fig.savefig('ResultArchie.png', dpi=300)
    
        # plot archie porosity ensemble values at time 0  
        # --------------------------------------------------
        Archie_df = results['Archie']
        Archie_df_t0 = Archie_df[Archie_df['time']==0]
        
        fig = plt.figure(constrained_layout=True)
        ax = Archie_df[Archie_df['time']==0].plot.scatter(x='ens_nb', y='porosity')
        
        fig.savefig('Archie_df.png', dpi=300)

    
    #%%  Archie 2
    # --------------------------------------------------
    if 'Archie' in results.keys():

        # fig = plt.figure()
        # ax = fig.add_subplot()
    
        # Convert solution saturation to predicted ER
        # --------------------------------------------------
        ER_converted_ti_sol = petro_Archie.Archie_rho_DA(rFluid_Archie=solution_parm['rFluid_Archie'], 
                                                    # sat = [np.hstack(df_sw_sol)],
                                                    sat = [df_sw_sol],
                                                    porosity=solution_parm['POROS'], 
                                                    a_Archie=solution_parm['a_Archie'], 
                                                    m_Archie=solution_parm['m_Archie'],
                                                    n_Archie=solution_parm['n_Archie'],
                                                    pert_sigma_Archie=[0])
        
        # Convert solution saturation to predicted ER with Archie perturbation
        # ---------------------------------------------------------------------
        ER_converted_ti_sol_noise = petro_Archie.Archie_rho_DA(rFluid_Archie=solution_parm['rFluid_Archie'], 
                                                    # sat = [np.hstack(df_sw_sol)],
                                                    sat = [df_sw_sol],
                                                    porosity=solution_parm['POROS'], 
                                                    a_Archie=solution_parm['a_Archie'], 
                                                    m_Archie=solution_parm['m_Archie'],
                                                    n_Archie=solution_parm['n_Archie'],
                                                    pert_sigma_Archie=solution_parm['pert_sigma_Archie'])
    
    #%%

        fig, ax = plt.subplots(1)
        ax.scatter(df_sw_sol,ER_converted_ti_sol_noise,color='grey', marker='.', label='solution + Gaussian noise') #, alpha=0.01)
        ax.scatter(df_sw_sol,ER_converted_ti_sol,color='red', marker='*', label='solution', alpha=0.3)
        
        t_selec = 70
        Archie_df_selec_DA = Archie_df.loc[Archie_df['time'].isin([70])]
    
        sc1 = ax.scatter(x=Archie_df_selec_DA['sw'], y=Archie_df_selec_DA['ER_converted'],label='DA t:' + str(t_selec),
                                    c= Archie_df_selec_DA['time'], cmap='jet')
        # cb = plt.colorbar(sc1)
        # cb.set_label('Assimilation time')
        ax.legend()
    
    #%%
    
        # Plot solution without against with noise (grey)
        # ---------------------------------------------------------------------
        ax.scatter(df_sw_sol,ER_converted_ti_sol,color='red', marker='*', label='solution', alpha=0.3)
        ax.scatter(df_sw_sol,ER_converted_ti_sol_noise,color='grey', marker='.', label='solution + Gaussian noise', alpha=0.01)
        
        # Select 4 assimilation times and get the ER converted data
        # ---------------------------------------------------------------------
        # Archie_df_selec = Archie_df.set_index(['time', 'ens_nb', 'OL'])
        Archie_df_selec = Archie_df
        Archie_df_selec_DA = Archie_df.loc[Archie_df['time'].isin([0,5,10,15])]
    
        # Archie_df_selec_OL = Archie_df_selec.xs(1,level='OL')
        # Archie_df_selec_DA = Archie_df_selec.xs(0,level='OL')
        # Archie_df_selec_DA = Archie_df_selec.xs((0,[0,5,10]),level=('OL','time'))
        # Archie_df_selec_DA = Archie_df.loc[Archie_df['time'] = [0,5,10]]
    
        # Plot 4 assimilation times Archie relationship
        # ---------------------------------------------------------------------
        sc1 = ax.scatter(x=Archie_df_selec_DA['sw'], y=Archie_df_selec_DA['ER_converted'],label='DA',
                                    c= Archie_df_selec_DA['time'], cmap='jet')
        cb = plt.colorbar(sc1)
        cb.set_label('Assimilation time')
        ax.legend()
        
    
        # Add legend
        # ---------------------------------------------------------------------
        archieParms = ['rFluid_Archie', 'porosity', 'a_Archie', 'm_Archie', 'n_Archie']
        ant_str = ''
        for ss in archieParms:
            ant_str += ss + ':' + str(solution_parm[ss]) + '\n'
            
        fig.savefig('Archie.png', dpi=300)

                
    #%% save log file with new attributes
    # log_simu.to_csv('./log_simu_done.csv',index=False)

    #%%
    from rich.pretty import pprint    
    pprint(log_simu.loc[id2plot])

