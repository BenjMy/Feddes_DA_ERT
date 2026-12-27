#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jun 25 16:30:17 2024
"""
from pyCATHY.cathy_tools import CATHY
from results_io import load_results, assimilation_times, ert_data_err
import pandas as pd
from prepare_rhizo_plot_paper import (
                                        unpickle_sol,
                                        nodes_of_interest,
                                        get_nodeofinterest,
                                    )
import matplotlib.pyplot as plt
from rhizo_scenarii.DA_scenarii_paper import load_scenario 
from pyCATHY.importers import cathy_outputs as out_CT


#%%



#%%
pathArchiePlot = '../data/rhizo_models_paper/ERT_fwd_sol_rhizo/model_uni_root_ArchiePert0.45_f1_noise5/'

Archie_simu_sol = pd.read_csv(pathArchiePlot+'Archie.csv')

fig, ax = plt.subplots(figsize=(5,4),
                       )
Archie_simu_sol.plot.scatter(x='sw',
                             y='rho_noise',
                             color='red',
                             ax=ax)
Archie_simu_sol.plot.scatter(x='sw',
                             y='rho',
                             ax=ax
                             )
ax.set_xlabel('SW (-)')
ax.set_ylabel('$\\rho$ ($\\Omega$.m)')

ax.grid(True, which='both', 
        linestyle='--', 
        linewidth=0.5)
plt.tight_layout()
plt.savefig('../results/Archie.png',
            dpi=400,
            bbox_inches='tight'
            )
            

#%%
path_2_sol = '../data/rhizo_models_paper/'
path2prj ='../data/'    
log_simu = pd.read_csv('simuDAlog.csv')
log_simu.columns

# Define the simulation index to plot
# ----------------------------------------
# id2plot = [8,9]
id2plot = [4,5]

# infer project name and reference modeling solution
# --------------------------------------------------
# log_simu.set_index('id',inplace=True)
prj_name_sol = log_simu['ref_scenario'].loc[id2plot]

SCENARII = []
for simu_i in id2plot:
    sc_nb = log_simu['sc'].iloc[simu_i]
    sc_keys = load_scenario(study=log_simu['study'].iloc[simu_i]).keys()
    scenario = load_scenario(study=log_simu['study'].iloc[simu_i])[list(sc_keys)[sc_nb]]
    SCENARII.append(scenario)

# scenario_df = 
# scenario.to_df()
# infer ref solution simulation parameters
# --------------------------------------------------

for prsol in prj_name_sol:
    solution_parm = unpickle_sol(path_2_sol,
                                 prsol
                                 )



RESULTS = []
PARMS = []
for simu_i in id2plot:
    # create a CATHY object
    # --------------------------------------------------
    simu = CATHY(
                dirName=path2prj, 
                prj_name=str(simu_i), 
                notebook=False
                )   
    RESULTS.append(load_results(simu))
    PARMS.append(RESULTS[-1]['dict_parm_pert'])


#%% Plot parm hist initial
import seaborn as sns

# PARMS[i]['ZROOT0']['ini_perturbation']

mosaic = 'abc'
fig, axs = plt.subplot_mosaic(mosaic,
                              layout='constrained',
                              figsize=(8,3),
                              # sharey=True,
                              )

xlabel_str = ['$|psi$_{ini} (m)$',
              '$Z_{root}$ (m)$',
              '$\Psi_{d}$ (m)$' 
              ]
k = 0

for parm_str, mo_i in zip(SCENARII[0]['per_name'],mosaic):
    # print(parm_str, mo_i)    
    
    if parm_str != 'ic':
        parm_str = parm_str + '0'
            
    for i in range(len(id2plot)):
            
        valhist = PARMS[i][parm_str]['ini_perturbation']
        axs[mo_i].hist(valhist,
                       density=True,
                       label=str(len(valhist)),
                       alpha=0.5,
                       )
        axs[mo_i].set_xlabel(xlabel_str[k])
        # sns.histplot(valhist,
        #              kde=True, 
        #              stat='density',
        #              # bins=12, 
        #              ax=axs[mo_i], 
        #              label=str(len(valhist)), 
        #              alpha=0.5)
    axs[mo_i].axvline(SCENARII[i]['per_nom'][k],
                    color='r',
                    linestyle='--'
                    )
    # axs[mo_i].axvline(SCENARII[i]['per_nom'][k]*SCENARII[i]['per_sigma'][k],
    #                 color='b',
    #                 linestyle='--'
    #                 )
    if k == 0:
        axs[mo_i].legend()
        axs[mo_i].set_ylabel('Density')

    for label, ax in axs.items():
        ax.annotate(
            label,
            xy=(0, 1), xycoords='axes fraction',
            xytext=(+0.5, -0.5), textcoords='offset fontsize',
            fontsize='medium', verticalalignment='top', fontfamily='serif',
           )
    k = k+1
    
fig.savefig('../results/hist_distribution_parm',
            dpi=400, 
            )

#%%
nodes_selected = get_nodeofinterest(2)

sol_names = [
            'model_uni_root_ArchiePert0_f1_noise5',
            'model_uni_root_ArchiePert0_f1_noise10',
            'model_uni_root_ArchiePert0.45_f1_noise5',
            'model_uni_root_withCompensation_ArchiePert0_f1_noise5',
            # 'model_het_root_ArchiePert0',

            ]

path_2_sol = '../data/rhizo_models_paper/'   
SIMU = []
DF_psi = []
DF_psw = []
for sn in sol_names:
    SIMU.append(CATHY(dirName=path_2_sol, 
                 prj_name=sn, 
                 notebook=True
                 ) 
                 )
    DF_psi.append(out_CT.read_psi(path_2_sol + sn + '/output/psi'))
    DF_psw.append(out_CT.read_sw(path_2_sol + sn + '/output/sw')[0])


labels =  ['$\Omega$ = 1', 
           '$\Omega$ = 0.75'
           ]
markers = ['solid','dashed']

grid3d=simu.read_outputs('grid3d')    

for node in nodes_selected:
    closest_idx, closest = simu.find_nearest_node(node,
                                                  grid3d=grid3d
                                                  ) 
    
    fig, axs = plt.subplots(2,1,sharex=True,
                            figsize=(6,3))
    for i, j in enumerate([0,3]):
        # DF_psi[j].index = DF_psi[j].index/3600
        time = DF_psi[j].index/3600
        valuePSI = DF_psi[j].loc[:,closest_idx]
        valueSW = DF_psw[j].loc[:,closest_idx]
        axs[0].plot(time,valuePSI,
                label=labels[i],
                color = 'k',
                linestyle = markers[i]
                )
        axs[1].plot(time,valueSW,
                label=labels[i],
                color = 'k',
                linestyle = markers[i]
                )
    axs[0].grid(True, which='both', 
            linestyle='--', 
            linewidth=0.5)
    axs[1].grid(True, which='both', 
            linestyle='--', 
            linewidth=0.5)
    axs[0].set_ylabel('$\Psi$ (m)')
    axs[1].set_ylabel('$SW$ (-)')
    # axs[0].set_xlabel('Time (h)')
    axs[1].set_xlabel('Time (h)')
    plt.legend()
    fig.savefig(f'../results/with_without_compensation{closest_idx[0]}.png',
                dpi=400, 
                bbox_inches='tight')



