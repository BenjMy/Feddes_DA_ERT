#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jun 15 10:19:37 2022
@author: ben
"""

import matplotlib.pyplot as plt
import pyCATHY 
from pyCATHY.cathy_tools import CATHY
from pyCATHY.importers import cathy_outputs as out_CT
from pyCATHY.importers import cathy_inputs as in_CT
from pyCATHY.ERT import petro_Archie
from prepare_rhizo_plot_paper import (
                                        fetch_results, 
                                        DA_plot_parm_dynamic,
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

#%%
path_2_sol = '/home/ben/Documents/CATHY/pyCATHY/rhizo_models_paper/'
path_2_result = '/home/ben/Documents/CATHY/pyCATHY/rhizo_withDA_paper/'
list_update_parm = ['ks','ZROOT','PCREF','ic', 'a_Archie', 'rFluid_Archie',
                    'n_Archie','m_Archie']
prj_names = []

#%%

id2sol = [3,3,3]
id2plot = [0,1,2]

prj_names_sols = []
solution_parms = []
results = []
df_psi_sols = []
df_sw_sols = []
df_atmbcs = []
for ip in id2plot:
    prj_name, prj_name_sol = fetch_results(id2sol[ip],id2plot[ip])
    prj_names.append(prj_name)
    prj_names_sols.append(prj_name_sol)
    solution_parm = unpickle_sol(path_2_sol,prj_name_sol)
    solution_parms.append(solution_parm)
    print(prj_name)
    simu = CATHY(dirName='rhizo_withDA_paper', prj_name=prj_name) 
    results.append(simu.load_pickle_backup())
    
    df_psi_sols.append(out_CT.read_psi(path_2_sol + prj_name_sol + '/output/psi'))
    df_sw_sols.append(out_CT.read_sw(path_2_sol + prj_name_sol + '/output/sw'))
    atmbc, _, _ = in_CT.read_atmbc(os.path.join(simu.workdir,
                                 simu.project_name,
                                 'DA_Ensemble/cathy_origin/input/atmbc')
                                   )
    df_atmbcs.append(atmbc)
    grid3d=in_CT.read_grid3d(prj_name)    
    os.chdir('../')

#%% Performance
fig, ax = plt.subplots(2,1)
DA_RMS(results[0]['df_performance'],'ERT',ax=ax)
DA_RMS(results[1]['df_performance'],'ERT',ax=ax)
DA_RMS(results[2]['df_performance'],'ERT',ax=ax)
plt.savefig('performance.png', dpi=300)


#%%  Parameters dynamic
if len(results[0]['meta_DA']['listUpdatedparm'])>1:
    log = False
    for l in results[0]['dict_parm_pert'].keys():
        print(l)
        if l in ['ic']:
            print('ic')
        else:
            if hasattr(results[0]['dict_parm_pert'], 'update'):
                lsplit = re.split('(\d+)', l)
                if len(lsplit)>1:
                    parm_solution = solution_parms[0][lsplit[0]][int(lsplit[1])]
                else:
                    parm_solution = solution_parms[0][lsplit[0]]
                if 'ks' in l:
                    log = False
                fig, ax = plt.subplots()
                DA_plot_parm_dynamic(l, 
                                    results[0]['dict_parm_pert'],
                                    list_assimilation_times = list(results[0]['df_DA']['time'].unique()),
                                    parm_solution=parm_solution,
                                    savefig=True,
                                    log=log,
                                    ax=ax,
                                    )

#%%  Parameters dynamic
nodes_of_interest = get_nodeofinterest(3)
color=iter(cm.rainbow(np.linspace(0,1,len(results))))


for s in ['psi','sw']:
    
    fig = plt.figure(figsize=(9,len(nodes_of_interest)),constrained_layout=True)
    mosaic = "ABC"
    mosaic_plot = mosaic[0:len(nodes_of_interest)]
    axs = fig.subplot_mosaic(mosaic_plot,sharey=True)

    for i in range(len(results)):
        os.chdir(path_2_result+prj_names[i])      
        c=next(color)

        if 'psi' in s:
            df_sol = df_psi_sols[i]
        else:
            df_sol = df_sw_sols[i]
       
        for axzip, node  in zip(axs.items(), nodes_of_interest):
            
            
            # Choose nodes
            closest_idx, closest = simu.find_nearest_node(node,
                                                          grid3d=grid3d)
            results_DA_selected = results[i]['df_DA']
            
            # create new column
            results_DA_selected['err_' + s] = ''
            if len(df_sol)<len(list(results_DA_selected['time'].unique())):
                cond = results_DA_selected.time > len(list(results_DA_selected['time'].unique()))
                results_DA_selected = results_DA_selected.drop(results_DA_selected[cond].index)
            
            key2plot = 'sw_bef_update_'
            if 'psi' in s:
                key2plot = 'psi_bef_update'

            for ind, t in enumerate(list(results_DA_selected['time'].unique())):
                sol_ens = np.hstack(np.matlib.repmat(df_sol[ind],len(results_DA_selected['Ensemble_nb'].unique()),1))
                time_cond = results_DA_selected['time']==t
                results_DA_selected['err_' + s][time_cond] = results_DA_selected[time_cond][key2plot]-sol_ens
            
            
            results_DA_selected.plot.scatter(x='time',y='err_' + s,ax=axzip[1], label=str(i))

    # axzip[1].legend()
    savename = 'showDA_dynamic' + s
    fig.savefig(savename +'.png', dpi=300)
        
    
    