"""
Sensitivity analysis
=====================

Rhizotron and Feddes parameters
"""
from pyCATHY.cathy_tools import subprocess_run_multi
from pyCATHY.importers import cathy_outputs as out_CT
from pyCATHY.DA import perturbate
from pyCATHY.DA.cathy_DA import perturbate_parm


from rhizo_scenarii.DA_scenarii_paper import load_scenario 

from SALib.sample import morris as ms


from SALib.analyze import morris as ma
from SALib.plotting import morris as mp

import numpy as np
import shutil
import os
import multiprocessing

import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


from prepare_rhizo_plot_paper import unpickle_sol
from pyCATHY.cathy_tools import CATHY
import tempfile


#%% Get results from reference model hydrological modelling
id_model = 0
number_of_trajectories = 3 #3

# read log table 
# ----------------------------------------
path_2_sol = '../data/rhizo_models_paper/'


# path2prj ='../data/sensitivity'    
path2prj ='/media/ben/Backup_Ben/Feddes/' + 'sensitivityNt' + str(number_of_trajectories)   


log_simu = pd.read_csv('log_simu_done.csv')

# infer project name and reference modeling solution
# --------------------------------------------------
prj_name_sol = log_simu['ref_scenario'][id_model]
    
# infer ref solution simulation parameters
# --------------------------------------------------
solution_parm = unpickle_sol(path_2_sol,
                             prj_name_sol
                             )

# create a CATHY object
# --------------------------------------------------
simu_sens = CATHY(dirName=path2prj, 
             prj_name=prj_name_sol, 
             notebook=False
             )

# fetch the simu files
# --------------------------------------------------
shutil.copytree(os.path.join(path_2_sol, prj_name_sol),
                os.path.join(path2prj,prj_name_sol),
                dirs_exist_ok=True,
                )


for path in Path('../data/sensitivity/').rglob('*.vtk'):
    os.remove(path)  

                
# Read state values, atmbc and grid for the solution
# --------------------------------------------------
df_psi_sol = out_CT.read_psi(path_2_sol + prj_name_sol + '/output/psi')
df_sw_sol, t_sw = out_CT.read_sw(path_2_sol + prj_name_sol + '/output/sw')
# df_atmbc,_,_= in_CT.read_atmbc(os.path.join(simu.workdir,
#                              simu.project_name,
#                              'DA_Ensemble/cathy_origin/input/atmbc'))
# grid3d=in_CT.read_grid3d(os.path.join(simu.workdir,
#                              simu.project_name)  
#                          )
len(df_psi_sol)
obs_data = np.hstack(df_sw_sol)

#%% The Morris Problem
# https://hkex.gitlab.io/resipy/auto_examples/nb_Morris.html
# Method of Morris, including groups and optimal trajectories (Morris 1991, Campolongo et al. 2007)
# https://www.sciencedirect.com/science/article/pii/S1364815206002805
# https://github.com/SALib/SATut

# number of variables, their names, plausible range and if you want to group or not the variable
listUpdateParm = log_simu['listUpdateParm'][id_model]
names = listUpdateParm.split()[2:]


scenarii = load_scenario(study='sensitivity')
# sc_name = [ele for ele in scenarii.keys() if(ele in log_simu['simu_name'][id_model])]
scenario = scenarii[list(scenarii.keys())[0]]

# for pp in scenario['per_name']:
#     if pp=='ic':
#         pass
#     else:

simu_sens.dem_parameters = solution_parm['dem_parameters']
simu_sens.parm = solution_parm['parm']
# simu_sens.update_parm(**solution_parm['parm'])
# solution_parm['soil']
# simu_sens.update_soil()
simu_sens.soil = solution_parm['soil']

# simu_sens.soil['PCREF'] = solution_parm['PCREF']
# simu_sens.soil['ZROOT'] = solution_parm['ZROOT']

# simu_sens.read_inputs('soil')
list_pert = perturbate.perturbate(simu_sens, scenario, log_simu['nens'][id_model])


var_per_dict_stacked = {}
for dp in list_pert:
    
    np.random.seed(1)
    
    # need to call perturbate_var as many times as variable to perturbate
    # return a dict merging all variable perturbate to parse into prepare_DA
    var_per_dict_stacked = perturbate_parm(
                                var_per_dict_stacked,
                                parm=dp, 
                                type_parm = dp['type_parm'], # can also be VAN GENUCHTEN PARAMETERS
                                mean =  dp['mean'],
                                sd =  dp['sd'],
                                sampling_type =  dp['sampling_type'],
                                ensemble_size =  dp['ensemble_size'], # size of the ensemble
                                per_type= dp['per_type'],
                                savefig= os.path.join(path2prj, prj_name_sol,
                                                      prj_name_sol + dp['savefig'])
                                )

bounds = []
mean_std = []
for pp in var_per_dict_stacked.keys():
    minb = min(var_per_dict_stacked[pp]['ini_perturbation'])
    maxb = max(var_per_dict_stacked[pp]['ini_perturbation'])
    bounds.append([minb,maxb])
    mean_std.append([
                    var_per_dict_stacked[pp]['mean'],
                    var_per_dict_stacked[pp]['sd']
                    ]
                    )

morris_problem = {
    'num_vars': len(scenario['per_name']),
    'names': list(var_per_dict_stacked.keys()),
    # Plausible ranges over which we'll move the variables
    'bounds': bounds,
    # I don't want to group any of these variables together
    'groups': None,
    # 'dists': ['norm', 'norm', 'norm'] # https://salib.readthedocs.io/en/latest/advanced.html
    }


#%%
# problem_normaldist = {
#     'num_vars': len(scenario['per_name']),
#     'names': list(var_per_dict_stacked.keys()),
#     # Plausible ranges over which we'll move the variables
#     'bounds': mean_std,
#     # I don't want to group any of these variables together
#     'groups': None,
#     'dists': ['norm', 'norm', 'norm'] # https://salib.readthedocs.io/en/latest/advanced.html
#     }

# param_values = saltelli.sample(morris_problem, 1024)
# Y = Ishigami.evaluate(param_values)
# Si = sobol.analyze(morris_problem, Y, print_to_console=True)

#%% Sampling and plot
# simu_sens.soil
sample = ms.sample(morris_problem, number_of_trajectories, num_levels=4)
# sample = saltelli.sample(morris_problem, number_of_trajectories, num_levels=4)
# sample = saltelli.sample(problem, 1024)
df_sample = pd.DataFrame(sample, columns=morris_problem['names'])
df_sample.index.name = 'sample'
# for p in morris_problem['names']:
#     df_sample['dev_' + p] =  1e2*(df_sample[p] - simu_sens.soil[p] )/simu_sens.soil[p] 
fig, ax = plt.subplots()
mp.sample_histograms(fig,sample,morris_problem)

#%% creating subfolder for all the trajectories


# Create a temporary directory
with tempfile.TemporaryDirectory() as temp_dir:
        
    pathexe_list = []
    simu_ensemble = np.zeros((len(obs_data),len(sample)))
    for ii in range(0, len(sample)):
        path_exe = os.path.join(simu_sens.workdir, prj_name_sol + '_sensitivity',
                                          'sample' + str(ii+1)
                                          )
        pathexe_list.append(path_exe)
        if os.path.exists(os.path.join(simu_sens.workdir, prj_name_sol + '_sensitivity',
                                          'sample' + str(ii+1))):
            continue
        else:
            shutil.copytree(os.path.join(simu_sens.workdir, prj_name_sol),
                            os.path.join(simu_sens.workdir, prj_name_sol + '_sensitivity',
                                              'sample' + str(ii+1)))
            
            
    #%% mapping soil physical properties versus trajectory
    
    # simu_sens.dem_parameters = solution_parm['dem_parameters']
    # simu_sens.parm = solution_parm['parm']
    
    SoilPhysProp =  solution_parm['SoilPhysProp']
    Feddes_map =  {
                        # Feddes parameters default values
                        "PCANA": solution_parm['PCANA'],
                        "PCWLT": solution_parm['PCWLT'],
                        "PZ": solution_parm['PZ'],
                        "OMGC": solution_parm['OMGC'],
                        "ZROOT": np.nan,
                        "PCREF": np.nan,                   
                    }
    
    for ii in range(0, len(sample)):
        for j, n in enumerate(morris_problem['names']):            
            n_nonum = ''.join([i for i in n if not i.isdigit()])
            if n_nonum in Feddes_map.keys():
                Feddes_map[n_nonum] = [sample[ii,j]]
            elif n=='ic':
                ic_pressure_head = sample[ii,j]
                
                
        simu_sens.update_ic(
                            INDP=solution_parm['INDP'],
                            IPOND=solution_parm['IPOND'],
                            WTPOSITION=solution_parm['WTPOSITION'],
                            pressure_head_ini=ic_pressure_head,
                            path=pathexe_list[ii] + '/input/'
                            )
        simu_sens.update_soil(SPP_map=SoilPhysProp, 
                              FP_map=Feddes_map,
                              path=pathexe_list[ii] + '/input/'
                              )
        
        


    #%% running all the trajectories
    
    with multiprocessing.Pool(processes=multiprocessing.cpu_count()) as pool:
        result = pool.map(subprocess_run_multi, pathexe_list)
    
    #%% read results and stack into a matrice
    
    simu_samples = np.zeros((len(obs_data),len(sample)))
    simu_samples_list = []
    
    
    for ii in range(0, len(sample)):
    # pathexe_list = ['/media/ben/Backup_Ben/Feddes/sensitivityNt3/model_uni_root_ArchiePert0_f1_noise5_sensitivity/sample2/']*5
    # for ii in range(0, 5):
        dpsi = simu_sens.read_outputs('psi', path=pathexe_list[ii] + '/output/')
        dsw, time_sw = simu_sens.read_outputs('sw', path=pathexe_list[ii]  + '/output/')
        
        try:
            simu_samples[:,ii] = np.hstack(dsw)
        except:
            simu_samples[:,ii] = np.zeros(len(obs_data))*-99

        
        dsw_df = pd.DataFrame(dsw)
        dsw_df['sample'] = np.ones(len(dsw))*ii
        simu_samples_list.append(dsw_df)

merged_df = pd.concat(simu_samples_list, axis=0)
merged_df.to_csv(os.path.join(path2prj,
                      prj_name_sol + 'sens.csv')
                 )

# np.shape(simu_ensemble)

#%% Define an objective function: here I use the error weighted rmse

def err_weighted_rmse(sim,obs,noise):
    y = np.divide(sim-obs,noise)   # weighted data misfit
    y = np.sqrt(np.inner(y,y))
    return y

#%% Compute the weighted data misfit y
rmse = np.zeros((1,len(sample)))
for ii in range(0, len(sample)):
    rmse[0,ii] = err_weighted_rmse(simu_ensemble[:,ii],obs_data,0.025*obs_data)    # assume 2.5% noise in the data

#%%
Si = ma.analyze(morris_problem, sample, rmse, print_to_console=True)

print("{:20s} {:>7s} {:>7s} {:>7s}".format("Name", "mean(EE)", "mean(|EE|)", "std(EE)"))
for name, s1, st, mean in zip(morris_problem['names'],
                              Si['mu'],
                              Si['mu_star'],
                              Si['sigma']):
    print("{:20s} {:=7.3f} {:=7.3f} {:=7.3f}".format(name, s1, st, mean))

# total_Si, first_Si, second_Si = Si.to_df()
#%% Plot covariance

fig, ax = plt.subplots()
mp.covariance_plot(ax,Si)

#%% Plot Distribution of Elementary effects
# The higher mean |EE|, the more important factor
# line within the dashed envelope means nonlinear or interaction effects dominant

fig, ax = plt.subplots()
ax.scatter(Si['mu_star'],Si['sigma'])
#ax.plot(Si['mu_star'],2*Si['sigma']/np.sqrt(number_of_trajectories),'--',alpha=0.5)
#ax.plot(np.array([0,Si['mu_star'][0]]),2*np.array([0,Si['sigma'][0]/np.sqrt(number_of_trajectories)]),'--',alpha=0.5)

plt.title('Distribution of Elementary effects')
plt.xlabel('mean(|EE|)')
plt.ylabel('std($EE$)')
for i, txt in enumerate(Si['names']):
    ax.annotate(txt, (Si['mu_star'][i], Si['sigma'][i]))




