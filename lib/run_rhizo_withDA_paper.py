'''
Run a Data Assimilated simulation of a rhizotron synthetic experiment. 
Assimilation of synthetic ERT data.
'''
import os
import numpy as np
import rhizo_tools
from pyCATHY.DA.cathy_DA import DA
from pyCATHY.DA import perturbate
from pyCATHY.cathy_utils import dictObs_2pd
from pyCATHY.DA.perturbate import perturbate_parm
from pyCATHY.DA.analysis import DAConfig, AnalysisConfig

from pyCATHY.DA.observations import read_observations, make_data_cov
import pandas as pd
    
#%%
# https://gitlab.kitware.com/paraview/paraview/-/issues/20019


# RMSE is average differences over the observations
# RMSE_ERT (mean of all observations=all ert mesh nodes), RMSE_SWC, need to differentiate between observations
import argparse
from rhizo_scenarii.DA_scenarii_paper import load_scenario 


# Open loop: no analysis is skipped any more by a flag (`open_loop_run` is not read by
# pyCATHY). As in the other ERT-DA studies, the open loop is the same run with a huge
# observation error, so that the analysis leaves the ensemble unchanged.
OPEN_LOOP_DATA_ERR = 1e99


def obs_data_err(data_err_variance, open_loop=False):
    """Standard deviation (Ohm.m) given to `read_observations` for the ERT data.

    `-dataErr` keeps the meaning it had for the 2023 runs (and in simuDAlog.csv): the
    VARIANCE put on the diagonal of R (old pyCATHY: R = diag(data_err)). pyCATHY now
    reads `data_err` as a standard deviation (R = diag(data_err**2)), hence the sqrt.
    """
    if open_loop:
        return OPEN_LOOP_DATA_ERR
    return float(np.sqrt(data_err_variance))


def obs_error_setting(args, open_loop=False):
    """(data_err, data_err_unit) of the ERT data for `read_observations`.

    `-dataErrPct` > 0: relative error, std = dataErrPct % of each datum (pyCATHY
    data_err_unit='percent'), the natural choice for data with a relative noise (the
    synthetic references carry 5 % noise). 0 (default): absolute std sqrt(-dataErr).
    The open loop always uses the huge absolute error.
    """
    pct = getattr(args, 'dataErrPct', 0) or 0
    if open_loop or pct <= 0:
        return obs_data_err(args.dataErr, open_loop), None
    return float(pct), 'percent'


def ert_file_indices(n_times, freq):
    """Indices, in the full list of reference times, of the assimilated ERT surveys.

    The reference writes ER_predicted_sol_t<i>.data for every time i of the
    reference run; one survey out of `freq` is assimilated, plus the last one.
    (Before Dec 2026 the file read at the k-th sampled time was t<k>, i.e. the
    survey of time k instead of k*freq: with freq > 1 the data came from the
    first hours of the experiment.)
    """
    idx = list(range(0, n_times, freq))
    if freq > 1 and idx[-1] != n_times - 1:
        idx.append(n_times - 1)
    return idx


def sequential_survey_indices(idx, times):
    """Surveys handed to pyCATHY's sequential filters (EnKF, PF).

    run_DA_sequential makes an analysis at the END of each model window, i.e. never
    at t = 0, but takes the observations by counter (list(dict_obs)[k]). With the
    t = 0 survey in dict_obs, analysis k compared the state at time t_k with the
    survey of t_(k-1) (a lag of one survey interval, 6 h with -freq 6). Dropping
    the t = 0 survey aligns them. ES-MDA matches by time stamp and keeps it.
    """
    return [i for i in idx if times[i] > 0]


def build_da_config(args, seed=None, localisation_matrix=None):
    """DA options of the run (pyCATHY `DAConfig`, new pyCATHY defaults otherwise).

    `-damping` was passed as `alpha` (inflation) to the analysis by the old pyCATHY;
    it is now `DAConfig.inflation`. Note that pyCATHY ignores it for
    `enkf_dual_analysis` (it already did not use it as an inflation there).
    """
    analysis = None
    liu_west = getattr(args, 'pfLiuWest', 0) or 0
    temper = getattr(args, 'pfTemper', 0) or 0
    if temper >= AnalysisConfig().pf_resample_threshold:
        # pyCATHY tempers until N_eff >= temper*N and resamples only when N_eff < threshold*N:
        # with temper >= threshold the PF never resamples and the parameters never move
        raise ValueError(f"-pfTemper {temper} must be < the PF resampling threshold "
                         f"{AnalysisConfig().pf_resample_threshold}")
    if liu_west > 0 or temper > 0 or localisation_matrix is not None:
        # particle filter: Liu-West kernel on the parameters after resampling (instead of
        # the additive jitter) and likelihood tempering (N_eff >= frac * N) against degeneracy
        analysis = AnalysisConfig(inflation_states=args.damping,
                                  pf_liu_west_a=liu_west if liu_west > 0 else None,
                                  pf_temper_neff_frac=temper if temper > 0 else None,
                                  localisation_matrix=localisation_matrix)
    return DAConfig(
        inflation=args.damping,
        threshold_rejected=80,
        seed=getattr(args, 'seed', 1) if seed is None else seed,
        analysis=analysis,
    )


# filters that perturb the observations themselves (pyCATHY analysis._PERTURBS_OBS) and the PF
NO_FWD_NOISE_DA = ('enkf_Evensen2009', 'enkf_Evensen2009_Sakov', 'enkf_analysis_localized_with_inflation',
                   'esmda', 'pf', 'enkf_adaptive_loc')


ESMDA_DTMAX = 600.0   # s: max CATHY time step in ES-MDA runs = max lag of a printed state behind an ERT time


def default_fwd_noise(da_type):
    """Noise (%) on the predicted ERT data when -fwdNoiseLevel is not given."""
    return 0.0 if da_type in NO_FWD_NOISE_DA else 5.0


def get_cmd(argv=None):
    parser = argparse.ArgumentParser(description='Process')
    # parser.add_argument('sc', type=int, help='scenario nb')
    #  #Feddes_irr, ref_scenario_irr_het_soil_f5, hetsoil_irr, Archie_Pert_scenarii, freq
    # -------------------------------------------------------------------------------------------------------
    parser.add_argument('-study','--study', type=str, help='study selection', 
                        required=False, 
                        # default='test'
                        default='Archie_Pert_scenarii'
                        ) # test
    parser.add_argument('-sc','--sc', 
                        help='scenario nb', 
                        type=int, 
                        required=False, 
                        default=3
                        )
    parser.add_argument('-nens','--nens', type=int, 
                        help='nb of ensemble', 
                        required=False, 
                        default=2
                        )
    parser.add_argument('-openLoop','--openLoop', type=int, 
                        help='openLoop'
                        ,default=0
                        )
    parser.add_argument('-freq','--freq', type=int, help='freq',default=1)
    # parser.add_argument('-DAtype',type=str, help='type of DA',default='enkf_analysis_inflation') #enkf_Evensen2009_Sakov
    parser.add_argument('-DAtype',type=str, help='type of DA',
                        # default='enkf_Evensen2009'
                        default='enkf_dual_analysis'
                        # default='enkf_Evensen2009_Sakov'
                        # default='enkf_analysis_inflation'
                        )
    
    parser.add_argument('-damping',type=float, 
                        help='damping factor',  
                        default=1.0
                        )
    parser.add_argument('-dataErr',type=float, 
                        help='error data',
                        default=100
                        )
    parser.add_argument('-dataErrPct',type=float,
                        help='relative ERT data error (%% of each datum, std); > 0 replaces -dataErr',
                        default=0)
    parser.add_argument('-pfLiuWest',type=float,
                        help='PF: Liu-West shrinkage a (e.g. 0.98) after resampling; 0 = pyCATHY jitter',
                        default=0)
    parser.add_argument('-pfTemper',type=float,
                        help='PF: likelihood tempering, keep N_eff >= frac*N (e.g. 0.5); 0 = exact likelihood',
                        default=0)
    parser.add_argument('-locC',type=float,
                        help='-DAtype enkf_adaptive_loc: keep a parameter-datum covariance only where '
                             '|corr| >= locC/sqrt(N) (0 = no localisation, plain joint stochastic EnKF)',
                        default=0)
    parser.add_argument('-locType',type=str, choices=['corr', 'data'],
                        help='-DAtype enkf_adaptive_loc: corr = covariance localisation (-locC only); data = '
                             'each root class parameter is updated only from the quadrupoles over its class',
                        default='corr', required=False)
    parser.add_argument('-obsAlign',type=int,
                        help='1: drop the t=0 survey for sequential filters so analysis k uses the survey '
                             'at the end of window k (fix 24 Dec 2026); 0: old 1-survey lag', default=1)
    parser.add_argument('-capHead',type=float,
                        help='cap (m) on the analysed pressure heads before CATHY restarts (sequential DA); '
                             'default 1e9 = no cap. -0.01 for the F1/F2 forcing runs (heads > 0 crashed CATHY)',
                        default=1e9, required=False)
    parser.add_argument('-dtmin',type=float,
                        help='smallest (and initial) CATHY time step of the DA runs, s. 100 s is too long for '
                             'the 20 mm irrigation of the forcings F1/F2 (CATHY stops at the first step): use 0.01',
                        default=1e2, required=False)
    parser.add_argument('-noStateUpdate',type=int,
                        help='-DAtype enkf_adaptive_loc: 1 = update the parameters only, the soil states keep '
                             'their forecast (pyCATHY always lists the state update)',
                        default=0)
    parser.add_argument('-parallel',type=int, 
                        help='parallel computing',
                        default=1)
    parser.add_argument('-fwdNoiseLevel',type=float,
                        help='noise (%%) added to every predicted ERT datum. Default: 5 (pyCATHY default, '
                             'as in 2023) for the filters that never perturb the observations '
                             '(enkf_dual_analysis*, *_inflation*): it plays that role; 0 for the ones that do '
                             '(enkf_Evensen2009*, esmda) and for pf',
                        default=None)
    parser.add_argument('-esmdaIter',type=int, help='ES-MDA iterations (-DAtype esmda)', default=4)
    parser.add_argument('-seed',type=int,
                        help='seed of the prior sampling and of the DA (DAConfig.seed)',
                        default=1)
    # parser.add_argument('-DAtype',type=str, help='Type of DA',default='enkf_analysis_inflation')
    # parser.add_argument('-DAtype',type=str, help='Type of DA',default='pf')


    args = parser.parse_args(argv)
    if args.fwdNoiseLevel is None:
        args.fwdNoiseLevel = default_fwd_noise(args.DAtype)

    return(args)


if __name__ == '__main__':
    
    args = get_cmd()


    #%% Scenario description
    
    """We initiate a CATHY object; if the the CATHY src files are not included within the 'path2prj', 
    they are automatically fetched from the gitbucket (providing the notebook is initiate locally with an internet connection)"""
    
    path2_refmodels ='../data/rhizo_models_paper/'    
    path2prj ='../data/'    
    # path2prj ='/media/ben/Backup_Ben/Feddes/data/'

    
    scenarii = load_scenario(study=args.study)
    
    Snb = int(args.sc) # 3 # -1
    NENS = int(args.nens) #128 128*2
    open_loop_run = bool(args.openLoop)
    parallel = bool(args.parallel)
    if not parallel:
        # pyCATHY maps ERT observations only with parallel=True (no serial ERT path any more)
        print('WARNING: -parallel 0 is not supported with ERT observations: running with parallel=True')
        parallel = True
    DA_type = args.DAtype
    if DA_type == 'enkf_adaptive_loc':
        import adaptive_localisation
        adaptive_localisation.register(args.locC, update_states=not args.noStateUpdate)
    if args.capHead < 1e9:
        import state_cap
        state_cap.install(args.capHead)   # after any filter registration, so it is wrapped too
    prj_name = list(scenarii)[Snb] 
    

    #%% load solution parameters
    
    import pickle
    with open(os.path.join(path2_refmodels, 
                           scenarii[prj_name]['ref_scenario'], 
                           scenarii[prj_name]['ref_scenario'] + '.pkl'), 'rb') as f:
        solution_parm = pickle.load(f)
    # print(solution_parm)
    

    #%% Update input files
    pmin = solution_parm['pmin']
    
    # os.getcwd()
    nb_of_days = solution_parm['nb_of_days']
    """We initiate a CATHY object; if the the CATHY src files are not included within the 'path2prj', 
    they are automatically fetched from the gitbucket (If the notebook is initiate locally with an internet connection)"""
    
    # plain Python numbers (numpy scalars end up as 'np.int64(...)' in CATHY input files)
    times = np.arange(0,solution_parm['nb_of_days']*86400,solution_parm['delta_t']).tolist()
    simu_time_max = times[-1]+1
    
    #%% ERT settings
    
    # pathERT =  solution_parm['pathERT_results'] # '/home/ben/Documents/CATHY/pyCATHY/ERT_fwd_DA_sol_rhizo/'
    pathERT =  os.path.abspath('../data/rhizo_models_paper/ERT_fwd_sol_rhizo') + os.sep  # absolute: ES-MDA runs from other folders # '/home/ben/Documents/CATHY/pyCATHY/ERT_fwd_DA_sol_rhizo/'
    solution_parm['pathERT_results'] = pathERT
    
    path_inputs_rhizo = os.path.abspath('../inputs_rhizo') + os.sep
    prjERT = scenarii[prj_name]['ref_scenario']
    
    meshERT = path_inputs_rhizo + 'mesh/BaseRhizo_light.vtk'
    
    # import pygimli
    # from 
    # mt
    
    
    sequenceERT = path_inputs_rhizo +  'sequences/SequenceERT_Rhizo_71Elecs.shm'
    data_format = 'pygimli'
    elecs= np.genfromtxt(path_inputs_rhizo + 'mesh/elecsXYZ.csv', delimiter=",",skip_header=1)
    
    
    
    #%% Resampling
    resample = ert_file_indices(len(times), args.freq)
    if args.DAtype != 'esmda' and args.obsAlign:
        resample = sequential_survey_indices(resample, times)
    time_sampled = [times[i] for i in resample]
    # solution_parm['forcing'] = [solution_parm['forcing'][i] for i in resample]
    # solution_parm['forcing']  = [solution_parm['forcing'][i] for i in resample]
    
    
# len(resample)
# len(solution_parm['forcing'] )
    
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
    
    #%% Backup to csv file the DA parameters
    
    _, matching_index = rhizo_tools.backup_simulog_DA(args,
                                                      scenarii,
                                                      Snb
                                                      )
    idproject = str(matching_index)

    #%%
    simu_DA = DA(dirName=path2prj, 
                prj_name=idproject,
                notebook=False) #

    #%% Update parameters


    simu_DA = rhizo_tools.update_rhizo_inputs_from_solution(simu_DA, 
                                                            nb_of_days=nb_of_days,
                                                            solution = solution_parm,
                                                            tobs=times
                                                            ) 
    

    simu_DA.dem_parameters
    
    #%% read ERT data observation
    
    ERT    = {
                'data_type': '$ERT$', # units
                'units': '$\Ohm$', # units transfer_resistances
                'forward_mesh_vtk_file': meshERT, # units transfer_resistances
                'sequenceERT': sequenceERT, # units transfer_resistances
                'instrument': 'Syscal', # units transfer_resistances
                'data_format': 'pygimli', # units transfer_resistances
            }
    
    

    
    import pyvista as pv
    
    
    simu_DA.create_mesh_vtk()
    in_nodes_mod, in_nodes_mod_m = rhizo_tools.adjust_mesh_positionning(simu_DA,
                                                            mesh_OUT=ERT['forward_mesh_vtk_file'],
                                                            )
    # stop
    ERT['mesh_nodes_modif']=in_nodes_mod_m
    
    
    data_measure = {}
    data_err, data_err_unit = obs_error_setting(args, open_loop_run)
    ERT_meta = dict(ERT, data_err_unit=data_err_unit) if data_err_unit else ERT
    for i, tt in zip(resample, time_sampled):
        
        # survey i of the reference run (time times[i])
        filename = os.path.join(pathERT, prjERT, 'ER_predicted_sol_t' + str(i) + '.data')
            
        # need to call read_real_data as many times as variable to perturbate
        # return a dict merging all variable perturbate to parse into prepare_DA
        data_measure = read_observations(
                                        data_measure,
                                        filename, 
                                        data_type = 'ERT', 
                                        data_err = data_err, # std (Ohm.m), or % with data_err_unit
                                        show=True,
                                        tA=tt,
                                        obs_cov_type='data_err', #data_err
                                        elecs=elecs,
                                        meta=ERT_meta,
                                        fwdNoiseLevel=args.fwdNoiseLevel,
                                        ) # data_err  reciprocal_err
        

    data_measure_df = dictObs_2pd(data_measure) 
    # one (diagonal) data covariance per assimilation time, stored in simu_DA.stacked_data_cov
    _, _, data_cov_stacked_times = make_data_cov(simu_DA,
                                                 data_measure,
                                                 list_assimilated_obs='all',
                                                 diagonal=True,
                                                 )
    # np.shape(simu_DA.stacked_data_cov[0])[0]
    
    # data_cov = np.diag(1 / abs(dict_obs["data"]["recipError"].to_numpy()))

    # stop
    # data_measure_df.loc[data_measure_df.index[0]]['data']['rhoa'].std()
    # data_measure_df.loc[data_measure_df.index[10]]['data']['rhoa'].std()
    # data_measure_df.loc[data_measure_df.index[20]]['data']['rhoa'].std()

    data_measure_df['data'].iloc[0]
    
    #%%
    
    # simu_DA.update_ic(INDP=solution_parm['INDP'],
    #                   IPOND=solution_parm['IPOND'],
    #                   WTPOSITION=solution_parm['WTPOSITION'],
    #                   pressure_head_ini=solution_parm['pressure_head_ini']
    #                   )
    
    
    #%% perturbated variable 
    
    # ZROOT/PCREF of the scenario -> ZROOT0/PCREF0 ... (the keys pyCATHY builds)
    list_pert, list_parm2update = rhizo_tools.perturbate_scenario(simu_DA,
                                                                  scenarii[list(scenarii)[Snb]],
                                                                  NENS
                                                                  )
    print('parameters updated:', list_parm2update)

    # data-exclusion localisation: each root class parameter sees only the quadrupoles over its class
    loc_matrix = None
    if DA_type == 'enkf_adaptive_loc' and args.locType == 'data':
        import adaptive_localisation
        import pygimli as pg
        seq = pg.DataContainerERT(sequenceERT)
        abmn = np.vstack([np.array(seq[k], int) for k in 'abmn']).T
        quad_zone = adaptive_localisation.quadrupole_zones(np.array(seq.sensorPositions())[:, 0], abmn,
                                                           solution_parm['veg_map'],
                                                           solution_parm['dem_parameters']['delta_x'])
        param_names = [p for p in list_parm2update if p != rhizo_tools.STATE_UPDATE]
        loc_matrix = adaptive_localisation.zone_mask(param_names, quad_zone)
        print('data-exclusion localisation: quadrupoles per class', np.bincount(quad_zone),
              '; data seen per parameter', dict(zip(param_names, loc_matrix.sum(1).tolist())))
    
    #%%
    var_per_dict_stacked = {}
    # seed ONCE before sampling all parameters: re-seeding inside the loop gave every
    # parameter the same standard-normal draws (perfectly correlated prior)
    np.random.seed(args.seed)
    for dp in list_pert:
        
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
                                    # pyCATHY plot_hist_perturbated_parm takes log10 of any 'log*'
                                    # transform, so a negative log-ratio parameter (PCREF) crashes it
                                    savefig=(False if dp.get('transf_type') == 'log-ratio'
                                             else os.path.join(idproject, idproject + dp['savefig']))
                                    )

    #%%
    
    # TEMPORARY as all models dnt have this attribeut
    if not 'pert_sigma_Archie' in solution_parm.keys():
        solution_parm['pert_sigma_Archie'] = [0]
    if not 'rFluid_Archie' in solution_parm.keys():       
        simu_DA._mapping_petro_init()
        solution_parm.update(simu_DA.Archie_parms)
           
    simu_DA.set_Archie_parm(
                            rFluid_Archie=solution_parm['rFluid_Archie'],
                            a_Archie=solution_parm['a_Archie'],
                            m_Archie=solution_parm['m_Archie'],
                            n_Archie=solution_parm['n_Archie'],
                            pert_sigma_Archie=solution_parm['pert_sigma_Archie']
                            )
    
    simu_DA.Archie_parms
    
    #%% Run assimilation cycle
    # parallel = 0
    # print(os.getcwd())
    # os.chdir(simu_DA.workdir)
    # DA options go through config=DAConfig(...): `damping`, `open_loop_run` and
    # `threshold_rejected` are no longer keyword arguments of run_DA_sequential
    # (the open loop is selected through the observation error, see obs_data_err)
    if args.DAtype == 'esmda':
        # ES-MDA (pyCATHY run_DA_esmda): parameters only, every iteration reruns the whole
        # period from t = 0 against all ERT times; the initial state keeps its prior
        from pyCATHY.DA import esmda_cathy
        from pyCATHY.DA.esmda import ESMDAConfig

        # ES-MDA reads the states at the ERT times from the printed outputs: CATHY prints at the
        # first time step >= the requested time, and the rhizotron runs take steps of up to a
        # few hours. Cap the step (ESMDA_DTMAX) and accept a print within that lag.
        esmda_cathy.PRINT_LAG_TOL = ESMDA_DTMAX

        simu_DA.run_DA_esmda(
                             dict_obs=data_measure,
                             list_parm2update=[p for p in list_parm2update if p != rhizo_tools.STATE_UPDATE],
                             dict_parm_pert=var_per_dict_stacked,
                             list_assimilated_obs='all',
                             config=ESMDAConfig(n_iter=args.esmdaIter, seed=args.seed),
                             parallel=parallel,
                             da_config=build_da_config(args),
                             TRAFLAG=0,
                             DTMIN=args.dtmin,
                             DELTAT=args.dtmin,
                             DTMAX=ESMDA_DTMAX,
                             )
    else:
      simu_DA.run_DA_sequential(
                              TRAFLAG=0,
                              DTMIN=args.dtmin,
                              DELTAT=args.dtmin,
                              parallel=parallel,    
                              dict_obs= data_measure,
                              list_assimilated_obs='all', # default
                              list_parm2update=list_parm2update,
                              DA_type=DA_type, #'pf', # default
                              dict_parm_pert=var_per_dict_stacked,
                              config=build_da_config(args, localisation_matrix=loc_matrix),
                              )
    
    
    # if idsimu == 0:
    #     # Move to data pytest folder
    #     # ---------------------------
    #     import shutil
    #     source = os.path.join(simu_DA.workdir,simu_DA.project_name)
    #     destination = '/home/ben/Documents/GitHub/BenjMy/pycathy_wrapper/pyCATHY/tests/data/simu_test_DA/ERT_DA/'
    #     dest = shutil.copytree(source, destination,  dirs_exist_ok=True) 
    #     # ---------------------------


