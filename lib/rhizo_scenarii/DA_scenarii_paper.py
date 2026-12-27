'''
Synthetic model solutions are: 
-----------------------------

Update frequency f4
    1. Heteregeneous root distribution
        a. Archie not pertubrated
            'model_het_root_PCREF4_Archie_ArchiePert0_f4', (not yet existing)
        b. Archie perturbated
            'model_het_root_PCREF4_Archie_f4', 

Update frequency f4
    2. Uniform root distribution
        a. Archie not pertubrated
            i noise 5 - 'model_uni_root_PCREF4_Archie_ArchiePert0_f4_noise5'
            ii noise 10 - 'model_uni_root_PCREF4_Archie_ArchiePert0_f4_noise10',
            iii noise 15 - 'model_uni_root_PCREF4_Archie_ArchiePert0_f4_noise15',
        b. Archie perturbated
            'model_uni_root_PCREF4_Archie_f4_ArchiePert',
 
    
Model perturbations are: 
------------------------
- uni_roots
- het_roots
- Feddes
- Archie
- noise


'''

import numpy as np

path2prj ='rhizo_models_paper'    


# ZROOT bounds of the prior and of the analysed values (pyCATHY clips to per_bounds).
# Both ends of the old [0, 0.5] crash CATHY: ZROOT = 0 divides by zero in etran.f (the
# member goes NaN) and ZROOT = 0.5 is the bottom of the rhizotron column ("DECREASE ZROOT,
# TOO CLOSE TO THE BOTTOM").
ZROOT_BOUNDS = {'min': 1e-4, 'max': 0.45}

def load_scenario(study='hetsoil',**kwargs):
    
    if 'test' in study:
        scenarii = test()
    elif 'sensitivity' in study:
        scenarii = sensitivity()
    elif 'Feddes_UniRoots_scenarii' in study:
        scenarii = Feddes_UniRoots_scenarii()
    elif 'Feddes_HetRoots_scenarii' in study:
        scenarii = Feddes_HetRoots_scenarii()
    elif 'Archie_Pert_scenarii' in study:
        scenarii = Archie_Pert_scenarii()
    elif 'noise' in study:
        scenarii = noise_scenarii()
    elif 'freq' in study:
        scenarii = UpdFreq_scenarii()
    elif 'damping' in study:
        scenarii = damping_scenarii()
    elif 'prior_2x2' in study:
        scenarii = prior_2x2_scenarii()
    elif 'zroot_only' in study:
        scenarii = zroot_only_scenarii()
    elif 'forcing' in study:
        scenarii = forcing_scenarii()
    elif 'prior_z04' in study:
        scenarii = prior_z04_scenarii()
    return scenarii


IC_NOM = -5
IC_SIGMA = 1.75


PZ = 0.5
OMGC = 0.5
PCWLT = -80

PZ_SIGMA = 0.055
OMGC_SIGMA = 0.075
PCWLT_SIGMA = 3.55
        
UNBIASED_PCREF_NOM = -5
BIASED_PCREF_NOM = -10
PCREF_SIGMA = 1.55


UNBIASED_ZROOT_NOM = 0.4
BIASED_ZROOT_NOM = 0.2
BIASED_OVER_ZROOT_NOM = 0.5

ZROOT_SIGMA = 5e-2

A_ARCHIE_NOM = 1
POROSITY_NOM = 0.55
POROSITY_OVER_NOM = 0.65

rFLUID_ARCHIE_NOM = 1 

A_ARCHIE_SIGMA = 0.05
POROSITY_SIGMA = 0.05
rFLUID_ARCHIE_SIGMA = 5e-2 


def test():
# ------------------------------------------------------------- #
# Testing
# usually use an smaller ensemble size
# ------------------------------------------------------------- #
    scenarii = {

        
                    'uniroot_ic': {'per_type': [None],
                                        'per_name':['ic'],
                                        'per_nom':[IC_NOM],
                                        'per_mean':[IC_NOM],
                                        'per_sigma': [IC_SIGMA],
                                        'transf_type':[None],
                                        'ref_scenario': 'model_uni_root_ArchiePert0_f1_noise5', 
                                        'listUpdateParm': ['St. var.'],
                                        },
        
                    'uniroot_ic_PCREF_ZROOT_noise5': 
                                            {'per_type': [None,None,None],
                                             'per_name':['ic', 'ZROOT','PCREF'],
                                             'per_nom':[IC_NOM,UNBIASED_ZROOT_NOM,UNBIASED_PCREF_NOM],
                                             'per_mean':[IC_NOM,UNBIASED_ZROOT_NOM,UNBIASED_PCREF_NOM],
                                             'per_sigma': [IC_SIGMA,ZROOT_SIGMA,PCREF_SIGMA],
                                             'per_bounds': [None,dict(ZROOT_BOUNDS),{'min':-100,'max':-0.5}],
                                             'sampling_type': ['normal']*3,
                                             'transf_type':[None,None,None],
                                             'ref_scenario': 'model_uni_root_ArchiePert0_f1_noise5', 
                                             'listUpdateParm': ['St. var.', 'ZROOT','PCREF']
                                             },
                                            
                }
    
    return scenarii



def sensitivity():
# ------------------------------------------------------------- #
# - 'PCWLT': float, wilting point --> h4 (≈ -150m)
# - 'ZROOT': float, root depth
# - 'PZ': float, pz is an empirical parameter that influence how total transpiration is distributed along the root depth
# - 'OMGC': float, 0<OMGC<1 Compensatory mechanisms for root water uptake
# ------------------------------------------------------------- #
    scenarii = {

                    'uniroot_ic_ALL_FEDDES_noise5': 
                                            {'per_type': [None,None,None,None,None,None],
                                             'per_name':['ic', 
                                                         'ZROOT',
                                                         'PCREF',
                                                         'PZ',
                                                         'OMGC', # root water compensation and ωc is its critical value
                                                         'PCWLT',
                                                         ],
                                             'per_nom':[IC_NOM,
                                                        UNBIASED_ZROOT_NOM,
                                                        UNBIASED_PCREF_NOM,
                                                        PZ,
                                                        OMGC,
                                                        PCWLT,
                                                        ],
                                             'per_mean':[IC_NOM,
                                                        UNBIASED_ZROOT_NOM,
                                                        UNBIASED_PCREF_NOM,
                                                        PZ,
                                                        OMGC,
                                                        PCWLT,
                                                        ],
                                             'per_sigma': [IC_SIGMA,
                                                           ZROOT_SIGMA,
                                                           PCREF_SIGMA,
                                                           PZ_SIGMA,
                                                           OMGC_SIGMA,
                                                           PCWLT_SIGMA,                                                           
                                                           ],
                                             'per_bounds': [None,
                                                            dict(ZROOT_BOUNDS),
                                                            None,
                                                            {'min':0,'max':1},
                                                            {'min':0,'max':1},
                                                            {'min':-180,'max':-5},
                                                            ],
                                             'sampling_type': ['normal']*6,
                                             'transf_type':[None,
                                                            None,
                                                            None,
                                                            None,
                                                            None,
                                                            None,
                                                            ],
                                             'ref_scenario': 'model_uni_root_ArchiePert0_f1_noise5', 
                                             'listUpdateParm': ['St. var.', 
                                                                'ZROOT',
                                                                'PCREF',
                                                                'PZ',
                                                                'OMGC',
                                                                'PCWLT',
                                                                ]
                                             },
                                            
                }
    
    return scenarii


def noise_scenarii():
# ------------------------------------------------------------- #
# uniform root distribution **reference model with varying noise level**
# same update frequency, same parameters updated changes (['ic', 'ZROOT','PCREF'])
# ------------------------------------------------------------- #

    scenarii = {
        
                'uniroot_ic_PCREF_ZROOT_noise5': 
                                            {'per_type': [None,None,None],
                                             'per_name':['ic', 'ZROOT','PCREF'],
                                             'per_nom':[IC_NOM,UNBIASED_ZROOT_NOM,UNBIASED_PCREF_NOM],
                                             'per_mean':[IC_NOM,UNBIASED_ZROOT_NOM,UNBIASED_PCREF_NOM],
                                             'per_sigma': [IC_SIGMA,ZROOT_SIGMA,PCREF_SIGMA],
                                             'per_bounds': [None,dict(ZROOT_BOUNDS),None],
                                             'sampling_type': ['normal']*3,
                                             'transf_type':[None,None,None],
                                             'ref_scenario': 'model_uni_root_ArchiePert0_f1_noise5', 
                                             'listUpdateParm': ['St. var.', 'ZROOT','PCREF']
                                             },
                                            
                'uniroot_ic_PCREF_ZROOT_noise10': 
                                            {'per_type': [None,None,None],
                                             'per_name':['ic', 'ZROOT','PCREF'],
                                             'per_nom':[IC_NOM,UNBIASED_ZROOT_NOM,UNBIASED_PCREF_NOM],
                                             'per_mean':[IC_NOM,UNBIASED_ZROOT_NOM,UNBIASED_PCREF_NOM],
                                             'per_sigma': [IC_SIGMA,ZROOT_SIGMA,PCREF_SIGMA],
                                             'per_bounds': [None,dict(ZROOT_BOUNDS),None],
                                             'sampling_type': ['normal']*3,
                                             'transf_type':[None,None,None],
                                             'ref_scenario': 'model_uni_root_ArchiePert0_f1_noise10', 
                                             'listUpdateParm': ['St. var.', 'ZROOT','PCREF']
                                             },
                'uniroot_ic_PCREF_ZROOT_noise15': 
                                            {'per_type': [None,None,None],
                                             'per_name':['ic', 'ZROOT','PCREF'],
                                             'per_nom':[IC_NOM,UNBIASED_ZROOT_NOM,UNBIASED_PCREF_NOM],
                                             'per_mean':[IC_NOM,UNBIASED_ZROOT_NOM,UNBIASED_PCREF_NOM],
                                             'per_sigma': [IC_SIGMA,ZROOT_SIGMA,PCREF_SIGMA],
                                             'per_bounds': [None,dict(ZROOT_BOUNDS),None],
                                             'sampling_type': ['normal']*3,
                                             'transf_type':[None,None,None],
                                             'ref_scenario': 'model_uni_root_ArchiePert0_f1_noise15', 
                                             'listUpdateParm': ['St. var.', 'ZROOT','PCREF']
                                             },
                                            
            }
        
    return scenarii


def UpdFreq_scenarii():
# ------------------------------------------------------------- #
# uniform roots
# variable update frequency, nb of parameters updated UNchanges
# ------------------------------------------------------------- #
    scenarii = {
                'uniroot_ic_PCREF_ZROOT_updPCREF_ZROOT_updf1': 
                                                    {'per_type': [None,None,None],
                                                     'per_name':['ic', 'ZROOT','PCREF'],
                                                     'per_nom':[IC_NOM,UNBIASED_ZROOT_NOM,UNBIASED_PCREF_NOM],
                                                     'per_mean':[IC_NOM,UNBIASED_ZROOT_NOM,UNBIASED_PCREF_NOM],
                                                     'per_sigma': [IC_SIGMA,ZROOT_SIGMA,PCREF_SIGMA],
                                                     'per_bounds': [None,dict(ZROOT_BOUNDS),None],
                                                     'sampling_type': ['normal']*3,
                                                     'transf_type':[None,None,None],
                                                     'ref_scenario': 'model_uni_root_ArchiePert0_f1_noise5', 
                                                     'listUpdateParm': ['St. var.', 'ZROOT','PCREF']
                                                     },
                'uniroot_ic_PCREF_ZROOT_updPCREF_ZROOT_updf3': 
                                                     {'per_type': [None,None,None],
                                                     'per_name':['ic', 'ZROOT','PCREF'],
                                                     'per_nom':[IC_NOM,UNBIASED_ZROOT_NOM,UNBIASED_PCREF_NOM],
                                                     'per_mean':[IC_NOM,UNBIASED_ZROOT_NOM,UNBIASED_PCREF_NOM],
                                                     'per_sigma': [IC_SIGMA,ZROOT_SIGMA,PCREF_SIGMA],
                                                     'per_bounds': [None,dict(ZROOT_BOUNDS),None],
                                                     'sampling_type': ['normal']*3,
                                                     'transf_type':[None,None,None],
                                                     'ref_scenario': 'model_uni_root_ArchiePert0_f1_noise5', 
                                                     'listUpdateParm': ['St. var.', 'ZROOT','PCREF']
                                                     },
                'uniroot_ic_PCREF_ZROOT_updPCREF_ZROOT_updf6': 
                                                    {'per_type': [None,None,None],
                                                     'per_name':['ic', 'ZROOT','PCREF'],
                                                     'per_nom':[IC_NOM,UNBIASED_ZROOT_NOM,UNBIASED_PCREF_NOM],
                                                     'per_mean':[IC_NOM,UNBIASED_ZROOT_NOM,UNBIASED_PCREF_NOM],
                                                     'per_sigma': [IC_SIGMA,ZROOT_SIGMA,PCREF_SIGMA],
                                                     'per_bounds': [None,dict(ZROOT_BOUNDS),None],
                                                     'sampling_type': ['normal']*3,
                                                     'transf_type':[None,None,None],
                                                     'ref_scenario': 'model_uni_root_ArchiePert0_f1_noise5', 
                                                     'listUpdateParm': ['St. var.', 'ZROOT','PCREF']
                                                     },
                }
    return scenarii

    
def Feddes_UniRoots_scenarii():
# ------------------------------------------------------------- #
# uniform roots
# same update frequency, nb of parameters updated changes
# ------------------------------------------------------------- #
    scenarii = {
                'uniroot_ic_PCREF_ZROOT_updPCREF_ZROOT': 
                                                    {'per_type': [None,None,None],
                                                     'per_name':['ic', 'ZROOT','PCREF'],
                                                     'per_nom':[IC_NOM,UNBIASED_ZROOT_NOM,UNBIASED_PCREF_NOM],
                                                     'per_mean':[IC_NOM,UNBIASED_ZROOT_NOM,UNBIASED_PCREF_NOM],
                                                     'per_sigma': [IC_SIGMA,ZROOT_SIGMA,PCREF_SIGMA],
                                                     'per_bounds': [None,dict(ZROOT_BOUNDS),None],
                                                     'sampling_type': ['normal']*3,
                                                     'transf_type':[None,None,None],
                                                     'ref_scenario': 'model_uni_root_ArchiePert0_f1_noise5', 
                                                     'listUpdateParm': ['St. var.', 'ZROOT','PCREF']
                                                     },
        
                'uniroot_ic_PCREF_ZROOT_updPCREF_ZROOT_BIAISED': 
                                                    {'per_type': [None,None,None],
                                                     'per_name':['ic', 'ZROOT','PCREF'],
                                                     'per_nom':[IC_NOM,BIASED_ZROOT_NOM,BIASED_PCREF_NOM],
                                                     'per_mean':[IC_NOM,BIASED_ZROOT_NOM,BIASED_PCREF_NOM],
                                                     'per_sigma': [IC_SIGMA,ZROOT_SIGMA,PCREF_SIGMA],
                                                     'per_bounds': [None,dict(ZROOT_BOUNDS),None],
                                                     'sampling_type': ['normal']*3,
                                                     'transf_type':[None,None,None],
                                                     'ref_scenario': 'model_uni_root_ArchiePert0_f1_noise5', 
                                                     'listUpdateParm': ['St. var.', 'ZROOT','PCREF']
                                                     },
                'uniroot_ic_PCREF_ZROOT_updPCREF_ZROOT_OVER_BIAISED': 
                                                    {'per_type': [None,None,None],
                                                     'per_name':['ic', 'ZROOT','PCREF'],
                                                     'per_nom':[IC_NOM,BIASED_OVER_ZROOT_NOM,BIASED_PCREF_NOM],
                                                     'per_mean':[IC_NOM,BIASED_OVER_ZROOT_NOM,BIASED_PCREF_NOM],
                                                     'per_sigma': [IC_SIGMA,ZROOT_SIGMA,PCREF_SIGMA],
                                                     # prior mean 0.5 m = column bottom: kept as in 2023 (open question), only min raised
                                                     'per_bounds': [None,{'min':ZROOT_BOUNDS['min'],'max':0.5},None],
                                                     'sampling_type': ['normal']*3,
                                                     'transf_type':[None,None,None],
                                                     'ref_scenario': 'model_uni_root_ArchiePert0_f1_noise5', 
                                                     'listUpdateParm': ['St. var.', 'ZROOT','PCREF']
                                                     },                                       
                                                    
                                                    
                }
    return scenarii
    

def Archie_Pert_scenarii():
# ------------------------------------------------------------- #
# solution with **reference model** Archie parameters perturbated
# same update frequency, nb of Archie parameters pertubated/updated changes
# ------------------------------------------------------------- #
    scenarii = {
        
        
                'uniroot_archie_ic_withArchiPert': {'per_type': [None],
                                                'per_name':['ic'],
                                                'per_nom':[IC_NOM],
                                                'per_mean':[IC_NOM],
                                                'per_sigma': [IC_SIGMA],
                                                'transf_type':[None],
                                                'ref_scenario': 'model_uni_root_ArchiePert0.45_f1_noise5', 
                                                'listUpdateParm': ['St. var.'],
                                                },
                   
                'uniroot_archie_a_por_rfluid_withUpd': {'per_type': [None,None,None,None],
                                        'per_name':['ic', 'a_Archie','porosity','rFluid_Archie'],
                                        'per_nom':[IC_NOM,A_ARCHIE_NOM,POROSITY_NOM,rFLUID_ARCHIE_NOM],
                                        'per_mean':[IC_NOM,A_ARCHIE_NOM,POROSITY_NOM,rFLUID_ARCHIE_NOM],
                                        'per_sigma': [IC_SIGMA,A_ARCHIE_SIGMA,POROSITY_SIGMA,rFLUID_ARCHIE_SIGMA],
                                        'transf_type':[None,None,None,None],
                                        'ref_scenario': 'model_uni_root_ArchiePert0.45_f1_noise5', 
                                        'listUpdateParm': ['St. var.','a_Archie','porosity','rFluid_Archie'],
                                        },

                'uniroot_ic_PCREF_ZROOT_ARCHIE_updPCREF_ZROOT_ARCHIE': 
                                                    {'per_type': [None,None,None,None,None,None],
                                                     'per_name':['ic', 'ZROOT','PCREF','a_Archie','porosity','rFluid_Archie'],
                                                     'per_nom':[IC_NOM,UNBIASED_ZROOT_NOM,UNBIASED_PCREF_NOM,A_ARCHIE_NOM,POROSITY_NOM,rFLUID_ARCHIE_NOM],
                                                     'per_mean':[IC_NOM,UNBIASED_ZROOT_NOM,UNBIASED_PCREF_NOM,A_ARCHIE_NOM,POROSITY_NOM,rFLUID_ARCHIE_NOM],
                                                     'per_sigma': [IC_SIGMA,ZROOT_SIGMA,PCREF_SIGMA,A_ARCHIE_SIGMA,POROSITY_SIGMA,rFLUID_ARCHIE_SIGMA],
                                                     'per_bounds': [None,dict(ZROOT_BOUNDS),None,None,None,None],
                                                     'sampling_type': ['normal']*6,
                                                     'transf_type':[None,None,None,None,None,None],
                                                     'ref_scenario': 'model_uni_root_ArchiePert0.45_f1_noise5', 
                                                     'listUpdateParm': ['St. var.','a_Archie','porosity','rFluid_Archie', 'ZROOT','PCREF']
                                                     },
                'uniroot_ic_PCREF_ZROOT_ARCHIE_overPOROS_updPCREF_ZROOT_ARCHIE': 
                                                    {'per_type': [None,None,None,None,None,None],
                                                     'per_name':['ic', 'ZROOT','PCREF','a_Archie','porosity','rFluid_Archie'],
                                                     'per_nom':[IC_NOM,UNBIASED_ZROOT_NOM,UNBIASED_PCREF_NOM,A_ARCHIE_NOM,POROSITY_OVER_NOM,rFLUID_ARCHIE_NOM],
                                                     'per_mean':[IC_NOM,UNBIASED_ZROOT_NOM,UNBIASED_PCREF_NOM,A_ARCHIE_NOM,POROSITY_OVER_NOM,rFLUID_ARCHIE_NOM],
                                                     'per_sigma': [IC_SIGMA,ZROOT_SIGMA,PCREF_SIGMA,A_ARCHIE_SIGMA,POROSITY_SIGMA,rFLUID_ARCHIE_SIGMA],
                                                     'per_bounds': [None,dict(ZROOT_BOUNDS),None,None,None,None],
                                                     'sampling_type': ['normal']*6,
                                                     'transf_type':[None,None,None,None,None,None],
                                                     'ref_scenario': 'model_uni_root_ArchiePert0.45_f1_noise5', 
                                                     'listUpdateParm': ['St. var.','a_Archie','porosity','rFluid_Archie', 'ZROOT','PCREF']
                                                     },
                                                    
                                                    
                                                    
                }

    return scenarii


def damping_scenarii():
# ------------------------------------------------------------- #
# uniform roots
# same update frequency, nb of parameters updated changes
# ------------------------------------------------------------- #
    scenarii = {
                'DAMPING1.2_uniroot_ic_PCREF_ZROOT_updPCREF_ZROOT_BIAISED': 
                                                    {'per_type': [None,None,None],
                                                     'per_name':['ic', 'ZROOT','PCREF'],
                                                     'per_nom':[IC_NOM,BIASED_ZROOT_NOM,BIASED_PCREF_NOM],
                                                     'per_mean':[IC_NOM,BIASED_ZROOT_NOM,BIASED_PCREF_NOM],
                                                     'per_sigma': [IC_SIGMA,ZROOT_SIGMA,PCREF_SIGMA],
                                                     'per_bounds': [None,dict(ZROOT_BOUNDS),None],
                                                     'sampling_type': ['normal']*3,
                                                     'transf_type':[None,None,None],
                                                     'ref_scenario': 'model_uni_root_ArchiePert0_f1_noise5', 
                                                     'listUpdateParm': ['St. var.', 'ZROOT','PCREF']
                                                     },

                'DAMPING1.2uniroot_ic_PCREF_ZROOT_ARCHIE_updPCREF_ZROOT_ARCHIE': 
                                                    {'per_type': [None,None,None,None,None,None],
                                                     'per_name':['ic', 'ZROOT','PCREF','a_Archie','porosity','rFluid_Archie'],
                                                     'per_nom':[IC_NOM,UNBIASED_ZROOT_NOM,UNBIASED_PCREF_NOM,A_ARCHIE_NOM,POROSITY_NOM,rFLUID_ARCHIE_NOM],
                                                     'per_mean':[IC_NOM,UNBIASED_ZROOT_NOM,UNBIASED_PCREF_NOM,A_ARCHIE_NOM,POROSITY_NOM,rFLUID_ARCHIE_NOM],
                                                     'per_sigma': [IC_SIGMA,ZROOT_SIGMA,PCREF_SIGMA,A_ARCHIE_SIGMA,POROSITY_SIGMA,rFLUID_ARCHIE_SIGMA],
                                                     'per_bounds': [None,dict(ZROOT_BOUNDS),None,None,None,None],
                                                     'sampling_type': ['normal']*6,
                                                     'transf_type':[None,None,None,None,None,None],
                                                     'ref_scenario': 'model_uni_root_ArchiePert1_f1_noise5', 
                                                     'listUpdateParm': ['St. var.','a_Archie','porosity','rFluid_Archie', 'ZROOT','PCREF']
                                                     },
                                                    
                }
    return scenarii

def Feddes_HetRoots_scenarii():
# ------------------------------------------------------------- #
# Heteregeneous roots reference model
# same update frequency, nb of Feddes parameters updated changes
# biaised or not initial perturbation
# ------------------------------------------------------------- #
    scenarii = {       
                    'hetroot_ic': {'per_type': [None],
                                        'per_name':['ic'],
                                        'per_nom':[-5],
                                        'per_mean':[-5],
                                        'per_sigma': [1.75],
                                        'transf_type':[None],
                                        'ref_scenario': 'model_het_root_ArchiePert0_f1_noise5', 
                                        'listUpdateParm': ['St. var.'],
                                        },
                                                                                               
                    'hetroot_ic_PCREF_ZROOT_updPCREF_ZROOT_unbiased_mean': 
                                                        {'per_type': [None,None,'additive'],
                                                         'per_name':['ic', 'ZROOT','PCREF'],
                                                         # PCREF: one entry per vegetation class (2 rows in the
                                                         # het-root Feddes table), same values as the 2023 scalar
                                                         'per_nom':[-5,[0.001,0.4],[-4,-4]],
                                                         'per_mean':[-5,[0.001,0.4],[-1,-1]],
                                                         'per_sigma': [1.75,[5e-3,5e-3],[1.55,1.55]],
                                                         'per_bounds': [None,[dict(ZROOT_BOUNDS)]*2,None],
                                                         'sampling_type': ['normal']*3,
                                                         'transf_type':[None,None,None],
                                                         'ref_scenario': 'model_het_root_ArchiePert0_f1_noise5', 
                                                         'listUpdateParm': ['St. var.', 'ZROOT','PCREF']
                                                         },
                }
    
    return scenarii

                
    return scenarii


# ------------------------------------------------------------- #
# Prior study (2026-12): ZROOT biased or not x PCREF biased or not,
# uniform and heterogeneous roots. Same prior width in every case, only the
# centre moves: biased = 1.5 prior sd from the truth. Truncated normal priors
# inside physical bounds, updated in log-ratio space (pyCATHY transf_type
# 'log-ratio', bounds = per_bounds), so no member is clipped onto a bound.
# ------------------------------------------------------------- #
PRIOR_BIAS_SD = 1.5
PCREF_BOUNDS = {'min': -10, 'max': -1}     # typical Feddes h3 range (m)
PRIOR_PCREF_SIGMA = 1.5
PRIOR_ZROOT_SIGMA = {'uni': [0.05], 'het': [0.02, 0.05]}   # per vegetation class
# prior 2x2: initial-condition spread kept small (truth = IC_NOM). With IC_SIGMA = 1.75 m the
# ic dominates the ERT response (Morris: ~100x ZROOT) and soaks up the update; ES-MDA does not
# update the ic at all.
PRIOR_IC_SIGMA = 0.5
PRIOR_TRUTH = {'uni': {'ZROOT': [0.4], 'PCREF': [-5.0],
                       'ref': 'model_uni_root_ArchiePert0_f1_noise5'},
               'het': {'ZROOT': [0.001, 0.4], 'PCREF': [-5.0, -5.0],
                       'ref': 'model_het_root_ArchiePert0_f1_noise5'}}


def _prior_centre(truth, sd, biased, direction):
    """Truth, or truth moved by PRIOR_BIAS_SD prior sd (direction +1 / -1)."""
    return [t + direction * PRIOR_BIAS_SD * s if biased else t for t, s in zip(truth, sd)]


def prior_2x2_scenarii():
    scenarii = {}
    for case, tr in PRIOR_TRUTH.items():
        nveg = len(tr['ZROOT'])
        z_sd = PRIOR_ZROOT_SIGMA[case]
        p_sd = [PRIOR_PCREF_SIGMA] * nveg
        for zb in (False, True):
            for pb in (False, True):
                # ZROOT biased shallow (deeper for the root-free class 1 of het, at the bound);
                # PCREF biased wetter (less negative)
                z_dir = [(-1 if z > 0.01 else 1) for z in tr['ZROOT']]
                z_mean = [_prior_centre([t], [s], zb, d)[0] for t, s, d in zip(tr['ZROOT'], z_sd, z_dir)]
                p_mean = _prior_centre(tr['PCREF'], p_sd, pb, +1)
                one = (lambda v: v[0]) if nveg == 1 else (lambda v: list(v))
                bounds = (lambda b: dict(b)) if nveg == 1 else (lambda b: [dict(b)] * nveg)
                name = f"{case}root_Z{'b' if zb else 'u'}_P{'b' if pb else 'u'}"
                scenarii[name] = {
                    'per_type': [None, None, None],
                    'per_name': ['ic', 'ZROOT', 'PCREF'],
                    'per_nom': [IC_NOM, one(z_mean), one(p_mean)],
                    'per_mean': [IC_NOM, one(z_mean), one(p_mean)],
                    'per_sigma': [PRIOR_IC_SIGMA, one(z_sd), one(p_sd)],
                    'per_bounds': [None, bounds(ZROOT_BOUNDS), bounds(PCREF_BOUNDS)],
                    'sampling_type': ['normal'] * 3,
                    'transf_type': [None, 'log-ratio', 'log-ratio'],
                    'ref_scenario': tr['ref'],
                    'listUpdateParm': ['St. var.', 'ZROOT', 'PCREF'],
                }
    return scenarii


# heterogeneous roots, uninformed root map (Ben, 22 Dec 2026): both classes start at ZROOT 0.40 m, so the
# prior does not know that class 1 (x < 0.2 m) has no roots (truth 0.001 m). sd 0.05 m for both classes,
# truncated at ZROOT_BOUNDS max 0.45 m (0.5 m = column bottom crashes CATHY). PCREF as in prior_2x2.
PRIOR_Z04_MEAN = 0.40
PRIOR_Z04_SIGMA = 0.05


def prior_z04_scenarii():
    tr = PRIOR_TRUTH['het']
    nveg = len(tr['ZROOT'])
    p_sd = [PRIOR_PCREF_SIGMA] * nveg
    scenarii = {}
    for pb in (False, True):
        p_mean = _prior_centre(tr['PCREF'], p_sd, pb, +1)
        scenarii[f"hetroot_Z04_P{'b' if pb else 'u'}"] = {
            'per_type': [None, None, None],
            'per_name': ['ic', 'ZROOT', 'PCREF'],
            'per_nom': [IC_NOM, [PRIOR_Z04_MEAN] * nveg, list(p_mean)],
            'per_mean': [IC_NOM, [PRIOR_Z04_MEAN] * nveg, list(p_mean)],
            'per_sigma': [PRIOR_IC_SIGMA, [PRIOR_Z04_SIGMA] * nveg, p_sd],
            'per_bounds': [None, [dict(ZROOT_BOUNDS)] * nveg, [dict(PCREF_BOUNDS)] * nveg],
            'sampling_type': ['normal'] * 3,
            'transf_type': [None, 'log-ratio', 'log-ratio'],
            'ref_scenario': tr['ref'],
            'listUpdateParm': ['St. var.', 'ZROOT', 'PCREF'],
        }
    return scenarii


# realistic forcings without PRD (Ben, 22 Dec 2026; prepare_ref_scenario_paper.FORCINGS): the heterogeneous
# root twin with the biased prior of prior_2x2 (hetroot_Zb_Pb), against a reference run with forcing F<k>
FORCING_KEYS = ('F1', 'F2')


def forcing_scenarii():
    base = prior_2x2_scenarii()['hetroot_Zb_Pb']
    scenarii = {}
    for k in FORCING_KEYS:
        sc = dict(base)
        sc['ref_scenario'] = PRIOR_TRUTH['het']['ref'] + '_' + k
        scenarii[f'hetroot_Zb_Pb_{k}'] = sc
    return scenarii


# ZROOT only (Ben, 23 Dec 2026: "forget about pcref in all runs"): PCREF is not estimated; it stays at its
# true value (-5 m, Ben's choice) in every member (sd 0, not in the update list). Priors: the biased one of
# prior_2x2 (Zb: ZROOT0 0.03, ZROOT1 0.32) and the uninformed one of prior_z04 (both classes 0.40), against
# the 3-day reference ('paper') and the 14-day forcings F1/F2.
ZROOT_ONLY_FORCINGS = ('paper', 'F1', 'F2', 'F1L')   # F1L = F1 over 28 days (sc 6-7)


def zroot_only_scenarii():
    tr = PRIOR_TRUTH['het']
    nveg = len(tr['ZROOT'])
    priors = {'Zb': prior_2x2_scenarii()['hetroot_Zb_Pu'], 'Z04': prior_z04_scenarii()['hetroot_Z04_Pu']}
    scenarii = {}
    for forcing in ZROOT_ONLY_FORCINGS:
        ref = tr['ref'] if forcing == 'paper' else tr['ref'] + '_' + forcing
        for pk, base in priors.items():
            sc = {k: (list(v) if isinstance(v, list) else v) for k, v in base.items()}
            sc['per_nom'][2] = list(tr['PCREF'])
            sc['per_mean'][2] = list(tr['PCREF'])
            sc['per_sigma'][2] = [0.0] * nveg
            sc['ref_scenario'] = ref
            sc['listUpdateParm'] = ['St. var.', 'ZROOT']
            scenarii[f'hetroot_{pk}_zonly_{forcing}'] = sc
    return scenarii
