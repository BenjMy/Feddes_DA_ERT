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





                                                    
                                                    
