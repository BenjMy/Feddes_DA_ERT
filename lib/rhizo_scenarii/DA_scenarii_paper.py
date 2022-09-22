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

def load_scenario(study='hetsoil',**kwargs):
    
    if 'test' in study:
        scenarii = test()
    elif 'Feddes_UniRoots_scenarii' in study:
        scenarii = Feddes_UniRoots_scenarii()
    elif 'Feddes_HetRoots_scenarii' in study:
        scenarii = Feddes_HetRoots_scenarii()
    elif 'Archie_Pert_scenarii' in study:
        scenarii = Archie_Pert_scenarii()
    elif 'noise' in study:
        scenarii = noise_scenarii()
        
    return scenarii
        

def test():
# ------------------------------------------------------------- #
# Testing
# usually use an smaller ensemble size
# ------------------------------------------------------------- #
    scenarii = {

        
                    'uniroot_ic': {'per_type': [None],
                                        'per_name':['ic'],
                                        'per_nom':[-5],
                                        'per_mean':[-5],
                                        'per_sigma': [1.75],
                                        'transf_type':[None],
                                        'ref_scenario': 'model_uni_root_ArchiePert0_f1_noise5', 
                                        'listUpdateParm': ['St. var.'],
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
                                                    {'per_type': [None,None,'additive'],
                                                     'per_name':['ic', 'ZROOT','PCREF'],
                                                     'per_nom':[-5,0.4,-4],
                                                     'per_mean':[-5,0.4,-1],    
                                                     'per_sigma': [1.75,5e-3,1.55],
                                                     'per_bounds': [None,{'min':0,'max':0.5},None],
                                                     'sampling_type': ['normal']*3,
                                                     'transf_type':[None,None,None],
                                                     'ref_scenario': 'model_uni_root_ArchiePert0_f1_noise5', 
                                                     'listUpdateParm': ['St. var.', 'ZROOT','PCREF']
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
                                                         'per_nom':[-5,[0.001,0.4],-4],
                                                         'per_mean':[-5,[0.001,0.4],-1],
                                                         'per_sigma': [1.75,[5e-3,5e-3],1.55],
                                                         'per_bounds': [None,[{'min':0,'max':0.5}]*2,None],
                                                         'sampling_type': ['normal']*3,
                                                         'transf_type':[None,None,None],
                                                         'ref_scenario': 'model_het_root_ArchiePert0_f1_noise5', 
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
                                                'per_nom':[-5],
                                                'per_mean':[-5],
                                                'per_sigma': [1.75],
                                                'transf_type':[None],
                                                'ref_scenario': 'model_uni_root_ArchiePert0.45_f1_noise5', 
                                                'listUpdateParm': ['St. var.'],
                                                },
                   
                'uniroot_archie_a_por_rfluid_withUpd': {'per_type': [None,None,None,None],
                                        'per_name':['ic', 'a_Archie','porosity','rFluid_Archie'],
                                        'per_nom':[-5,1,0.55, 1],
                                        'per_mean':[-5,1,0.55, 1],
                                        'per_sigma': [1.75,0.05,0.05,5e-2],
                                        'transf_type':[None,None,None,None],
                                        'ref_scenario': 'model_uni_root_ArchiePert0.45_f1_noise5', 
                                        'listUpdateParm': ['St. var.','a_Archie','porosity','rFluid_Archie'],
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
                                            {'per_type': [None,None,'additive'],
                                             'per_name':['ic', 'ZROOT','PCREF'],
                                             'per_nom':[-5,0.4,-4],
                                             'per_mean':[-5,0.4,-1],
                                             'per_sigma': [1.75,5e-3,1.55],
                                             'per_bounds': [None,{'min':0,'max':0.5},None],
                                             'sampling_type': ['normal']*3,
                                             'transf_type':[None,None,None],
                                             'ref_scenario': 'model_uni_root_ArchiePert0_f1_noise5', 
                                             'listUpdateParm': ['St. var.', 'ZROOT','PCREF']
                                             },
                                            
                'uniroot_ic_PCREF_ZROOT_noise10': 
                                            {'per_type': [None,None,'additive'],
                                             'per_name':['ic', 'ZROOT','PCREF'],
                                             'per_nom':[-5,0.4,-4],
                                             'per_mean':[-5,0.4,-1],
                                             'per_sigma': [1.75,5e-3,1.55],
                                             'per_bounds': [None,{'min':0,'max':0.5},None],
                                             'sampling_type': ['normal']*3,
                                             'transf_type':[None,None,None],
                                             'ref_scenario': 'model_uni_root_ArchiePert0_f1_noise10', 
                                             'listUpdateParm': ['St. var.', 'ZROOT','PCREF']
                                             },
                'uniroot_ic_PCREF_ZROOT_noise15': 
                                            {'per_type': [None,None,'additive'],
                                             'per_name':['ic', 'ZROOT','PCREF'],
                                             'per_nom':[-5,0.4,-4],
                                             'per_mean':[-5,0.4,-1],
                                             'per_sigma': [1.75,5e-3,1.55],
                                             'per_bounds': [None,{'min':0,'max':0.5},None],
                                             'sampling_type': ['normal']*3,
                                             'transf_type':[None,None,None],
                                             'ref_scenario': 'model_uni_root_ArchiePert0_f1_noise15', 
                                             'listUpdateParm': ['St. var.', 'ZROOT','PCREF']
                                             },
                                            
            }
        
    return scenarii
                                                    
                                                    
