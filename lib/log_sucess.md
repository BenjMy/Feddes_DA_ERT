
## Feddes_UniRoots_scenarii

study                          Feddes_UniRoots_scenarii
sc                                                    0
ArchiePert                                         True
sol_noise_level                                    0.05
dataErr                                           100.0
nens                                                128
freq                                                  1
damping                                             1.0
DAtype                          enkf_analysis_inflation
listUpdateParm                     St. var. ZROOT PCREF
Biased                                              NaN
Gaussian                                            NaN
ref_scenario       model_uni_root_ArchiePert0_f1_noise5
datetime                     2024-06-26 22:32:59.276216
%rejected                                           NaN
full_run                                           True
RMS_final                                           NaN
openLoop                                              0
parallel                                              1
Name: 30, dtype: object


## Archie_Pert_scenarii


### SC1: 'a_Archie','porosity','rFluid_Archie'
study                                  Archie_Pert_scenarii
sc                                                        1
ArchiePert                                             True
sol_noise_level                                        0.05
dataErr                                               100.0
nens                                                    128
freq                                                      1
damping                                                 1.0
DAtype                    enkf_analysis_inflation_multiparm
listUpdateParm     St. var. a_Archie porosity rFluid_Archie
Biased                                                  NaN
Gaussian                                                NaN
ref_scenario        model_uni_root_ArchiePert0.45_f1_noise5
datetime                         2024-06-26 22:31:18.905639
%rejected                                               NaN
full_run                                               True
RMS_final                                               NaN
openLoop                                                  0
parallel                                                  1
Name: 28, dtype: object


### SC2: 'a_Archie','porosity','rFluid_Archie', 'ZROOT','PCREF'
study                                           Archie_Pert_scenarii
sc                                                                 2
ArchiePert                                                      True
sol_noise_level                                                 0.05
dataErr                                                        100.0
nens                                                             128
freq                                                               1
damping                                                          1.0
DAtype                             enkf_analysis_inflation_multiparm
listUpdateParm     St. var. a_Archie porosity rFluid_Archie ZROOT...
Biased                                                           NaN
Gaussian                                                         NaN
ref_scenario                 model_uni_root_ArchiePert0.45_f1_noise5
datetime                                  2024-06-26 22:31:30.303448
%rejected                                                        NaN
full_run                                                        True
RMS_final                                                        NaN
openLoop                                                           0
parallel                                                           1
Name: 29, dtype: object

