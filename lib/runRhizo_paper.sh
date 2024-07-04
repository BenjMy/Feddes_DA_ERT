#!/bin/bash

echo "Good night world!"

# .................................................
# In this study we define different **reference models** (our observation data) and **assimilation scenarii** (our algoritm combining model forecast and geophysical data assimilation)
#
# Reference models: hydrogeological model + ER forward modelling to generate our observation dataset
# reference model are running with rhizo_ref_scenario_paper.py
# - With or without uniform roots
# - With or without uniform soil composition
# - With varying noise levels + Archie parameters perturbation
# - with varying observations frequency
#
#  Assimilation scenarii
#  Assimilation scenarii are defined in DA_scenarii_paper.py
# - Test: some testing
# - noise scenario: **reference model with varying noise level**
# - UpdFreq_scenarii: **variable update frequency**
# - Archie_Pert_scenarii 

# Steps to generate the figures 
# .................................................
# step 0: activate the conda env (pietra)
# step 1: Run the reference model and collect the results using python rhizo_ref_scenario_paper.py
# step 2: Plot the solution for the reference scenario --> python rhizo_ref_scenario_paper.py
# step 3: Run different assimilation scenario for the given reference model --> python rhizo_plot_sol_paper.py
# step 4: Plot the solution of the assimilation --> python rhizo_plot_paper.py --idSimu 14
# step 5: compare for the same reference model different scenario  --> python compare_sc_paper.py +IDSOLUTION +IDSCENARIO


# all the simulations are logged and save into a csv file

# .................................................

# possibile DAtype arguments:
# ---------------------------
# enkf_Evensen2009_Sakov, enkf_analysis_inflation


# Other arguments:
# ---------------
# - openLoop (1 or 0)
# - damping (>=1)


# Log issues:
# -----------
# - why multiple parameters update PCREF, Zroot doesnt follow the same trend (update independently) while Ks1 ks2 does not??
# - evaluate data error level comparison with ecart type of data series
# - lift gaussian hyp by transf data  https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2011WR010462
# - rmse param https://www.mdpi.com/2227-7390/8/1/134/htm
# - Wasserstein space

# Solution (forward modelling)

python rhizo_ref_scenario_paper.py
python rhizo_plot_sol_paper.py


#%% Validated

python run_rhizo_withDA_paper.py -study test -sc 0 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e99 -damping 1 # right noise estimate
python run_rhizo_withDA_paper.py -study test -sc 0 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 2.25 -damping 1 # right noise estimate

python run_rhizo_withDA_paper.py -study test -sc 0 -nens 32 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 9999 -damping 1 # right noise estimate
python run_rhizo_withDA_paper.py -study test -sc 0 -nens 32 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 2.25 -damping 1 # right noise estimate


# Plot results:
# -----------
# python rhizo_plot_paper.py --idSimu 0
# python compare_sc_paper.py --idSimus 1 2

# .................................................



# ........................................................................................
# ........................................................................................
# .................................. Noise ...............................................
# ........................................................................................
# ........................................................................................


# --- WITHOUT parameter update --- SC0 to SC2
# oooooooooooooooooooooooooooooooooooooooooooo

# In [14]: data_measure_df.loc[data_measure_df.index[20]]['data']['rhoa'].std()
# Out[14]: 1.5384993944854701

# In [15]: 1.5*1.5
# Out[15]: 2.25

# In [16]: 5*2.25
# Out[16]: 11.25

# Noise sol: 5%
# oooooooooooooo

python run_rhizo_withDA_paper.py -study noise -sc 0 -nens 64 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e-2 -damping 1 # right noise estimate
python run_rhizo_withDA_paper.py -study noise -sc 0 -nens 64 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 2.25 -damping 1 # right noise estimate
python run_rhizo_withDA_paper.py -study noise -sc 0 -nens 64 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e2 -damping 1 # overestimated noise estimate
python run_rhizo_withDA_paper.py -study noise -sc 0 -nens 64 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e3 -damping 1 # overestimated noise estimate

# Noise sol: 10% ---SC1
# oooooooooooooo
# python run_rhizo_withDA_paper.py -study noise -sc 1 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 2.25 # 


# Noise sol: 15% --SC2
# oooooooooooooo

python run_rhizo_withDA_paper.py -study noise -sc 2 -nens 64 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e3 -damping 1 # overestimated noise estimate
python run_rhizo_withDA_paper.py -study noise -sc 2 -nens 64 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e2 -damping 1 # overestimated noise estimate
python run_rhizo_withDA_paper.py -study noise -sc 2 -nens 64 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 2.25 -damping 1 # right noise estimate
python run_rhizo_withDA_paper.py -study noise -sc 2 -nens 64 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e-2 -damping 1 # right noise estimate


# ........................................................................................
# ........................................................................................
# .................................. Ensemble size .......................................
# ........................................................................................
# ........................................................................................

python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 16 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 32 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 64 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 128 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 256 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 1e2 -damping 1



# ........................................................................................
# ........................................................................................
# .................................. param update type ...................................
# ........................................................................................
# ........................................................................................
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 32 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 32 -openLoop 0 -DAtype enkf_analysis_inflation_multiparm -dataErr 1e2 -damping 1


python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 128 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 128 -openLoop 0 -DAtype enkf_dual_analysis -dataErr 1e2 -damping 1

# ........................................................................................
# ........................................................................................
# .................................. Update freq   .......................................
# ........................................................................................
# ........................................................................................



python run_rhizo_withDA_paper.py -study freq -freq 6 -sc 2 -nens 32 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study freq -freq 3 -sc 1 -nens 32 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study freq -freq 1 -sc 0 -nens 32 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 1e2 -damping 1

# ........................................................................................
# ........................................................................................
# ............................... Feddes_UniRoots_scenarii ...............................
# ........................................................................................
# ........................................................................................



python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 32 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 32 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 1e2 -damping 1


python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 32 -openLoop 0 -DAtype enkf_dual_analysis -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 64 -openLoop 0 -DAtype enkf_dual_analysis -dataErr 1e2 -damping 1



# ........................................................................................
# ........................................................................................
# ............................... Feddes_UniRoots_scenarii BIASED ...............................
# ........................................................................................
# ........................................................................................


#python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 1  -freq 3 -nens 64 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 1 -nens 64 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 1 -nens 64 -openLoop 0 -DAtype enkf_analysis_inflation_multiparm -dataErr 1e2 -damping 1


#python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 1 -nens 32 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 1e2 -damping 1

python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 1 -nens 64 -openLoop 0 -DAtype enkf_dual_analysis -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 2 -nens 64 -openLoop 0 -DAtype enkf_dual_analysis -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 3 -nens 64 -openLoop 0 -DAtype enkf_dual_analysis -dataErr 1e2 -damping 1


# ........................................................................................
# ........................................................................................
# ............................... Feddes_UniRoots_scenarii BIASED + DAMPING ...............................
# ........................................................................................
# ........................................................................................


python run_rhizo_withDA_paper.py -study damping_scenarii -sc 0  -freq 1 -nens 32 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 1e2 -damping 1.2

python run_rhizo_withDA_paper.py -study damping_scenarii -sc 1  -freq 1 -nens 32 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 1e2 -damping 1.2
python run_rhizo_withDA_paper.py -study damping_scenarii -sc 1  -freq 1 -nens 32 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 1e2 -damping 1

python run_rhizo_withDA_paper.py -study damping_scenarii -sc 1  -freq 1 -nens 64 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 1e2 -damping 1.2


# ........................................................................................
# ........................................................................................
# ............................. Archie_Pert_scenarii .....................................
# ........................................................................................
# ........................................................................................


# --- WITHOUT parameter update --- SC0
# oooooooooooooooooooooooooooooooooooo
python run_rhizo_withDA_paper.py -study Archie_Pert_scenarii -sc 0 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Archie_Pert_scenarii -sc 0 -nens 32 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Archie_Pert_scenarii -sc 0 -nens 32 -openLoop 0 -DAtype enkf_analysis_inflation_multiparm -dataErr 1e2 -damping 1


# --- WITH parameter update ---
# ooooooooooooooooooooooooooooo
python run_rhizo_withDA_paper.py -study Archie_Pert_scenarii -sc 1 -nens 32 -openLoop 0 -DAtype enkf_analysis_inflation_multiparm -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Archie_Pert_scenarii -sc 2 -nens 32 -openLoop 0 -DAtype enkf_analysis_inflation_multiparm -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Archie_Pert_scenarii -sc 1 -nens 32 -openLoop 0 -DAtype enkf_analysis_inflation_multiparm -dataErr 1e2 -damping 1.1
python run_rhizo_withDA_paper.py -study Archie_Pert_scenarii -sc 2 -nens 32 -openLoop 0 -DAtype enkf_analysis_inflation_multiparm -dataErr 1e2 -damping 1.1


python run_rhizo_withDA_paper.py -study Archie_Pert_scenarii -sc 2 -nens 128 -openLoop 0 -DAtype enkf_analysis_inflation_multiparm -dataErr 1e2 -damping 1

# ........................................................................................
# ........................................................................................
# ............................... Feddes_HetRoots_scenarii ...............................
# ........................................................................................
# ........................................................................................

# --- WITHOUT parameter update --- SC0
# oooooooooooooooooooooooooooooooooooo

python run_rhizo_withDA_paper.py -study Feddes_HetRoots_scenarii -sc 0  -freq 3 -nens 64 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Feddes_HetRoots_scenarii -sc 0  -nens 64 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Feddes_HetRoots_scenarii -sc 0  -nens 32 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 1e2 -damping 1

# --- WITH parameter update ---
# ooooooooooooooooooooooooooooo

# unbiaised mean --- SC1
# ------------------
python run_rhizo_withDA_paper.py -study Feddes_HetRoots_scenarii -sc 1 -nens 32 -openLoop 0 -DAtype enkf_analysis_inflation -dataErr 1e2 -damping 1






# ........................................................................................
# ........................................................................................
# .................................. Test ................................................
# ........................................................................................
# ........................................................................................

python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 16 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 1e99


python run_rhizo_withDA_paper.py -study test -sc 0 -nens 5 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 # WORKING
python run_rhizo_withDA_paper.py -study test -sc 0 -nens 5 -openLoop 1 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 # WORKING


python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 5 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 # "WORKING" with sigma root 5e-3
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 5 -openLoop 1 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 # "WORKING" with sigma root 5e-3




echo "Done great job!"

