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


# Plot results:
# -----------
#python rhizo_plot_paper.py --idSimu 0

# .................................................





# ........................................................................................
# ........................................................................................
# .................................. Test ................................................
# ........................................................................................
# ........................................................................................


python run_rhizo_withDA_paper.py -study test -sc 0 -nens 5 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 # WORKING
python run_rhizo_withDA_paper.py -study test -sc 0 -nens 5 -openLoop 1 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 # WORKING


python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 5 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 # "WORKING" with sigma root 5e-3
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 5 -openLoop 1 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 # "WORKING" with sigma root 5e-3





# ........................................................................................
# ........................................................................................
# .................................. Noise ...............................................
# ........................................................................................
# ........................................................................................


# --- WITHOUT parameter update --- SC0 to SC2
# oooooooooooooooooooooooooooooooooooooooooooo

# Noise sol: 5%
# oooooooooooooo

python run_rhizo_withDA_paper.py -study noise -sc 0 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 # right noise estimate
python run_rhizo_withDA_paper.py -study noise -sc 0 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.15 # overestimated noise
python rhizo_plot_paper.py --idSimu 2


python compare_sc_paper.py --idSimu 1 2

# Noise sol: 10% ---SC1
# oooooooooooooo

python run_rhizo_withDA_paper.py -study noise -sc 1 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.10 

# Noise sol: 15% --SC2
# oooooooooooooo
python run_rhizo_withDA_paper.py -study noise -sc 2 -nens 32 -openLoop 1 -DAtype enkf_Evensen2009_Sakov -dataErr 0.15 


# noise DA data 5%
# ------------------
python run_rhizo_withDA_paper.py -study noise -sc 2 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 # underestimated noise

# noise DA data 10%
# ------------------
python run_rhizo_withDA_paper.py -study noise -sc 2 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.10 # underestimated noise

# noise DA data 15%
# ------------------
python run_rhizo_withDA_paper.py -study noise -sc 2 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05




# ........................................................................................
# ........................................................................................
# .................................. Ensemble size .......................................
# ........................................................................................
# ........................................................................................

python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 64 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 128 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05



# ........................................................................................
# ........................................................................................
# .................................. Update freq   .......................................
# ........................................................................................
# ........................................................................................

python run_rhizo_withDA_paper.py -study freq -sc 0 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05
python run_rhizo_withDA_paper.py -study freq -sc 1 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05

# ........................................................................................
# ........................................................................................
# ............................... Feddes_UniRoots_scenarii ...............................
# ........................................................................................
# ........................................................................................



python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 # "WORKING" with sigma root 5e-3
# CCC ZROOT update is strongly affected by the irrigation
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 32 -openLoop 1 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 # "WORKING" with sigma root 5e-3


# ........................................................................................
# ........................................................................................
# ............................... Feddes_HetRoots_scenarii ...............................
# ........................................................................................
# ........................................................................................

# --- WITHOUT parameter update --- SC0
# oooooooooooooooooooooooooooooooooooo

python run_rhizo_withDA_paper.py -study Feddes_HetRoots_scenarii -sc 0 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 



# --- WITH parameter update ---
# ooooooooooooooooooooooooooooo

# unbiaised mean --- SC1
# ------------------
python run_rhizo_withDA_paper.py -study Feddes_HetRoots_scenarii -sc 1 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 






# ........................................................................................
# ........................................................................................
# ............................. Archie_Pert_scenarii .....................................
# ........................................................................................
# ........................................................................................


# --- WITHOUT parameter update --- SC0
# oooooooooooooooooooooooooooooooooooo
python run_rhizo_withDA_paper.py -study Archie_Pert_scenarii -sc 0 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 # Working?



# --- WITH parameter update ---
# ooooooooooooooooooooooooooooo

# a poros rfluid pert no update
python run_rhizo_withDA_paper.py -study Archie_Pert_scenarii -sc 1 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05



echo "Done great job!"

