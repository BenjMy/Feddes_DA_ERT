#!/bin/bash
# conda activate py39
echo "Good night world!"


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



# ........................................................................................
# ........................................................................................
# ............................... Feddes_UniRoots_scenarii ...............................
# ........................................................................................
# ........................................................................................


# --- WITH parameter update ---
# ooooooooooooooooooooooooooooo

python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 # "WORKING" with sigma root 5e-3
# CCC ZROOT update is strongly affected by the irrigation


		# ---- Ensemble size variation for SC0 ----------
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 64 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05

python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 128 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05


		# ---- Update frequency ----------
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 -freq 2

python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 -freq 4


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
# .................................. Noise ...............................................
# ........................................................................................
# ........................................................................................


# --- WITHOUT parameter update --- SC0 to SC2
# oooooooooooooooooooooooooooooooooooooooooooo

# Noise sol: 5%
# oooooooooooooo

python run_rhizo_withDA_paper.py -study noise -sc 0 -nens 32 -openLoop 1 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05

# Noise sol: 10% ---SC1
# oooooooooooooo

python run_rhizo_withDA_paper.py -study noise -sc 1 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.10 

# Noise sol: 15% --SC2
# oooooooooooooo
python run_rhizo_withDA_paper.py -study noise -sc 2 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.15 


# noise DA data 5%
# ------------------
python run_rhizo_withDA_paper.py -study noise -sc 2 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 # not tested yet

# noise DA data 10%
# ------------------
python run_rhizo_withDA_paper.py -study noise -sc 2 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.10 # not tested yet

# noise DA data 15%
# ------------------
python run_rhizo_withDA_paper.py -study noise -sc 2 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05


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

