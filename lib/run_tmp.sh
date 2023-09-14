

echo "sc0 noise N=64"  # sc1 model noise level = 15%
python run_rhizo_withDA_paper.py -study noise -sc 0 -nens 64 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 # right noise estimate
python run_rhizo_withDA_paper.py -study noise -sc 0 -nens 64 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.15 # overestimated noise

echo "sc2 noise N=64" # sc2 model noise level = 15%
python run_rhizo_withDA_paper.py -study noise -sc 2 -nens 64 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.15 # right noise level
python run_rhizo_withDA_paper.py -study noise -sc 2 -nens 64 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 # underestimated noise

echo "Archie per" # sc0= wihtout pert/ sc1 = with
python run_rhizo_withDA_paper.py -study Archie_Pert_scenarii -sc 0 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 # Working?
python run_rhizo_withDA_paper.py -study Archie_Pert_scenarii -sc 1 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 # Working?
python run_rhizo_withDA_paper.py -study Archie_Pert_scenarii -freq 6 -sc 1 -nens 64 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05

echo "(Un)Biased uni root"
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -freq 1 -sc 0 -nens 64 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05 
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -freq 1 -sc 1 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05


echo "freq uni root"
python run_rhizo_withDA_paper.py -study freq -freq 1 -sc 0 -nens 64 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05
python run_rhizo_withDA_paper.py -study freq -freq 3 -sc 1 -nens 64 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05
python run_rhizo_withDA_paper.py -study freq -freq 6 -sc 2 -nens 64 -openLoop 0 -DAtype enkf_Evensen2009_Sakov -dataErr 0.05

