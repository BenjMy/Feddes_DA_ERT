

echo "good luck"  

python run_rhizo_withDA_paper.py -study freq -freq 6 -sc 2 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study freq -freq 3 -sc 1 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study freq -freq 1 -sc 0 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e2 -damping 1


python run_rhizo_withDA_paper.py -study noise -sc 0 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e-2 -damping 1 # right noise estimate
python run_rhizo_withDA_paper.py -study noise -sc 0 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 2.25 -damping 1 # right noise estimate
python run_rhizo_withDA_paper.py -study noise -sc 0 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e2 -damping 1 # overestimated noise estimate
python run_rhizo_withDA_paper.py -study noise -sc 0 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e3 -damping 1 # overestimated noise estimate

# Noise sol: 10% ---SC1
# oooooooooooooo
python run_rhizo_withDA_paper.py -study noise -sc 1 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e3 -damping 1 # overestimated noise estimate
python run_rhizo_withDA_paper.py -study noise -sc 1 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e2 -damping 1 # overestimated noise estimate
python run_rhizo_withDA_paper.py -study noise -sc 1 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 2.25 -damping 1 # right noise estimate
python run_rhizo_withDA_paper.py -study noise -sc 1 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e-2 -damping 1 # right noise estimate



python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 16 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 64 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 128 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 256 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e2 -damping 1

python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 1 -nens 64 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 1 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e2 -damping 1

python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 1 -nens 64 -openLoop 0 -DAtype enkf_analysis_inflation_multiparm -dataErr 1e2 -damping 1



python run_rhizo_withDA_paper.py -study Archie_Pert_scenarii -sc 0 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e2 -damping 1
python run_rhizo_withDA_paper.py -study Archie_Pert_scenarii -sc 1 -nens 32 -openLoop 0 -DAtype enkf_Evensen2009 -dataErr 1e2 -damping 1



python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 1 -nens 5 -openLoop 0 -DAtype enkf_analysis_inflation_multiparm -dataErr 1e2 -damping 1.1
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 1 -nens 5 -openLoop 0 -DAtype enkf_analysis_inflation_multiparm -dataErr 1e2 -damping 1



python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 64 -openLoop 0 -DAtype enkf_analysis_inflation_multiparm -dataErr 1e2 -damping 1.1
python run_rhizo_withDA_paper.py -study Feddes_UniRoots_scenarii -sc 0 -nens 64 -openLoop 0 -DAtype enkf_analysis_inflation_multiparm -dataErr 1e2 -damping 1

