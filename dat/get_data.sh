#!/bin/bash

echo "Downloading GW170817..."
wget https://dcc.ligo.org/public/0152/P1800115/012/Parametrized-EoS_nomaxmass_posterior_samples.dat
mv Parametrized-EoS_nomaxmass_posterior_samples.dat GW170817.dat

echo "Downloading NICER+XMM, J0740"
wget https://zenodo.org/records/4670689/files/NICER+XMM-relative_J0740_RM.txt 
mv NICER+XMM-relative_J0740_RM.txt NICER+XMM_J0740_RM.txt
wget https://zenodo.org/records/3473466/files/J0030_3spot_RM.txt 
mv J0030_3spot_RM.txt NICER_J0030_RM.txt


