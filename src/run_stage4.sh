export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 stage4_shap.py 0 2 > ../results/logs/shap_0.log 2>&1 &
python3 stage4_shap.py 1 2 > ../results/logs/shap_1.log 2>&1 &
wait
# timing runs alone so nothing else competes for the processor
python3 stage4_timing.py > ../results/logs/timing.log 2>&1
