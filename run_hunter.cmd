@echo off
cd /d "C:\Users\vcargotis\Favorites\Downloads\Quant Research"
set QR_DATASET=mt5
set QR_OBJECTIVE=sharpe
set QR_RESULTS_SUFFIX=_sharpe
".venv\Scripts\python.exe" -u src\hunt_forever.py >> "results_mt5_sharpe\hunt_forever.log" 2>> "results_mt5_sharpe\hunt_forever.err.log"
