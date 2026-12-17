@echo off
cd /d "C:\Users\vcargotis\Favorites\Downloads\Quant Research"
".venv\Scripts\python.exe" -m streamlit run dashboard\app.py --server.port 8501 --server.headless true >> "dashboard.log" 2>> "dashboard.err.log"
