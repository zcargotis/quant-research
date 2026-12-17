# Strategy hunter on the MT5 dataset: score results_mt5 for robustness, then
# breed composites on the best markets. Pass-through args, e.g.:
#   .\run_search_mt5.ps1 --markets XAUUSD:1h --top 6 --trials 60
& "$PSScriptRoot\.venv\Scripts\python.exe" "$PSScriptRoot\src\search.py" --dataset mt5 @args
