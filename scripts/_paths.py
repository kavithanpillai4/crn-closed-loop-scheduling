import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
RAW = os.path.join(ROOT, "results", "raw")
TAB = os.path.join(ROOT, "results", "tables")
FIG = os.path.join(ROOT, "figures")
for d in (RAW, TAB, FIG):
    os.makedirs(d, exist_ok=True)
N_RUNS = int(os.environ.get("N_RUNS", "20"))
