"""
setup.py
One-command setup for TexMin Coal Mine Dashboard.
Run this ONCE before starting the dashboard.

Usage:  python setup.py
"""

import os, sys, subprocess

print("\n" + "="*55)
print("  TexMin Coal Mine AI Dashboard — Setup")
print("="*55 + "\n")

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# ── Step 1: Check dependencies ────────────────────────────────────────────────
print("Step 1/3 — Checking dependencies...")
missing = []
for pkg, import_name in [
    ("streamlit",     "streamlit"),
    ("pandas",        "pandas"),
    ("numpy",         "numpy"),
    ("altair",        "altair"),
    ("scikit-learn",  "sklearn"),
    ("xgboost",       "xgboost"),
]:
    try:
        __import__(import_name)
        print(f"  ✅ {pkg}")
    except ImportError:
        print(f"  ❌ {pkg} — MISSING")
        missing.append(pkg)

if missing:
    print(f"\n  Installing missing packages: {missing}")
    subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing)
    print("  ✅ Installed.\n")
else:
    print("  All dependencies OK.\n")

# ── Step 2: Generate data ─────────────────────────────────────────────────────
print("Step 2/3 — Generating 60 days of coal mine sensor data...")
os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
os.makedirs(os.path.join(ROOT, "saved_models"), exist_ok=True)
os.makedirs(os.path.join(ROOT, "config"), exist_ok=True)

# Create __init__.py files
for folder in ["config", "data", "models", "demo"]:
    p = os.path.join(ROOT, folder, "__init__.py")
    if not os.path.exists(p):
        open(p, "w").close()

from data.coal_mine_simulator import generate_all_historical_data
dfs = generate_all_historical_data(os.path.join(ROOT, "data"), n_days=60)
print("  ✅ Data generated.\n")

# ── Step 3: Train models ──────────────────────────────────────────────────────
print("Step 3/3 — Training AI models...")
from models.coal_mine_models import CoalMineModelManager
mgr     = CoalMineModelManager(os.path.join(ROOT, "saved_models"))
results = mgr.train(dfs["equipment"], dfs["safety"], dfs["production"])

for name, m in results.items():
    if m:
        roc = m.get("roc_auc", m.get("mae", "N/A"))
        print(f"  ✅ {name:20s}  ROC-AUC / MAE = {roc}")

mgr.save_all()
print("  ✅ Models saved to saved_models/\n")

print("="*55)
print("  SETUP COMPLETE")
print("="*55)
print("\nTo start the dashboard, run:")
print("  python -m streamlit run dashboard.py\n")
