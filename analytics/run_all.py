#!/usr/bin/env python3
"""Run the whole analytics pipeline in order."""
import os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
for s in ["01_eda.py", "02_rfm_segmentation.py", "03_churn_prediction.py",
          "04_sales_forecasting.py", "05_market_basket.py"]:
    print(f"\n===== {s} =====", flush=True)
    subprocess.run([sys.executable, os.path.join(here, s)], check=True, cwd=here)
