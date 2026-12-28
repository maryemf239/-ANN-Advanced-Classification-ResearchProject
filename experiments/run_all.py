"""Run every experiment in order. Usage: python experiments/run_all.py [--fast]

Full run on a 2-core laptop: about 30-40 minutes (benchmark ~15 min, robustness ~10 min, XAI ~10 min).
--fast (1 seed, 5 folds, small SHAP) takes a few minutes and only checks that the code works;
its results go to results/fast/ and must not be reported.
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
extra = sys.argv[1:]
for script in ["01_eda.py", "02_benchmark.py", "03_robustness.py", "04_xai.py", "05_split_ratios.py"]:
    t0 = time.time()
    print(f"\n===== {script} =====", flush=True)
    subprocess.run([sys.executable, str(HERE / script), *extra], check=True, cwd=HERE)
    print(f"----- {script} done in {time.time() - t0:.0f} s", flush=True)
