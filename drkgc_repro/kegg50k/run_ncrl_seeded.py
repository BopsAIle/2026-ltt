"""Run the unmodified NCRL main.py with fixed seeds (NCRL itself sets none).

usage: cd drkgc_repro/ncrl/code && python ../../kegg50k/run_ncrl_seeded.py <main.py args...>
"""
import os
import random
import runpy
import sys

sys.path.insert(0, os.getcwd())  # NCRL's code dir (data.py, model.py, utils.py)

import numpy as np
import torch

SEED = 3407
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
sys.argv = ["main.py"] + sys.argv[1:]
runpy.run_path("main.py", run_name="__main__")
