"""Sanity check: the E1 evaluator reproduces fuselinker_plus.evaluate.full_ranks exactly.

DistMult with Rel[r+R] := Rel[r] scores (t, r+R, h) = <t, r, h> = <h, r, t>, which is the
form evaluate.full_ranks uses for head queries, so the two rank vectors must be identical.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fuselinker_plus.data import load_kg  # noqa: E402
from fuselinker_plus.evaluate import full_ranks as fl_full_ranks  # noqa: E402

from baselines_kge.kge_models import DistMult  # noqa: E402
from baselines_kge.run_kge import FilterIndex, full_ranks  # noqa: E402

for data in sys.argv[1:] or ["kegg50k"]:
    kg = load_kg(data)
    N, R = kg.num_nodes, kg.num_rels
    torch.manual_seed(0)
    m = DistMult(N, 2 * R, 64).cuda()
    with torch.no_grad():
        m.Rel[R:] = m.Rel[:R]
    test = kg.test_data[:3000]
    ours = full_ranks(m, test, FilterIndex(test, kg.total_data), R, torch.device("cuda"))
    ref = fl_full_ranks(m.E.detach(), m.Rel.detach()[:R], test, kg.total_data)
    diff = np.abs(ours - ref).max()
    print(f"{data}: {len(ours)} queries, max |rank diff| = {diff}, MRR ours {np.mean(1/ours):.5f} ref {np.mean(1/ref):.5f}")
    assert diff == 0, "evaluator mismatch"
print("OK")
