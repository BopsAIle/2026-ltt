"""E1 driver: small grid on seed 42 (selected by valid MRR), then seeds 43 and 44 with the
selected configuration. Re-running skips finished runs (keyed by out/results*.jsonl).

PrimeKG is run under two budgets:
  A ("_b1200" tags): 1,200 steps x 2,048 reciprocal queries = the 600 steps x 2,048 triples
     (both directions) that FuseLinker++ and KLaR got in the paper;
  B: up to 4 epochs with early stopping on valid.
usage: python baselines_kge/run_grid.py kegg50k,suppkg_v1 [Model1,Model2]
"""
import itertools
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / "FuseLinker2026" / ".venv" / "bin" / "python")
OUT = ROOT / "baselines_kge" / "out"

DATASETS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["kegg50k", "suppkg_v1", "hetionet_aligned"]
MODELS = sys.argv[2].split(",") if len(sys.argv) > 2 else [
    "DistMult", "ComplEx", "Analogy", "TransE", "RotatE", "ProjE", "ConvE", "RESCAL", "TransR", "RGCN"]
N3 = {"DistMult", "ComplEx", "Analogy", "RESCAL"}
BUDGET_A_STEPS = 1200


def grid(model, data):
    dims = [200] if (model == "ConvE" or data == "primekg" or (model == "RGCN" and data != "kegg50k")) else [200, 400]
    regs = [0.0, 1e-2] if model in N3 else [0.0]
    return [dict(dim=d, lr=lr, reg=g) for d, lr, g in itertools.product(dims, [1e-3, 3e-3], regs)]


def tag(c, budget=""):
    return f"{budget}_d{c['dim']}_lr{c['lr']}_reg{c['reg']}"


def done():
    out = {}
    for f in sorted(OUT.glob("results*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            out[(r["data"], r["model"], r["seed"], r["tag"])] = r
    return out


def run(data, model, c, seed, budget=""):
    t = tag(c, budget)
    if (data, model, seed, t) in done():
        return
    cmd = [PY, "-m", "baselines_kge.run_kge", "--data", data, "--model", model, "--dim", str(c["dim"]),
           "--lr", str(c["lr"]), "--reg", str(c["reg"]), "--seed", str(seed), "--tag", t, "--save_ranks"]
    if budget:
        cmd += ["--max_steps", str(BUDGET_A_STEPS)]
    if model == "RGCN" and data != "kegg50k" and not budget:
        cmd += ["--batch", "8192"]          # R-GCN re-encodes the whole graph every step
    print(" ".join(cmd[2:]), flush=True)
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    last = [l for l in p.stdout.splitlines() if l.startswith("TEST")]
    print(last[-1] if last else ("FAILED\n" + p.stderr[-2000:]), flush=True)


def sweep(data, model, budget=""):
    cfgs = grid(model, data)
    for c in cfgs:
        run(data, model, c, 42, budget)
    d = done()
    scored = [(d[(data, model, 42, tag(c, budget))]["best_valid_mrr"], c) for c in cfgs if (data, model, 42, tag(c, budget)) in d]
    if not scored:
        print(f"== {data} {model} {budget}: no successful run", flush=True)
        return
    v, best = max(scored, key=lambda x: x[0])
    print(f"== {data} {model} {budget or 'full'}: selected {best} (valid {v:.4f})", flush=True)
    for seed in (43, 44):
        run(data, model, best, seed, budget)


for data in DATASETS:
    budgets = ["_b1200", ""] if data == "primekg" else [""]
    for budget in budgets:
        for model in MODELS:
            if data == "primekg" and budget == "" and model in ("RGCN", "TransR"):
                print(f"== primekg {model}: budget B skipped (1.25 / 0.52 s per step; 4 epochs = 4-5 h per run)", flush=True)
                continue
            sweep(data, model, budget)
print("ALL DONE", flush=True)
