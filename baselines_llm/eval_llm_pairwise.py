"""Position-unbiased zero-shot no-CoT LLM baseline scorer (N_cand=100, KLaR-aligned) via vLLM.

Why per-candidate Yes/No logit scoring over the N_cand=100 candidates?
  In our diagnostic on KEGG50k, stuffing all 100 candidates into a single ~2,000-token
  multiple-choice JSON prompt induced severe position bias (r=+0.454 on Qwen3-8B;
  r=+0.750 on LLaMA2-7B, collapsing LLaMA2-7B to near-random 0.0478 MRR).
  Scoring each candidate independently with a standardized JSON query and shared (head, relation)
  prefix:
      score(h, r, t_k) = log P("Yes" | h, r, t_k) - log P("No" | h, r, t_k)
  is strictly zero-shot, no-CoT, mathematically position-unbiased (r=0.0), and faster via
  vLLM Automatic Prefix Caching on the shared (system, head, relation) prefix.

Run with: VLLM_USE_FLASHINFER_SAMPLER=0 /home/admin/miniconda3/envs/vllm/bin/python ...
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines_llm.common import (  # noqa: E402
    DATASETS,
    RESULTS_DIR,
    compute_ranking_metrics,
    load_candidate_set,
    load_entity_names,
    load_relation_phrases,
)
from baselines_llm.eval_llm_vllm import MODEL_PRESETS, download_model_weights  # noqa: E402

SYSTEM_MSG = (
    "You are a biomedical knowledge graph link prediction engine. "
    "Evaluate whether the candidate biomedical triple in JSON is biologically plausible. "
    "Do not explain or reason step by step. Output ONLY valid JSON: "
    '{"plausible": "Yes"} or {"plausible": "No"}.'
)
ANSWER_PREFIX = '{"plausible": "'


def get_yes_no_token_ids(tokenizer) -> Tuple[int, int]:
    """Verify 'Yes' and 'No' each tokenize cleanly to 1 token right after ANSWER_PREFIX."""
    base_ids = tokenizer.encode(ANSWER_PREFIX, add_special_tokens=False)
    yes_diff = tokenizer.encode(ANSWER_PREFIX + "Yes", add_special_tokens=False)[len(base_ids):]
    no_diff = tokenizer.encode(ANSWER_PREFIX + "No", add_special_tokens=False)[len(base_ids):]
    assert len(yes_diff) == 1 and len(no_diff) == 1, f"Non-single Yes/No tokens: {yes_diff}, {no_diff}"
    return int(yes_diff[0]), int(no_diff[0])


def build_prompt_parts(tokenizer, head_name: str, rel_phrase: str, disable_thinking: bool) -> Tuple[str, str]:
    """Split rendered chat prompt around a placeholder so shared (head, rel) prefix is identical."""
    sentinel = "<<<CANDIDATE_TAIL_SLOT>>>"
    payload = {
        "task": "biomedical_link_prediction",
        "question": "Is (head, relation, candidate_tail) a biologically plausible association?",
        "head": head_name,
        "relation": rel_phrase,
        "candidate_tail": sentinel,
    }
    user_msg = json.dumps(payload, ensure_ascii=False)
    if getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user", "content": user_msg},
        ]
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if disable_thinking:
            kwargs["enable_thinking"] = False
        try:
            rendered = tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            rendered = tokenizer.apply_chat_template(messages, **kwargs)
    else:
        rendered = f"<s>[INST] <<SYS>>\n{SYSTEM_MSG}\n<</SYS>>\n\n{user_msg} [/INST] "

    full = rendered + ANSWER_PREFIX
    prefix_str, suffix_str = full.split(sentinel, 1)
    return prefix_str, suffix_str


def eval_dataset_pairwise(
    llm,
    tokenizer,
    yes_id: int,
    no_id: int,
    ds: str,
    disable_thinking: bool,
    max_queries: int = 0,
    chunk_queries: int = 32,
) -> tuple[dict, np.ndarray]:
    from vllm import SamplingParams

    t0 = time.time()
    cset = load_candidate_set(ds)
    triples = cset["triples"]
    cands = cset["candidates"]
    gt_pos = cset["gt_pos"]
    if max_queries > 0 and max_queries < len(triples):
        triples = triples[:max_queries]
        cands = cands[:max_queries]
        gt_pos = gt_pos[:max_queries]

    Q, K = cands.shape
    names = load_entity_names(ds)
    _, rel_phrases = load_relation_phrases(ds)

    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=64)
    scores = np.empty((Q, K), dtype=np.float32)
    miss_yes = 0
    miss_no = 0
    total_toks = 0

    for s in range(0, Q, chunk_queries):
        e = min(s + chunk_queries, Q)
        # Pass 1: warm shared prefix with candidate 0 for each query in chunk
        warm_prompts: List[str] = []
        rest_prompts: List[str] = []
        for qi in range(s, e):
            h, r, _ = int(triples[qi, 0]), int(triples[qi, 1]), int(triples[qi, 2])
            p_str, s_str = build_prompt_parts(tokenizer, names[h], rel_phrases[r], disable_thinking)
            c0 = json.dumps(names[int(cands[qi, 0])], ensure_ascii=False)[1:-1]
            warm_prompts.append(p_str + c0 + s_str)
            for k in range(1, K):
                ck = json.dumps(names[int(cands[qi, k])], ensure_ascii=False)[1:-1]
                rest_prompts.append(p_str + ck + s_str)

        def score_out(out) -> float:
            nonlocal miss_yes, miss_no, total_toks
            total_toks += len(out.prompt_token_ids)
            lp = out.outputs[0].logprobs[0]
            min_lp = min(v.logprob for v in lp.values()) if lp else -30.0
            if yes_id in lp:
                ly = float(lp[yes_id].logprob)
            else:
                ly = float(min_lp - 1.0)
                miss_yes += 1
            if no_id in lp:
                ln = float(lp[no_id].logprob)
            else:
                ln = float(min_lp - 1.0)
                miss_no += 1
            return ly - ln

        warm_outs = llm.generate(warm_prompts, sp, use_tqdm=False)
        for local_i, qi in enumerate(range(s, e)):
            scores[qi, 0] = score_out(warm_outs[local_i])

        rest_outs = llm.generate(rest_prompts, sp, use_tqdm=False)
        for local_i, qi in enumerate(range(s, e)):
            base = local_i * (K - 1)
            for k in range(1, K):
                scores[qi, k] = score_out(rest_outs[base + (k - 1)])

        done = e
        if done % 256 == 0 or done == Q:
            el = time.time() - t0
            qps = done / max(el, 1e-6)
            eta = (Q - done) / max(qps, 1e-6)
            cur = compute_ranking_metrics(scores[:done], gt_pos[:done])
            print(
                f"    [{ds}] {done:4d}/{Q} ({qps:.2f} q/s, ETA {eta/60:.1f}m) | "
                f"MRR={cur['MRR']:.4f} H@1={cur['Hits@1']:.4f} H@10={cur['Hits@10']:.4f} "
                f"(miss Y={miss_yes}, N={miss_no})",
                flush=True,
            )

    m = compute_ranking_metrics(scores, gt_pos)
    ranks = m.pop("ranks")
    corr = float(np.corrcoef(gt_pos, ranks)[0, 1]) if Q > 2 else 0.0
    m["dataset"] = ds
    m["pos_rank_corr"] = round(corr, 4)
    m["avg_prompt_tokens"] = round(total_toks / max(Q * K, 1), 1)
    m["elapsed_sec"] = round(time.time() - t0, 2)
    return m, ranks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True, choices=list(MODEL_PRESETS.keys()))
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--max_queries", type=int, default=0)
    ap.add_argument("--chunk_queries", type=int, default=32)
    ap.add_argument("--gpu_mem_util", type=float, default=0.90)
    ap.add_argument("--tag", default="_pw")
    args = ap.parse_args()

    cfg = MODEL_PRESETS[args.preset]
    local_dir = download_model_weights(cfg["repo"], cfg["ignore_patterns"])

    from transformers import AutoTokenizer
    from vllm import LLM

    tokenizer = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True)
    yes_id, no_id = get_yes_no_token_ids(tokenizer)
    print(f"[{cfg['display']}] Yes/No token IDs verified: Yes={yes_id}, No={no_id}", flush=True)

    llm_kwargs = dict(
        model=local_dir,
        tokenizer=local_dir,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=512,
        max_logprobs=64,
        gpu_memory_utilization=args.gpu_mem_util,
        enable_prefix_caching=True,
        enforce_eager=False,
    )
    if cfg["quantization"]:
        llm_kwargs["quantization"] = cfg["quantization"]

    llm = LLM(**llm_kwargs)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / f"results_{args.preset}{args.tag}.json"
    all_res = json.loads(out_file.read_text()) if out_file.exists() else {}

    for ds in [x.strip() for x in args.datasets.split(",") if x.strip()]:
        res, ranks = eval_dataset_pairwise(
            llm=llm,
            tokenizer=tokenizer,
            yes_id=yes_id,
            no_id=no_id,
            ds=ds,
            disable_thinking=cfg["disable_thinking"],
            max_queries=args.max_queries,
            chunk_queries=args.chunk_queries,
        )
        res["model"] = cfg["display"]
        res["repo"] = cfg["repo"]
        res["protocol"] = (
            "Zero-shot no-CoT JSON candidate-restricted (N_cand=100, "
            "position-unbiased log P(Yes)-log P(No) logit ranking)"
        )
        all_res[ds] = res
        np.save(RESULTS_DIR / f"{args.preset}{args.tag}_{ds}_ranks.npy", ranks)
        out_file.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
        print(
            f"[DONE {cfg['display']:12s}] {ds:18s} | MRR={res['MRR']:.4f} "
            f"H@1={res['Hits@1']:.4f} H@3={res['Hits@3']:.4f} H@10={res['Hits@10']:.4f} "
            f"MR={res['MR']:.2f} pos_corr={res['pos_rank_corr']:+.3f} ({res['elapsed_sec']}s)",
            flush=True,
        )

    del llm
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
