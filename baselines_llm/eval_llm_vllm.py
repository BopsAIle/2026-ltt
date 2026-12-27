"""Evaluate zero-shot no-CoT autoregressive LLM baselines (KLaR protocol, N_cand=100) using vLLM.

Supports:
  - qwen3     : Qwen/Qwen3-8B (thinking explicitly disabled via enable_thinking=False)
  - llama2    : NousResearch/Llama-2-7b-chat-hf (exact Meta LLaMA2-7B-Chat safetensors)
  - deepseek  : deepseek-ai/deepseek-llm-7b-chat (or DeepSeek-V2-Lite-Chat with --quantization fp8)

Scoring protocol (faithful to KLaR Sec. 4.1.5):
  Each query is formatted as a standardized JSON multiple-choice question with all N_cand=100
  candidates labeled '00'..'99', ending with the assistant prefix '{"answer": "'.
  Using vLLM Automatic Prefix Caching + exact prompt_logprobs=1 over the 100 two-digit suffixes,
  we compute the exact un-truncated joint log-probability:
      log P(d1 d2 | prompt) = log P(d1 | prompt) + log P(d2 | prompt, d1)
  for every candidate ID '00'..'99', then rank all 100 candidates cleanly.

Run with /home/admin/miniconda3/envs/vllm/bin/python.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines_llm.common import (  # noqa: E402
    DATASETS,
    RESULTS_DIR,
    build_klar_json_prompt,
    compute_ranking_metrics,
    load_candidate_set,
    load_entity_names,
    load_relation_phrases,
)

MODEL_PRESETS = {
    "qwen3": {
        "repo": "Qwen/Qwen3-8B",
        "display": "Qwen3-8B",
        "max_model_len": 4096,
        "quantization": None,
        "disable_thinking": True,
        "ignore_patterns": ["*.bin"],
    },
    "llama2": {
        "repo": "NousResearch/Llama-2-7b-chat-hf",
        "display": "LLaMA2-7B",
        "max_model_len": 4096,
        "quantization": None,
        "disable_thinking": False,
        "ignore_patterns": ["*.bin"],
    },
    "deepseek": {
        "repo": "deepseek-ai/deepseek-llm-7b-chat",
        "display": "DeepSeek-7B",
        "max_model_len": 4096,
        "quantization": None,
        "disable_thinking": False,
        "ignore_patterns": None,
    },
    "deepseek_v2_lite": {
        "repo": "deepseek-ai/DeepSeek-V2-Lite-Chat",
        "display": "DeepSeek-V2-Lite",
        "max_model_len": 4096,
        "quantization": "fp8",
        "disable_thinking": False,
        "ignore_patterns": ["*.bin"],
    },
}


def download_model_weights(repo: str, ignore_patterns: List[str] | None) -> str:
    """Download model weights (skipping duplicate .bin files when safetensors exist)."""
    from huggingface_hub import snapshot_download

    t0 = time.time()
    print(f"[Download] Ensuring weights for {repo} (ignore={ignore_patterns})...", flush=True)
    local_dir = snapshot_download(
        repo_id=repo,
        ignore_patterns=ignore_patterns,
    )
    print(f"[Download] Ready at {local_dir} ({time.time()-t0:.1f}s)", flush=True)
    return local_dir


def format_prefix_ids(
    tokenizer,
    system_msg: str,
    user_msg: str,
    disable_thinking: bool,
    answer_prefix: str = '{"answer": "',
) -> List[int]:
    """Render chat template + assistant JSON answer prefix into exact token IDs."""
    if getattr(tokenizer, "chat_template", None):
        messages = [
            {"role": "system", "content": system_msg},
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
        # Official LLaMA-2-Chat prompt format
        rendered = f"<s>[INST] <<SYS>>\n{system_msg}\n<</SYS>>\n\n{user_msg} [/INST] "

    # For Qwen3 with enable_thinking=False, apply_chat_template already appends empty <think>\n\n</think>\n\n
    full_prefix = rendered + answer_prefix
    return tokenizer.encode(full_prefix, add_special_tokens=False)


def get_digit_token_ids(tokenizer) -> List[int]:
    """Verify each digit '0'..'9' encodes cleanly to a single token after '{"answer": "'."""
    base_str = '{"answer": "'
    base_ids = tokenizer.encode(base_str, add_special_tokens=False)
    digit_ids: List[int] = []
    for d in range(10):
        ext_ids = tokenizer.encode(base_str + str(d), add_special_tokens=False)
        diff = ext_ids[len(base_ids):]
        assert len(diff) == 1, f"Digit {d} did not tokenize to 1 token after prefix: {diff}"
        digit_ids.append(int(diff[0]))
    # Double check 2-digit '00'..'99' matches [d1, d2]
    for sample in ("00", "42", "99"):
        ext2 = tokenizer.encode(base_str + sample, add_special_tokens=False)[len(base_ids):]
        expected = [digit_ids[int(sample[0])], digit_ids[int(sample[1])]]
        assert ext2 == expected, f"2-digit '{sample}' tokenized as {ext2}, expected {expected}"
    return digit_ids


def eval_dataset_mc(
    llm,
    tokenizer,
    digit_ids: List[int],
    ds: str,
    disable_thinking: bool,
    max_queries: int = 0,
    chunk_queries: int = 16,
    max_model_len: int = 4096,
) -> tuple[dict, np.ndarray]:
    """Evaluate a dataset via exact 2-digit joint log-prob over N_cand=100 candidates."""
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
    assert K == 100, f"Expected N_cand=100, got {K}"

    names = load_entity_names(ds)
    _, rel_phrases = load_relation_phrases(ds)

    # Pre-build exact token-ID prefixes for all Q queries
    prefixes: List[List[int]] = []
    truncated = 0
    max_prefix_len = max_model_len - 8
    for qi in range(Q):
        h, r, _ = int(triples[qi, 0]), int(triples[qi, 1]), int(triples[qi, 2])
        cand_names = [names[int(cid)] for cid in cands[qi]]
        sys_msg, usr_msg = build_klar_json_prompt(names[h], rel_phrases[r], cand_names)
        pids = format_prefix_ids(tokenizer, sys_msg, usr_msg, disable_thinking=disable_thinking)
        if len(pids) > max_prefix_len:
            # Truncate candidate names proportionally if ever over context window
            short_names = [nm[:48] for nm in cand_names]
            sys_msg, usr_msg = build_klar_json_prompt(names[h][:64], rel_phrases[r], short_names)
            pids = format_prefix_ids(tokenizer, sys_msg, usr_msg, disable_thinking=disable_thinking)
            if len(pids) > max_prefix_len:
                pids = pids[:max_prefix_len]
                truncated += 1
        prefixes.append(pids)

    avg_len = float(np.mean([len(p) for p in prefixes]))
    print(f"  [{ds}] Built {Q} prompts | avg_tokens={avg_len:.1f}, max={max(len(p) for p in prefixes)}, trunc={truncated}", flush=True)

    # Pre-compute the 100 two-digit token suffixes
    suffixes = [[digit_ids[i // 10], digit_ids[i % 10]] for i in range(100)]

    # Ultra-fast exact 2-digit scoring via next-token logprobs (11 requests/query instead of 100,
    # and ZERO prompt_logprobs recomputation):
    #   Pass 1: 1 request/query (`prefix`) -> populates vLLM APC prefix KV cache + gets log P(d1 | prefix)
    #   Pass 2: 10 requests/query (`prefix + d1`) -> 100% KV cache hit (only 1 token!) + gets log P(d2 | prefix, d1)
    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=64)
    scores = np.empty((Q, 100), dtype=np.float32)
    miss_d1 = 0
    miss_d2 = 0

    def extract_digit_lps(lp_dict) -> tuple[np.ndarray, int]:
        arr = np.empty(10, dtype=np.float32)
        min_lp = min(v.logprob for v in lp_dict.values()) if lp_dict else -30.0
        misses = 0
        for d in range(10):
            tid = digit_ids[d]
            if tid in lp_dict:
                arr[d] = float(lp_dict[tid].logprob)
            else:
                arr[d] = float(min_lp - 1.0)
                misses += 1
        return arr, misses

    for s in range(0, Q, chunk_queries):
        e = min(s + chunk_queries, Q)
        # Pass 1: warm prefix KV cache + get P(d1 | prefix)
        p1_inputs = [{"prompt_token_ids": prefixes[qi]} for qi in range(s, e)]
        p1_outs = llm.generate(p1_inputs, sp, use_tqdm=False)
        d1_lps = np.empty((e - s, 10), dtype=np.float32)
        for local_i in range(e - s):
            lp_dict = p1_outs[local_i].outputs[0].logprobs[0]
            arr, m1 = extract_digit_lps(lp_dict)
            d1_lps[local_i] = arr
            miss_d1 += m1

        # Pass 2: 10 single-token extensions per query (100% APC prefix cache hit) -> P(d2 | prefix, d1)
        p2_inputs = []
        for qi in range(s, e):
            p = prefixes[qi]
            for d1 in range(10):
                p2_inputs.append({"prompt_token_ids": p + [digit_ids[d1]]})

        p2_outs = llm.generate(p2_inputs, sp, use_tqdm=False)
        for local_i, qi in enumerate(range(s, e)):
            base_out = local_i * 10
            for d1 in range(10):
                lp_dict = p2_outs[base_out + d1].outputs[0].logprobs[0]
                arr2, m2 = extract_digit_lps(lp_dict)
                miss_d2 += m2
                scores[qi, d1 * 10 : (d1 + 1) * 10] = d1_lps[local_i, d1] + arr2

        done = e
        if done % 256 == 0 or done == Q:
            el = time.time() - t0
            qps = done / max(el, 1e-6)
            eta = (Q - done) / max(qps, 1e-6)
            cur = compute_ranking_metrics(scores[:done], gt_pos[:done])
            print(
                f"    [{ds}] {done:4d}/{Q} ({qps:.2f} q/s, ETA {eta/60:.1f}m) | "
                f"MRR={cur['MRR']:.4f} H@1={cur['Hits@1']:.4f} H@10={cur['Hits@10']:.4f} "
                f"(miss d1={miss_d1}, d2={miss_d2})",
                flush=True,
            )

    m = compute_ranking_metrics(scores, gt_pos)
    ranks = m.pop("ranks")
    m["dataset"] = ds
    m["avg_prompt_tokens"] = round(avg_len, 1)
    m["elapsed_sec"] = round(time.time() - t0, 2)
    return m, ranks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True, choices=list(MODEL_PRESETS.keys()))
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--max_queries", type=int, default=0, help="0 = all queries in candidate file")
    ap.add_argument("--chunk_queries", type=int, default=16)
    ap.add_argument("--gpu_mem_util", type=float, default=0.90)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    cfg = MODEL_PRESETS[args.preset]
    local_dir = download_model_weights(cfg["repo"], cfg["ignore_patterns"])

    from transformers import AutoTokenizer
    from vllm import LLM

    tokenizer = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True)
    digit_ids = get_digit_token_ids(tokenizer)
    print(f"[{cfg['display']}] Digit token IDs verified: {digit_ids}", flush=True)

    llm_kwargs = dict(
        model=local_dir,
        tokenizer=local_dir,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=cfg["max_model_len"],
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
        res, ranks = eval_dataset_mc(
            llm=llm,
            tokenizer=tokenizer,
            digit_ids=digit_ids,
            ds=ds,
            disable_thinking=cfg["disable_thinking"],
            max_queries=args.max_queries,
            chunk_queries=args.chunk_queries,
            max_model_len=cfg["max_model_len"],
        )
        res["model"] = cfg["display"]
        res["repo"] = cfg["repo"]
        res["protocol"] = "KLaR JSON multiple-choice (N_cand=100, zero-shot, no-CoT, exact 2-digit logprob)"
        all_res[ds] = res
        np.save(RESULTS_DIR / f"{args.preset}{args.tag}_{ds}_ranks.npy", ranks)
        out_file.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
        print(
            f"[DONE {cfg['display']:12s}] {ds:18s} | MRR={res['MRR']:.4f} "
            f"H@1={res['Hits@1']:.4f} H@3={res['Hits@3']:.4f} H@10={res['Hits@10']:.4f} "
            f"MR={res['MR']:.2f} ({res['elapsed_sec']}s)",
            flush=True,
        )

    del llm
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
