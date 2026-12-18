"""Evaluate a base model or a LoRA checkpoint: avg@12 and pass@12 in thinking mode (Table 10).

    # all GPUs serve vLLM replicas; omit --checkpoint to evaluate the base model
    python evaluate.py --model qwen3-8b --checkpoint outputs/tropic_qwen3-8b_seed0/checkpoint-20 --vllm-gpus 0,1,2,3

Writes <output-dir>/eval_results.json (scores per benchmark) and <output-dir>/eval_generations.json (all responses);
the output directory defaults to the checkpoint directory, or outputs/base_<model> for the base model.
"""
import argparse
import json
import time
from pathlib import Path

from transformers import AutoTokenizer

from tropic.evaluation import BENCHMARKS, load_benchmark, score_generations
from tropic.vllm_client import (
    generate_eval_batch_parallel, launch_vllm_replicas, refresh_lora_adapter, shutdown_vllm_replicas,
)

MODELS = {
    "qwen3-8b": "Qwen/Qwen3-8B",
    "qwen3-4b": "Qwen/Qwen3-4B",
    "olmo3-7b-think": "allenai/Olmo-3-7B-Think",
}
PROMPT_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=list(MODELS), required=True)
    p.add_argument("--model-path", default=None, help="local copy of the base model (default: the Hugging Face id)")
    p.add_argument("--checkpoint", default=None, help="LoRA checkpoint directory; omit for the base model")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--benchmarks", nargs="+", default=["aime25", "aime26", "hmmt25"], choices=list(BENCHMARKS))
    p.add_argument("--num-problems", type=int, default=30)
    p.add_argument("--num-samples", type=int, default=12)
    p.add_argument("--max-new-tokens", type=int, default=38912)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=-1, help="-1 disables top-k sampling")
    p.add_argument("--min-p", type=float, default=0.0)
    p.add_argument("--vllm-gpus", required=True, help="comma-separated GPU ids, one vLLM replica per GPU")
    p.add_argument("--vllm-port", type=int, default=8200)
    p.add_argument("--vllm-executable", default="vllm")
    p.add_argument("--vllm-gpu-memory-utilization", type=float, default=None)
    p.add_argument("--vllm-max-model-len", type=int, default=41000)
    p.add_argument("--lora-rank", type=int, default=64)
    args = p.parse_args()

    model_name = args.model_path or MODELS[args.model]
    out = Path(args.output_dir or args.checkpoint or f"outputs/base_{args.model}")
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    t0 = time.time()

    gpus = [int(x) for x in args.vllm_gpus.split(",")]
    procs, ports = launch_vllm_replicas(
        model_name, gpus, args.vllm_port, args.lora_rank, log_dir=str(out), vllm_executable=args.vllm_executable,
        gpu_memory_utilization=args.vllm_gpu_memory_utilization, max_model_len=args.vllm_max_model_len or None,
    )
    try:
        if args.checkpoint:
            refresh_lora_adapter(ports, str(Path(args.checkpoint).resolve()))
            served = {}
        else:
            served = {"lora_name": model_name}  # the base model is served under its own name
        results, generations = {}, {}
        for bench in args.benchmarks:
            problems = load_benchmark(bench, num_problems=args.num_problems)
            prompts = [tokenizer.apply_chat_template(
                [{"role": "user", "content": q.problem + PROMPT_SUFFIX}],
                tokenize=False, add_generation_prompt=True, enable_thinking=True,
            ) for q in problems]
            print(f"[{time.time() - t0:8.1f}s] {bench}: {len(prompts)} problems x {args.num_samples} samples", flush=True)
            gens = generate_eval_batch_parallel(
                ports, prompts, max_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p,
                n=args.num_samples, top_k=args.top_k if args.top_k > 0 else None, min_p=args.min_p or None, **served,
            )
            golds = [q.answer for q in problems]
            res = score_generations(bench, gens, golds)
            results[bench] = {"avg_at_k": res.avg_at_k, "pass_at_k": res.pass_at_k, "k": res.k,
                              "per_problem": res.per_problem_correct_fraction}
            generations[bench] = {"problem_ids": [q.problem_id for q in problems], "golds": golds, "generations": gens}
            print(f"[{time.time() - t0:8.1f}s] {bench} avg@{res.k}={res.avg_at_k:.3f} pass@{res.k}={res.pass_at_k:.3f}",
                  flush=True)
            (out / "eval_results.json").write_text(json.dumps(results, indent=2))
            (out / "eval_generations.json").write_text(json.dumps(generations))
    finally:
        shutdown_vllm_replicas(procs)
    avg = sum(r["avg_at_k"] for r in results.values()) / len(results)
    print(f"average avg@{args.num_samples} over {', '.join(results)}: {100 * avg:.1f}")


if __name__ == "__main__":
    main()
