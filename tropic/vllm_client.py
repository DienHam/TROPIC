"""Data-parallel generation with vLLM servers, for training rollouts and evaluation.

One `vllm serve` process runs per GPU (independent replicas, no tensor parallelism), each with LoRA enabled.
During training, the current adapter is saved after every update and reloaded into all replicas through
vLLM's runtime LoRA endpoints (VLLM_ALLOW_RUNTIME_LORA_UPDATING=1), so rollouts always come from the
current policy. Requests are split round-robin across the replicas and gathered back in order.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import torch
from transformers import PreTrainedTokenizerBase

DEFAULT_LORA_NAME = "tropic_live"


def launch_vllm_replicas(
    model_name: str,
    gpu_ids: list[int],
    base_port: int,
    lora_rank: int,
    startup_timeout: float = 1800.0,
    log_dir: str | None = None,
    vllm_executable: str = "vllm",
    gpu_memory_utilization: float | None = None,
    max_model_len: int | None = None,
) -> tuple[list[subprocess.Popen], list[int]]:
    """Start one replica per GPU on ports base_port, base_port + 1, ... and wait until all are healthy.

    Each replica logs to <log_dir>/vllm_replica_gpu<id>.log. `max_model_len` caps the context length vLLM
    reserves KV cache for (41,000 covers the 38,912-token evaluation budget plus the prompt).
    """
    log_dir_path = log_dir or "."
    procs = []
    ports = [base_port + i for i in range(len(gpu_ids))]
    for gpu_id, port in zip(gpu_ids, ports):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "1"
        cmd = [
            vllm_executable, "serve", model_name,
            "--enable-lora", "--max-lora-rank", str(lora_rank),
            "--port", str(port),
        ]
        if gpu_memory_utilization is not None:
            cmd += ["--gpu-memory-utilization", str(gpu_memory_utilization)]
        if max_model_len is not None:
            cmd += ["--max-model-len", str(max_model_len)]
        log_path = f"{log_dir_path}/vllm_replica_gpu{gpu_id}.log"
        log_file = open(log_path, "w")
        procs.append(subprocess.Popen(cmd, env=env, stdout=log_file, stderr=subprocess.STDOUT))
    try:
        for port in ports:
            _wait_for_health(port, startup_timeout)
    except Exception:
        dead = [p for p in procs if p.poll() is not None]
        if dead:
            raise RuntimeError(
                f"{len(dead)}/{len(procs)} vLLM replica(s) exited during startup - "
                f"see {log_dir_path}/vllm_replica_gpu<id>.log for the real error"
            ) from None
        raise
    return procs, ports


def shutdown_vllm_replicas(procs: list[subprocess.Popen]) -> None:
    """Terminate the replicas (kill after 30 s)."""
    for p in procs:
        p.terminate()
    for p in procs:
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()


def _wait_for_health(port: int, timeout: float) -> None:
    deadline = time.time() + timeout
    last_error = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://localhost:{port}/health", timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception as e:
            last_error = e
        time.sleep(5)
    raise TimeoutError(f"vLLM server on port {port} did not become healthy within {timeout}s (last error: {last_error})")


def _post_json(port: int, path: str, payload: dict, timeout: float = 60.0) -> tuple[int, str]:
    req = urllib.request.Request(
        f"http://localhost:{port}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def refresh_lora_adapter(ports: list[int], adapter_path: str, lora_name: str = DEFAULT_LORA_NAME) -> None:
    """(Re)load the LoRA adapter saved at `adapter_path` into every replica under `lora_name`."""
    for port in ports:
        status, body = _post_json(port, "/v1/unload_lora_adapter", {"lora_name": lora_name})
        if status not in (200, 404):
            raise RuntimeError(f"unload_lora_adapter on port {port} failed ({status}): {body}")
        status, body = _post_json(
            port, "/v1/load_lora_adapter", {"lora_name": lora_name, "lora_path": str(adapter_path)}
        )
        if status != 200:
            raise RuntimeError(f"load_lora_adapter on port {port} failed ({status}): {body}")


def _generate_on_replica(
    port: int, lora_name: str, prompt_token_ids_batch: list[list[int]], sampling_kwargs: dict,
) -> list[dict]:
    payload = {
        "model": lora_name,
        "prompt": prompt_token_ids_batch,
        "max_tokens": sampling_kwargs["max_new_tokens"],
        "temperature": sampling_kwargs["temperature"],
        "top_p": sampling_kwargs["top_p"],
    }
    top_k = sampling_kwargs.get("top_k")
    if top_k is not None and top_k > 0:
        payload["top_k"] = top_k
    status, body = _post_json(port, "/v1/completions", payload, timeout=1800.0)
    if status != 200:
        raise RuntimeError(f"completions on port {port} failed ({status}): {body}")
    data = json.loads(body)
    return data["choices"]


def generate_rollout_batch_parallel(
    ports: list[int],
    student_prompt_ids_list: list[torch.Tensor],
    tokenizer: PreTrainedTokenizerBase,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int | None = None,
    lora_name: str = DEFAULT_LORA_NAME,
) -> list[tuple[torch.Tensor, int]]:
    """One rollout per student prompt (token ids), from the adapter `lora_name`; returns (token ids, length)
    per prompt, in the input order. top_k <= 0 or None disables top-k sampling."""
    n = len(student_prompt_ids_list)
    shard_prompts: list[list[list[int]]] = [[] for _ in ports]
    shard_indices: list[list[int]] = [[] for _ in ports]
    for i, ids in enumerate(student_prompt_ids_list):
        shard = i % len(ports)
        shard_prompts[shard].append(ids.tolist())
        shard_indices[shard].append(i)

    sampling_kwargs = dict(max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, top_k=top_k)
    results: list[tuple[torch.Tensor, int] | None] = [None] * n
    with ThreadPoolExecutor(max_workers=len(ports)) as executor:
        future_to_indices = {}
        for port, prompts, indices in zip(ports, shard_prompts, shard_indices):
            if not prompts:
                continue
            future = executor.submit(_generate_on_replica, port, lora_name, prompts, sampling_kwargs)
            future_to_indices[future] = indices
        for future, indices in future_to_indices.items():
            choices = future.result()
            for idx, choice in zip(indices, choices):
                text = choice["text"]
                generated_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"].squeeze(0)
                if generated_ids.dim() == 0:
                    generated_ids = generated_ids.unsqueeze(0)
                results[idx] = (generated_ids, generated_ids.shape[0])

    assert all(r is not None for r in results), "some rollout slots were never filled by any replica"
    return results


def _generate_eval_on_replica(
    port: int, lora_name: str, prompts_batch: list[str], sampling_kwargs: dict,
) -> list[dict]:
    payload = {
        "model": lora_name,
        "prompt": prompts_batch,
        "max_tokens": sampling_kwargs["max_tokens"],
        "temperature": sampling_kwargs["temperature"],
        "top_p": sampling_kwargs["top_p"],
        "n": sampling_kwargs["n"],
    }
    top_k = sampling_kwargs.get("top_k")
    if top_k is not None and top_k > 0:
        payload["top_k"] = top_k
    min_p = sampling_kwargs.get("min_p")
    if min_p:
        payload["min_p"] = min_p
    status, body = _post_json(port, "/v1/completions", payload, timeout=604800.0)
    if status != 200:
        raise RuntimeError(f"eval completions on port {port} failed ({status}): {body}")
    data = json.loads(body)
    return data["choices"]


def generate_eval_batch_parallel(
    ports: list[int],
    prompts: list[str],
    max_tokens: int,
    temperature: float,
    top_p: float,
    n: int,
    top_k: int | None = None,
    min_p: float | None = None,
    lora_name: str = DEFAULT_LORA_NAME,
) -> list[list[str]]:
    """`n` sampled responses (text) per prompt, in the input order. Pass the base model name as `lora_name`
    to evaluate the base model."""
    shard_prompts: list[list[str]] = [[] for _ in ports]
    shard_indices: list[list[int]] = [[] for _ in ports]
    for i, prompt in enumerate(prompts):
        shard = i % len(ports)
        shard_prompts[shard].append(prompt)
        shard_indices[shard].append(i)

    sampling_kwargs = dict(max_tokens=max_tokens, temperature=temperature, top_p=top_p, n=n, top_k=top_k, min_p=min_p)
    results: list[list[str] | None] = [None] * len(prompts)
    with ThreadPoolExecutor(max_workers=len(ports)) as executor:
        future_to_indices = {}
        for port, shard, indices in zip(ports, shard_prompts, shard_indices):
            if not shard:
                continue
            future = executor.submit(_generate_eval_on_replica, port, lora_name, shard, sampling_kwargs)
            future_to_indices[future] = indices
        for future, indices in future_to_indices.items():
            choices = sorted(future.result(), key=lambda c: c["index"])
            for local_pos, orig_idx in enumerate(indices):
                samples = choices[local_pos * n:(local_pos + 1) * n]
                results[orig_idx] = [c["text"] for c in samples]

    assert all(r is not None for r in results), "some eval prompt slots were never filled by any replica"
    return results
