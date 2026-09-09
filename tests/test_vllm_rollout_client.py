"""tropic.vllm_rollout_client - tested against a FAKE local HTTP server that
mimics the REAL vLLM v0.8.3 endpoint semantics verified live in the module's
own docstring (duplicate-load rejected with 400, unload-when-none-loaded
returns 404 "NotFoundError" - verified against an ACTUAL running v0.8.3
server on real hardware, not just read from source, after an earlier
version of this file/vllm_rollout_client.py wrongly assumed 400 for that
case too; /v1/completions accepts a batched list[list[int]] prompt) - this
exercises the actual networking/JSON/threading code paths (not vLLM/CUDA
itself, which isn't available on this dev machine), catching wiring bugs
that a fully-mocked `urllib` test would miss.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
import torch

from tropic.vllm_rollout_client import (
    _wait_for_health,
    generate_eval_batch_parallel,
    generate_rollout_batch_parallel,
    refresh_lora_adapter,
)


_STATE: dict[int, set[str]] = {}  # per-port loaded-adapter set - models N truly independent replicas


class _FakeVLLMHandler(BaseHTTPRequestHandler):
    """Mirrors vLLM v0.8.3's real validation rules for the 3 endpoints this
    client uses (see vllm_rollout_client.py's module docstring for the exact
    source lines this was verified against). State is keyed by THIS
    server's own port (`_STATE`, module-level) so the 2 fake replicas in
    `fake_vllm_servers` never see each other's loaded adapters - a shared/
    class-level set would mask bugs where the real client accidentally
    talks to the wrong port."""

    def log_message(self, format, *args):  # noqa: A002 - silence test output
        pass

    def _loaded(self) -> set[str]:
        return _STATE.setdefault(self.server.server_address[1], set())

    def _read_json(self):
        length = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(length))

    def _respond(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._respond(200, {"status": "ok"})
        else:
            self._respond(404, {"error": "not found"})

    def do_POST(self):
        body = self._read_json()
        if self.path == "/v1/load_lora_adapter":
            name = body["lora_name"]
            if name in self._loaded():
                self._respond(400, {"error": f"The lora adapter '{name}' has already been loaded."})
                return
            self._loaded().add(name)
            self._respond(200, {"result": f"Success: LoRA adapter '{name}' added successfully."})
        elif self.path == "/v1/unload_lora_adapter":
            name = body["lora_name"]
            if name not in self._loaded():
                self._respond(404, {"error": f"The lora adapter '{name}' cannot be found."})
                return
            self._loaded().discard(name)
            self._respond(200, {"result": f"Success: LoRA adapter '{name}' removed successfully."})
        elif self.path == "/v1/completions":
            prompts = body["prompt"]
            n = body.get("n", 1)
            assert isinstance(prompts, list) and len(prompts) > 0, "expected a non-empty prompt list"
            # deterministic "completion": echo back len(prompt) (works for both
            # list[list[int]] - training rollouts - and list[str] - eval,
            # since len() applies to both a token-id list and a string) as a
            # fake token id/text sequence. n==1 keeps the EXACT text format
            # (no "_<sample_idx>" suffix) the rollout-client test below
            # depends on; n>1 (eval-only) adds the suffix so each of a
            # prompt's n samples is distinguishable.
            choices = []
            for prompt_idx, p in enumerate(prompts):
                marker = len(p)
                for sample_idx in range(n):
                    text = f"answer{marker}" if n == 1 else f"answer{marker}_{sample_idx}"
                    choices.append({"text": text, "index": prompt_idx * n + sample_idx})
            self._respond(200, {"choices": choices})
        else:
            self._respond(404, {"error": "not found"})


@pytest.fixture
def fake_vllm_servers():
    """Spins up 2 fake vLLM-like HTTP servers on ephemeral ports, resets
    loaded-adapter state between tests."""
    _STATE.clear()
    servers = []
    ports = []
    for _ in range(2):
        server = HTTPServer(("localhost", 0), _FakeVLLMHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        servers.append(server)
        ports.append(server.server_address[1])
    yield ports
    for server in servers:
        server.shutdown()


class _FakeTokenizer:
    """Just enough surface for generate_rollout_batch_parallel's re-tokenize
    step - deterministic, no real vocabulary needed."""

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        # "answerN" -> N repeated dummy tokens, so gen_len is checkable.
        n = int(text.replace("answer", ""))
        return {"input_ids": torch.zeros((1, n), dtype=torch.long)}


def test_wait_for_health_succeeds_when_server_up(fake_vllm_servers):
    port = fake_vllm_servers[0]
    _wait_for_health(port, timeout=5.0)  # must not raise


def test_wait_for_health_times_out_when_unreachable():
    with pytest.raises(TimeoutError):
        _wait_for_health(59999, timeout=2.0)  # nothing listening there


def test_refresh_lora_adapter_first_call_swallows_expected_unload_404(fake_vllm_servers, tmp_path):
    """First-ever refresh: nothing loaded yet, so the unload call gets a 404
    ("NotFoundError") - must be swallowed, not raised (see module
    docstring). Must reach and successfully load on EVERY replica
    (independent per-port state)."""
    refresh_lora_adapter(fake_vllm_servers, str(tmp_path), lora_name="tropic_live")
    for port in fake_vllm_servers:
        assert "tropic_live" in _STATE[port], f"port {port} never got the adapter loaded"
    # a second refresh must ALSO succeed (unload the just-loaded one, then reload)
    refresh_lora_adapter(fake_vllm_servers, str(tmp_path), lora_name="tropic_live")
    for port in fake_vllm_servers:
        assert "tropic_live" in _STATE[port]


def test_refresh_lora_adapter_raises_on_unexpected_load_error(fake_vllm_servers, monkeypatch):
    """A 400 from the LOAD call (not the unload call) must always raise -
    only the FIRST unload's 404 is expected/swallowed."""
    from tropic import vllm_rollout_client as client_module

    real_post = client_module._post_json

    def fake_post(port, path, payload, timeout=60.0):
        if path == "/v1/load_lora_adapter":
            return 400, "some real error"
        return real_post(port, path, payload, timeout)

    monkeypatch.setattr(client_module, "_post_json", fake_post)
    with pytest.raises(RuntimeError, match="load_lora_adapter"):
        refresh_lora_adapter(fake_vllm_servers, "/fake/path", lora_name="tropic_live")


def test_generate_rollout_batch_parallel_splits_and_reassembles_in_order(fake_vllm_servers):
    """4 prompts of DIFFERENT lengths across 2 replicas (round-robin) must
    come back in the SAME order as the input list, each decoded via the
    (fake) tokenizer back into (generated_ids, gen_len)."""
    prompts = [torch.zeros(2, dtype=torch.long), torch.zeros(5, dtype=torch.long),
               torch.zeros(3, dtype=torch.long), torch.zeros(7, dtype=torch.long)]
    tokenizer = _FakeTokenizer()

    results = generate_rollout_batch_parallel(
        fake_vllm_servers, prompts, tokenizer,
        max_new_tokens=16, temperature=1.0, top_p=0.95,
    )

    assert len(results) == 4
    for (generated_ids, gen_len), prompt in zip(results, prompts):
        # the fake server echoes back len(prompt) as the "answer" - verifies
        # that shard i's prompt really reached the server and the response
        # was routed back to the correct original index.
        assert gen_len == prompt.shape[0]
        assert generated_ids.shape[0] == gen_len


def test_generate_eval_batch_parallel_splits_and_reassembles_with_multiple_samples(fake_vllm_servers):
    """4 (text) prompts of different lengths, n=3 samples/prompt, split
    round-robin across 2 replicas - results must come back in the SAME order
    as the input list, each as a list of exactly n decoded-text samples."""
    prompts = ["short", "a bit longer prompt", "mid", "the longest prompt here"]

    results = generate_eval_batch_parallel(
        fake_vllm_servers, prompts,
        max_tokens=64, temperature=1.0, top_p=0.95, n=3,
    )

    assert len(results) == 4
    for samples, prompt in zip(results, prompts):
        assert len(samples) == 3
        for sample_idx, text in enumerate(samples):
            # the fake server echoes back len(prompt) plus the sample index -
            # verifies both correct shard routing AND correct per-prompt
            # grouping of that prompt's n samples.
            assert text == f"answer{len(prompt)}_{sample_idx}"


def test_generate_eval_batch_parallel_sorts_choices_by_index_defensively(monkeypatch):
    """If a replica's response lists a prompt's n choices out of order (only
    OpenAI/vLLM's documented `index` convention guarantees position, not
    list order), generate_eval_batch_parallel must still group them
    correctly by sorting on `index` first - not just slicing the raw list."""
    from tropic import vllm_rollout_client as client_module

    def fake_post(port, path, payload, timeout=60.0):
        assert path == "/v1/completions"
        prompts, n = payload["prompt"], payload["n"]
        choices = [
            {"text": f"p{pi}s{si}", "index": pi * n + si}
            for pi in range(len(prompts)) for si in range(n)
        ]
        choices.reverse()  # deliberately out of order
        return 200, json.dumps({"choices": choices})

    monkeypatch.setattr(client_module, "_post_json", fake_post)
    results = generate_eval_batch_parallel(
        [9999], ["p0", "p1", "p2"], max_tokens=8, temperature=1.0, top_p=1.0, n=2,
    )
    assert results == [["p0s0", "p0s1"], ["p1s0", "p1s1"], ["p2s0", "p2s1"]]


def test_generate_eval_on_replica_omits_and_includes_optional_sampling_params(monkeypatch):
    """top_k/min_p must be OMITTED from the request payload when not set
    (None/0 - matches the training-rollout client's same convention for
    top_k) and INCLUDED when set to a meaningful value."""
    from tropic import vllm_rollout_client as client_module

    captured = []

    def fake_post(port, path, payload, timeout=60.0):
        captured.append(payload)
        return 200, json.dumps({"choices": [{"text": "x", "index": 0}]})

    monkeypatch.setattr(client_module, "_post_json", fake_post)

    generate_eval_batch_parallel([1111], ["hello"], max_tokens=8, temperature=1.0, top_p=1.0, n=1,
                                  top_k=None, min_p=None)
    assert "top_k" not in captured[-1]
    assert "min_p" not in captured[-1]

    generate_eval_batch_parallel([1111], ["hello"], max_tokens=8, temperature=1.0, top_p=1.0, n=1,
                                  top_k=40, min_p=0.05)
    assert captured[-1]["top_k"] == 40
    assert captured[-1]["min_p"] == 0.05
