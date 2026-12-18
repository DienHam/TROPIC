from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
import torch

from tropic.vllm_client import (
    _wait_for_health,
    generate_eval_batch_parallel,
    generate_rollout_batch_parallel,
    refresh_lora_adapter,
)


_STATE: dict[int, set[str]] = {}


class _FakeVLLMHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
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
    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        n = int(text.replace("answer", ""))
        return {"input_ids": torch.zeros((1, n), dtype=torch.long)}


def test_wait_for_health_succeeds_when_server_up(fake_vllm_servers):
    port = fake_vllm_servers[0]
    _wait_for_health(port, timeout=5.0)


def test_wait_for_health_times_out_when_unreachable():
    with pytest.raises(TimeoutError):
        _wait_for_health(59999, timeout=2.0)


def test_refresh_lora_adapter_first_call_swallows_expected_unload_404(fake_vllm_servers, tmp_path):
    refresh_lora_adapter(fake_vllm_servers, str(tmp_path), lora_name="tropic_live")
    for port in fake_vllm_servers:
        assert "tropic_live" in _STATE[port], f"port {port} never got the adapter loaded"
    refresh_lora_adapter(fake_vllm_servers, str(tmp_path), lora_name="tropic_live")
    for port in fake_vllm_servers:
        assert "tropic_live" in _STATE[port]


def test_refresh_lora_adapter_raises_on_unexpected_load_error(fake_vllm_servers, monkeypatch):
    from tropic import vllm_client as client_module

    real_post = client_module._post_json

    def fake_post(port, path, payload, timeout=60.0):
        if path == "/v1/load_lora_adapter":
            return 400, "some real error"
        return real_post(port, path, payload, timeout)

    monkeypatch.setattr(client_module, "_post_json", fake_post)
    with pytest.raises(RuntimeError, match="load_lora_adapter"):
        refresh_lora_adapter(fake_vllm_servers, "/fake/path", lora_name="tropic_live")


def test_generate_rollout_batch_parallel_splits_and_reassembles_in_order(fake_vllm_servers):
    prompts = [torch.zeros(2, dtype=torch.long), torch.zeros(5, dtype=torch.long),
               torch.zeros(3, dtype=torch.long), torch.zeros(7, dtype=torch.long)]
    tokenizer = _FakeTokenizer()

    results = generate_rollout_batch_parallel(
        fake_vllm_servers, prompts, tokenizer,
        max_new_tokens=16, temperature=1.0, top_p=0.95,
    )

    assert len(results) == 4
    for (generated_ids, gen_len), prompt in zip(results, prompts):
        assert gen_len == prompt.shape[0]
        assert generated_ids.shape[0] == gen_len


def test_generate_eval_batch_parallel_splits_and_reassembles_with_multiple_samples(fake_vllm_servers):
    prompts = ["short", "a bit longer prompt", "mid", "the longest prompt here"]

    results = generate_eval_batch_parallel(
        fake_vllm_servers, prompts,
        max_tokens=64, temperature=1.0, top_p=0.95, n=3,
    )

    assert len(results) == 4
    for samples, prompt in zip(results, prompts):
        assert len(samples) == 3
        for sample_idx, text in enumerate(samples):
            assert text == f"answer{len(prompt)}_{sample_idx}"


def test_generate_eval_batch_parallel_sorts_choices_by_index_defensively(monkeypatch):
    from tropic import vllm_client as client_module

    def fake_post(port, path, payload, timeout=60.0):
        assert path == "/v1/completions"
        prompts, n = payload["prompt"], payload["n"]
        choices = [
            {"text": f"p{pi}s{si}", "index": pi * n + si}
            for pi in range(len(prompts)) for si in range(n)
        ]
        choices.reverse()
        return 200, json.dumps({"choices": choices})

    monkeypatch.setattr(client_module, "_post_json", fake_post)
    results = generate_eval_batch_parallel(
        [9999], ["p0", "p1", "p2"], max_tokens=8, temperature=1.0, top_p=1.0, n=2,
    )
    assert results == [["p0s0", "p0s1"], ["p1s0", "p1s1"], ["p2s0", "p2s1"]]


def test_generate_eval_on_replica_omits_and_includes_optional_sampling_params(monkeypatch):
    from tropic import vllm_client as client_module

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
