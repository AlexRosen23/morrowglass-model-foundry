"""One test per bug found on 2026-12-22. Serving bugs use a scripted fake model, so nothing here trains for long."""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anyio
import numpy as np
import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from conftest import tiny_cfg
from morrowglass.api import app as app_module
from morrowglass.api.store import Store
from morrowglass.contracts import GUARD_TESTS, export_artifact, validate_manifest
from morrowglass.eval.ngram import KneserNey
from morrowglass.experiments import analyze as an
from morrowglass.experiments import runner
from morrowglass.experiments.registry import ALL, build
from morrowglass.hub import export_hf
from morrowglass.inference.generate import _filtered_probs
from morrowglass.repro import REPO_ROOT, read_json, write_json
from morrowglass.serving import openai_api
from morrowglass.serving.openai_api import build_openai_router
from morrowglass.train.trainer import Trainer, train_from_config
from test_seed_followups import _digitsum, _record, dirs  # noqa: F401 - fixture


# ------------------------------------------------------------------ serving
class CountingLock:
    def __init__(self) -> None:
        self.lock, self.entered = threading.Lock(), 0

    def __enter__(self) -> None:
        self.entered += 1
        self.lock.acquire()

    def __exit__(self, *_: object) -> None:
        self.lock.release()


class ScriptedBackend:
    """Always continues with the same text; ``on_step`` runs before each token."""

    model_id, kind, block_size, vocab_size = "scripted", "fake", 64, 128

    def __init__(self, script: str, on_step: Callable[[int], None] = lambda i: None) -> None:
        self.script, self.on_step, self.lock = script, on_step, CountingLock()

    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(map(chr, ids))

    def describe(self) -> dict[str, Any]:
        return {}

    def stepper(self) -> Any:
        backend, step = self, iter(range(10_000))

        class Stepper:
            def next_logits(self, ids: list[int]) -> torch.Tensor:
                i = next(step)
                backend.on_step(i)
                logits = torch.full((128,), -50.0)
                logits[ord(backend.script[i])] = 50.0
                return logits

        return Stepper()


def _app(backend: ScriptedBackend) -> FastAPI:
    app = FastAPI()
    app.include_router(build_openai_router(lambda model: backend, lambda: []))  # type: ignore[arg-type,return-value]
    return app


def _streamed(body: str) -> tuple[str, str]:
    chunks = [json.loads(ln[6:])["choices"][0] for ln in body.splitlines() if ln.startswith("data: {")]
    text = "".join(c["delta"].get("content", "") if "delta" in c else c["text"] for c in chunks)
    return text, chunks[-1]["finish_reason"]


def test_a_stream_that_hits_a_stop_matches_the_plain_reply() -> None:
    client = TestClient(_app(ScriptedBackend("Good.\n\nMore text follows here")))
    req = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20, "temperature": 0}
    plain = client.post("/v1/chat/completions", json=req).json()["choices"][0]
    assert (plain["message"]["content"], plain["finish_reason"]) == ("Good.", "stop")
    assert _streamed(client.post("/v1/chat/completions", json={**req, "stream": True}).text) == ("Good.", "stop")
    req = {"prompt": "hi", "max_tokens": 20, "temperature": 0, "stop": "Mo", "stream": True}
    assert _streamed(client.post("/v1/completions", json=req).text) == ("Good.\n\n", "stop")


def test_requests_waiting_for_a_stream_do_not_hang_the_server() -> None:
    def on_step(i: int) -> None:
        until = time.time() + 3
        while i == 1 and backend.lock.entered < 2 and time.time() < until:
            time.sleep(0.01)  # a second request is now waiting for this model
        time.sleep(0.05)

    backend = ScriptedBackend("x" * 10, on_step)
    done: list[int] = []
    with TestClient(_app(backend)) as client:
        assert client.portal is not None

        def threads(n: int) -> None:
            anyio.to_thread.current_default_thread_limiter().total_tokens = n

        def post(stream: bool) -> None:
            r = client.post("/v1/completions", json={"prompt": "a", "max_tokens": 10, "stream": stream})
            done.append(r.status_code)

        client.portal.call(threads, 2)  # the server's pool has 40; two show the same thing
        calls = [threading.Thread(target=post, args=(s,), daemon=True) for s in (True, False, False, False)]
        try:
            calls[0].start()
            time.sleep(0.02)
            for t in calls[1:]:
                t.start()
            for t in calls:
                t.join(timeout=8)
            finished = list(done)
        finally:
            client.portal.call(threads, 40)  # lets a hung server end, so the test fails instead of blocking
            for t in calls:
                t.join(timeout=8)
    assert finished == [200] * 4


def test_a_client_that_leaves_mid_stream_frees_the_model() -> None:
    backend = ScriptedBackend("x" * 10)

    async def leave_early() -> None:
        req = openai_api.CompletionRequest(prompt="a", stream=True)
        events = openai_api._in_own_thread(
            openai_api._stream_events(backend, [97], req, [], 10, {}, chat=False))  # type: ignore[arg-type]
        await events.__anext__()
        assert backend.lock.lock.locked()
        await events.aclose()  # type: ignore[attr-defined]
        assert not backend.lock.lock.locked()

    anyio.run(leave_early)


def test_bad_v1_requests_get_the_openai_error_shape() -> None:
    client = TestClient(app_module.app)
    for field, value in (("n", 2), ("temperature", 3), ("max_tokens", 5000), ("seed", 2**64)):
        r = client.post("/v1/completions", json={"prompt": "x", field: value})
        assert r.status_code == 422 and r.json()["error"]["param"] == field
        assert r.json()["error"]["type"] == "invalid_request_error"
    r = client.post("/api/generate", json={"run_id": "x"})
    assert r.status_code == 422 and r.json()["detail"][0]["loc"] == ["body", "prompt"]  # the workbench's own shape


def test_unusual_values_are_not_server_errors() -> None:
    client = TestClient(app_module.app)
    nan = '{"run_id": "x", "prompt": "x", "temperature": NaN}'
    assert client.post("/api/generate", content=nan, headers={"Content-Type": "application/json"}).status_code == 422
    assert client.post("/api/generate", json={"run_id": "x", "prompt": "x", "seed": 2**64}).status_code == 422
    assert client.post("/v1/completions", json={"model": "x" * 300, "prompt": "x"}).status_code == 404
    assert client.get("/api/runs/" + "x" * 300).status_code == 404
    assert client.get("/api/experiments/" + "x" * 300).status_code == 404
    p = _filtered_probs(torch.tensor([1.0, 3.0, 2.0]), 1e-40, None)
    assert p.tolist() == [0.0, 1.0, 0.0]


def test_the_ngram_baseline_takes_temperature_zero_and_negative_seeds(monkeypatch: pytest.MonkeyPatch) -> None:
    ids = np.frombuffer(b"to be or not to be that is the question " * 5, dtype=np.uint8).astype(np.int64)
    kn = KneserNey(3, 256, 1).fit(ids)
    rng = np.random.default_rng(0)
    assert kn.sample([ord("t")], 8, rng, temperature=0) == kn.sample([ord("t")], 8, rng, temperature=0)
    assert len(kn.sample([ord("z")], 8, rng, temperature=0.001)) == 8

    class Tok:
        def encode(self, s: str) -> list[int]:
            return list(s.encode())

        def decode(self, i: list[int]) -> str:
            return bytes(i).decode("latin-1")

    st = Store()
    monkeypatch.setattr(st, "baseline_model", lambda d, t: (kn, Tok(), 3))
    assert len(st.baseline_generate("d", "byte", "to", 5, -1, 0.8)["text"]) == 5


# ------------------------------------------------------------------ locked test split
@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, str]:
    root = tmp_path_factory.mktemp("reg")
    s = train_from_config(tiny_cfg(max_steps=10, experiment="unit"), quiet=True, runs_dir=root / "runs",
                          ckpt_root=root / "ckpt")
    return root / "runs", root / "ckpt", s["run_id"]


class _Task:
    def __init__(self, result: Callable[[], dict[str, Any]]) -> None:
        self.result = result

    def test_eval(self, model: Any, dev: str) -> dict[str, Any]:
        return self.result()


def test_final_test_is_logged_before_the_split_is_opened(trained: tuple[Path, Path, str], tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    runs, ck, rid = trained
    log = tmp_path / "log.jsonl"
    monkeypatch.setattr(runner, "TEST_LOG", log)

    def crash() -> dict[str, Any]:
        raise RuntimeError("out of memory")

    monkeypatch.setattr(runner, "build_task", lambda cfg: _Task(crash))
    with pytest.raises(RuntimeError):
        runner.final_test([rid], "unit test", runs_dir=runs, ckpt_root=ck, include_baseline=False)
    assert json.loads(log.read_text())["runs"] == [rid]


def test_a_mistyped_run_stops_final_test_before_any_scoring(trained: tuple[Path, Path, str], tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    runs, ck, rid = trained
    opened: list[int] = []
    monkeypatch.setattr(runner, "TEST_LOG", tmp_path / "log.jsonl")
    monkeypatch.setattr(runner, "build_task", lambda cfg: _Task(lambda: opened.append(1) or {}))  # type: ignore[func-returns-value]
    with pytest.raises(FileNotFoundError):
        runner.final_test([rid, "typo"], "unit test", runs_dir=runs, ckpt_root=ck, include_baseline=False)
    assert opened == [] and not (tmp_path / "log.jsonl").exists()


# ------------------------------------------------------------------ verdicts
def test_a_cancelled_run_leaves_the_verdict_pending(dirs: tuple[Path, Path]) -> None:  # noqa: F811
    runs, _ = dirs
    _digitsum(runs, {s: (0.10, 0.95) for s in range(5)})
    assert an.analyze("digitsum-scratchpad-seeds")["verdict"] == "supported"
    rid = build("digitsum-scratchpad-seeds").arms[0].run_id
    s = read_json(runs / rid / "summary.json")
    write_json(runs / rid / "summary.json", {**s, "status": "cancelled"})
    r = an.analyze("digitsum-scratchpad-seeds")
    assert r["verdict"] == "pending" and r["missing_runs"] == [rid]
    flagship = build("scratch").arms[0]
    _record(runs, flagship.run_id, 0, {}, {})  # stopped before its first evaluation
    s = read_json(runs / flagship.run_id / "summary.json")
    write_json(runs / flagship.run_id / "summary.json", {**s, "status": "time_budget"})
    assert an.analyze("scratch")["verdict"] == "pending"


# ------------------------------------------------------------------ exports of re-trained weights
def test_exports_of_retrained_weights_carry_their_own_score(trained: tuple[Path, Path, str], tmp_path: Path) -> None:
    runs, ck, rid = tmp_path / "runs", tmp_path / "ckpt", trained[2]
    shutil.copytree(trained[0], runs)
    shutil.copytree(trained[1], ck)
    write_json(runs / rid / "test_eval.json", {"evaluated": "2026-11-09T00:00:00+00:00", "results": {
        "test": {"bits_per_byte": 1.234, "bits_per_byte_ci95": [1.2, 1.3]}}})
    write_json(ck / rid / "REPRODUCED.json", {"origin": "reproduced", "val_bpb": {
        "committed": 5.0, "reproduced": 7.654, "reproduced_ci95": [7.6, 7.7]}})
    export_artifact(rid, out_root=tmp_path / "art", runs_dir=runs, ckpt_root=ck)
    m = read_json(tmp_path / "art" / rid / "model_artifact.json")
    assert validate_manifest(m) == []
    assert m["evaluation"]["val"]["bits_per_byte"] == 7.654 and m["evaluation"]["test"] is None
    assert m["producer"]["checkpoint_origin"] == "reproduced" and "re-trained" in m["limitations"][-1]
    export_hf(rid, out_root=tmp_path / "hf", card_root=tmp_path / "cards", runs_dir=runs, ckpt_root=ck)
    card = (tmp_path / "hf" / rid / "README.md").read_text()
    assert "Re-trained weights" in card and "7.654" in card and "1.234" not in card
    assert not (tmp_path / "cards").exists()  # the committed card describes the original weights
    with pytest.raises(ValueError, match="re-trained"):
        runner.final_test([rid], "unit test", runs_dir=runs, ckpt_root=ck, include_baseline=False)


# ------------------------------------------------------------------ trainer
def test_a_fresh_run_does_not_report_an_older_checkpoint(run_dirs: tuple[Path, Path]) -> None:
    cfg = tiny_cfg(max_steps=10)
    assert train_from_config(cfg, quiet=True, runs_dir=run_dirs[0], ckpt_root=run_dirs[1])["final"]
    tr = Trainer(cfg, runs_dir=run_dirs[0], ckpt_root=run_dirs[1], quiet=True)
    batch = tr.task.batch

    def stop_at_once(*a: Any, **k: Any) -> Any:
        (tr.run_dir / "STOP").touch()
        return batch(*a, **k)

    tr.task.batch = stop_at_once  # type: ignore[method-assign]
    s = tr.train()
    assert s["status"] == "cancelled" and s["best_step"] == -1 and s["final"] == {}


def test_resuming_after_a_crash_keeps_one_record_per_step(run_dirs: tuple[Path, Path]) -> None:
    cfg = tiny_cfg(max_steps=20, checkpoint_interval=10, log_interval=2, eval_interval=5)
    tr = Trainer(cfg, runs_dir=run_dirs[0], ckpt_root=run_dirs[1], quiet=True)
    batch, calls = tr.task.batch, iter(range(1, 100))

    def crash_at_18(*a: Any, **k: Any) -> Any:
        if next(calls) == 18:
            raise KeyboardInterrupt
        return batch(*a, **k)

    tr.task.batch = crash_at_18  # type: ignore[method-assign]
    with pytest.raises(KeyboardInterrupt):
        tr.train()
    log = tr.run_dir / "metrics.jsonl"
    with open(log, "a") as f:
        f.write('{"kind": "tra')  # cut off mid-write
    train_from_config(cfg, quiet=True, resume=tr.ckpt_dir / "last.pt", runs_dir=run_dirs[0], ckpt_root=run_dirs[1])
    recs = [json.loads(ln) for ln in log.read_text().splitlines()]
    assert [r["step"] for r in recs if r["kind"] == "eval"] == [5, 10, 15, 20]
    assert [r["step"] for r in recs if r["kind"] == "train"] == [1, *range(2, 21, 2)]


# ------------------------------------------------------------------ script and manifest
def test_make_standard_runs_or_names_every_registered_experiment() -> None:
    script = (REPO_ROOT / "scripts" / "run_standard.sh").read_text()
    loop = re.search(r"for exp in (.*?); do", script)
    left_out = re.search(r"Not included.*\n#(.*)", script)
    assert loop and left_out and sorted(loop[1].split() + left_out[1].split()) == sorted(ALL)


def test_the_manifest_names_tests_that_exist() -> None:
    example = read_json(REPO_ROOT / "contracts" / "examples" / "model_artifact.lm-byte-small-2822813d-s0.json")
    assert example["tests"] == GUARD_TESTS
    for t in GUARD_TESTS:
        file, name = t.split("::")
        assert f"def {name}(" in (REPO_ROOT / file).read_text()
