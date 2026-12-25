"""Regression tests for ModelPool crashed-worker cleanup and CLI --config overrides."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from vprot import cli
from vprot.serve.vram_manager import ModelPool


class _FakeWorker:
    def __init__(self, name: str):
        self.model_name = name
        self.is_running = True
        self.vram_footprint_mb = 100.0

    async def start(self):
        return {"event": "ready", "model": self.model_name}

    async def stop(self):
        self.is_running = False

    async def ping(self):
        return {"ok": True}

    async def trim(self):
        return 0.0

    async def call(self, payload, timeout_s=300.0):
        return {"ok": True}


def test_crashed_worker_cleanup_resets_in_flight():
    async def _run():
        pool = ModelPool(_FakeWorker, total_vram_mb=100000.0)
        model = "vprot-relax"

        _, worker_a, gen_a = await pool.acquire(model)
        assert pool._slots[model].in_flight == 1

        # Simulate daemon crash while request A is in flight
        worker_a.is_running = False

        # Request B re-acquires the same slot, triggering crashed-worker cleanup
        _, _, gen_b = await pool.acquire(model)
        assert gen_b > gen_a

        # Request A's stale-generation release is ignored; Request B releases normally
        await pool.release(model, generation=gen_a, count_request=True)
        await pool.release(model, generation=gen_b, count_request=True)

        assert pool._slots[model].in_flight == 0
        await pool.unload(model, force=False)
        await pool.shutdown_all()

    asyncio.run(_run())


@pytest.mark.parametrize(
    "argv,cfg_dict,expected",
    [
        (["--engine", "vprot-boltzgen"], {"engine": "vprot-relax"}, {"engine": "vprot-boltzgen"}),
        (["--engine", "vprot-boltzgen", "--exact"], {"precision": "fast"}, {"precision": "exact"}),
        (["--engine", "vprot-boltzgen", "--dry-run"], {"dry_run": False}, {"dry_run": True}),
        (["--engine", "vprot-boltzgen", "--weights-dir", "/tmp/w"], {"weights_dir": "/tmp/old"}, {"weights_dir": Path("/tmp/w")}),
    ],
)
def test_cli_flag_overrides_config_without_duplicate_kwargs(tmp_path, monkeypatch, argv, cfg_dict, expected):
    cfg_path = tmp_path / "job.json"
    cfg_path.write_text(json.dumps(cfg_dict), encoding="utf-8")
    out_dir = tmp_path / "out"

    captured = {}

    def _fake_run(engine, out_dir, precision="fast", weights_dir=None, dry_run=False, **kwargs):
        captured.update(
            engine=engine,
            out_dir=out_dir,
            precision=precision,
            weights_dir=weights_dir,
            dry_run=dry_run,
            kwargs=kwargs,
        )
        return SimpleNamespace(
            dry_run=dry_run,
            engine=engine,
            precision=precision,
            out_dir=out_dir,
            command=["vprot", engine],
            candidates=[],
            elapsed_sec=0.0,
            metadata={},
            artifacts={},
            exit_code=0,
        )

    monkeypatch.setattr(cli, "hub_run", _fake_run)
    rc = cli._run_hub_cli(["--config", str(cfg_path), "--out-dir", str(out_dir)] + argv)
    assert rc == 0
    for k, v in expected.items():
        assert captured[k] == v
    for reserved in ("engine", "out_dir", "weights_dir", "precision", "dry_run"):
        assert reserved not in captured["kwargs"]
