"""Verify telemetry setup and flush at the actual application boundary."""

from contextlib import asynccontextmanager
from importlib import import_module

import pytest
from fastapi import FastAPI


@pytest.mark.parametrize("fail", [False, True])
async def test_lifespan_flushes_after_services(monkeypatch, fail):
    api = import_module("sophia.api.app")
    events = []

    @asynccontextmanager
    async def service_lifespan(app, resources):
        events.append("start")
        if fail:
            raise RuntimeError("startup failure")
        yield
        events.append("stop")

    monkeypatch.setattr(api, "_service_lifespan", service_lifespan)
    monkeypatch.setattr(
        api, "setup_service_telemetry", lambda name: events.append(name)
    )
    monkeypatch.setattr(api, "flush_telemetry", lambda: events.append("flush"))

    async def run():
        async with api.lifespan(FastAPI()):
            events.append("run")

    if fail:
        with pytest.raises(RuntimeError, match="startup failure"):
            await run()
        assert events == ["sophia", "start", "flush"]
    else:
        await run()
        assert events == ["sophia", "start", "run", "stop", "flush"]
