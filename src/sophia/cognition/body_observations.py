"""Admit one passive capture with individually addressable measurements."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import math
from typing import Any, Protocol
from uuid import uuid4

import numpy as np
import torch
from pydantic import JsonValue

from sophia.cognition.body_identity import BodyIdentity
from sophia.cognition.experience import (
    WIDTH,
    AdmissionReceipt,
    Experience,
    ExperienceKind,
    canonical_json,
)
from sophia.cognition.experience_content import content_cue
from sophia.cognition.experience_service import ExperienceCoordinator


class ObservationSource(Protocol):
    """A read-only view of the Talos session, including sensor-only bodies."""

    def describe(self) -> dict[str, Any]: ...
    def observe(self) -> dict[str, Any]: ...


def observation_cue(
    sensor: str | None = None, *, value: JsonValue = None
) -> torch.Tensor:
    """Exact lookup by occurrence kind, declared sensor or inline measurement."""
    keys: dict[str, JsonValue] = {"role": "body_observation"}
    if sensor is not None:
        if not isinstance(sensor, str) or not sensor.strip():
            raise ValueError("expected a sensor name")
        keys["sensor"] = sensor
    if value is not None:
        if sensor is None or isinstance(value, dict):
            raise ValueError("measurement lookup requires a sensor and inline value")
        keys["value"] = value
    return content_cue(keys, WIDTH)[None]


def _finite(value: Any) -> bool:
    try:
        return type(value) in (float, int) and math.isfinite(value)
    except OverflowError:
        return False


def _validate_values(value: Any, shape: list[int], dtype: np.dtype[Any]) -> int:
    """Check axes before admission. Null cells remain gaps in partial scans."""
    if shape:
        if not isinstance(value, list) or len(value) != shape[0]:
            raise ValueError("wrong observation dimensions")
        return sum(_validate_values(v, shape[1:], dtype) for v in value)
    if value is None:
        return 0
    if dtype.kind in "iu":
        bounds = np.iinfo(dtype)
        valid = type(value) is int and bounds.min <= value <= bounds.max
    elif dtype.kind == "b":
        valid = isinstance(value, bool)
    else:
        valid = _finite(value) and abs(value) <= float(np.finfo(dtype).max)
    if not valid:
        raise ValueError("invalid sample value")
    return 1


class BodyObservationSession:
    """Record a frame atomically. Movement, command dispatch and policy are separate."""

    def __init__(
        self,
        memory: ExperienceCoordinator,
        body: ObservationSource,
        *,
        max_age: Mapping[str, float] | None = None,
        read_payload: Callable[[str], bytes] | None = None,
    ) -> None:
        self.memory = memory
        self.body = body
        manifest = deepcopy(body.describe())
        self.identity = BodyIdentity.bind(manifest, memory.life_id)
        if self.identity.body_id is None:
            raise ValueError("body_id required for observation admission")
        self._manifest = manifest
        sensors = manifest["sensors"]
        self._sensors = {s["name"]: s for s in sensors}
        if len(self._sensors) != len(sensors) or not all(
            isinstance(key, str) and key.strip() for key in self._sensors
        ):
            raise ValueError("invalid or duplicate sensor name")
        self._ages = dict(max_age or {})
        if self._ages.keys() - self._sensors.keys() or any(
            not _finite(age) or age < 0 for age in self._ages.values()
        ):
            raise ValueError("invalid sensor age policy")
        self._read_payload = read_payload
        self._last_capture = -math.inf
        self._closed = False
        self._last_times: dict[str, float] = {}

    def close(self) -> None:
        """Invalidate this reader without closing the borrowed transport."""
        self._closed = True

    def payload(self, sample: dict[str, Any]) -> bytes:
        """Resolve an opaque reference through the body's reader and recheck its bytes."""
        value = sample["value"]
        ref = value["payload_ref"]
        size = value["size_bytes"]
        expected = math.prod(sample["shape"]) * np.dtype(sample["dtype"]).itemsize
        if (
            not isinstance(ref, str)
            or not ref
            or type(size) is not int
            or size != expected
        ):
            raise ValueError("invalid payload descriptor")
        if self._read_payload is None:
            raise FileNotFoundError("payload reader unavailable")
        try:
            data = self._read_payload(ref)
        except KeyError as exc:
            raise FileNotFoundError("payload unavailable") from exc
        if (
            not isinstance(data, bytes)
            or len(data) != size
            or hashlib.sha256(data).hexdigest() != value["sha256"]
        ):
            raise ValueError("payload integrity check failed")
        return data

    def _sample(self, name: str, frame: dict[str, Any]) -> dict[str, Any]:
        spec = self._sensors[name]
        sample = {
            k: spec[k]
            for k in (
                "dtype",
                "shape",
                "units",
                "frame",
                "rate_hz",
                "modality",
                "representation",
                "source_shape",
            )
            if k in spec
        }
        status = frame.get("sensor_status", {}).get(name)
        if (
            name in self._manifest.get("unavailable_capabilities", ())
            or spec.get("available") is False
        ):
            return dict(sample, status="unavailable")
        captured = frame.get("sensor_times", {}).get(name, frame["capture_time"])
        if not _finite(captured) or captured > frame["body_time"]:
            return dict(sample, status="invalid")
        sample["capture_time"] = captured
        if status in ("missing", "unavailable", "invalid", "stale"):
            return dict(sample, status=status)
        if status not in (None, "quiet", "present"):
            return dict(sample, status="invalid")
        if captured <= self._last_times.get(name, -math.inf) or (
            name in self._ages and frame["body_time"] - captured > self._ages[name]
        ):
            return dict(sample, status="stale")
        if name not in frame["observation"]:
            return dict(sample, status="quiet" if status == "quiet" else "missing")

        value = frame["observation"][name]
        try:
            shape = spec["shape"]
            dtype = np.dtype(spec["dtype"])
            if dtype.kind not in "fiub" or any(
                type(n) is not int or n < 1 for n in shape
            ):
                raise ValueError("unsupported sensor space")
            if isinstance(value, dict):
                if set(value) != {"payload_ref", "size_bytes", "sha256"}:
                    raise ValueError("invalid payload descriptor")
                self.payload(dict(sample, value=value))
            elif not _validate_values(value, shape, dtype):
                return dict(sample, status="missing")
        except OSError:
            return dict(sample, status="unavailable")
        except (ValueError, TypeError, KeyError, OverflowError):
            return dict(sample, status="invalid")
        return dict(sample, status=status or "present", value=value)

    def observe(self) -> AdmissionReceipt:
        """Admit only fresh envelopes. Keep missing or unusable modalities explicit."""
        if self._closed:
            raise RuntimeError("body observation session is closed")
        if self.body.describe() != self._manifest:
            raise ValueError("body manifest changed during the session")
        frame = self.body.observe()
        self.identity.check(frame)
        captured, now = frame["capture_time"], frame["body_time"]
        if (
            not _finite(captured)
            or not _finite(now)
            or not self._last_capture < captured <= now
        ):
            raise ValueError("stale or invalid body observation")
        if not isinstance(frame.get("observation"), dict) or any(
            not isinstance(frame.get(key, {}), dict)
            for key in ("sensor_status", "sensor_times")
        ):
            raise ValueError("malformed body observation")
        samples = {name: self._sample(name, frame) for name in self._sensors}
        fresh = {
            name: s["capture_time"]
            for name, s in samples.items()
            if s["status"] in ("present", "quiet")
        }
        content = {
            key: self._manifest[key]
            for key in (
                "body_id",
                "world_frame",
                "clock",
                "time_basis",
                "unavailable_capabilities",
            )
            if key in self._manifest
        }
        content.update(capture_time=captured, body_time=now, samples=samples)
        event = Experience(
            life_id=self.memory.life_id,
            event_id=uuid4().hex,
            conversation_id=self.identity.session_id,
            request_id=uuid4().hex,
            kind=ExperienceKind.OBSERVATION,
            source="body",
            role="body_observation",
            occurred_at=datetime.now(timezone.utc),
            content_json=canonical_json(content),
        )
        cues = [observation_cue()]
        for name in sorted(fresh):
            cues.append(observation_cue(name))
            value = samples[name].get("value")
            if value is not None and not isinstance(value, dict):
                cues.append(observation_cue(name, value=value))
        receipt = self.memory.admit(event, torch.cat(cues))
        self._last_capture = captured
        self._last_times.update(fresh)
        return receipt
