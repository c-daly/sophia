"""Sophia's experience boundary and reversible Cliste representation."""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property, lru_cache
from typing import Literal

import numpy as np
import torch
from cliste.codecs.text import SequenceCodebook, read_utf8, utf8_vectors
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
)

from sophia.cognition.experience_content import (
    TEXT_CUE_CODEC,
    restore,
    separate,
    text_cues,
)
from sophia.cognition.tensors import content_digest

WIDTH = 2048
LEGACY_CODEC_VERSION = "cliste-utf8-0.2.0"
CONTENT_V2 = "cliste-utf8-content-v2"
CODEC_VERSION = "cliste-utf8-content-v3"
READABLE_CODECS = {LEGACY_CODEC_VERSION, CONTENT_V2, CODEC_VERSION}
VECTOR_BYTES = WIDTH * np.dtype("<c8").itemsize


def canonical_json(value: JsonValue) -> str:
    """Preserve structured content and reject non-JSON numerical values."""
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


class ExperienceKind(StrEnum):
    OBSERVATION = "observation"
    PROPOSAL = "proposal"
    INFERENCE = "inference"
    RECOLLECTION = "recollection"
    OUTPUT = "output"
    PROCESSING_RESULT = "processing_result"
    CORRECTION = "correction"
    THOUGHT = "thought"
    CONTEXT = "context"


class Experience(BaseModel):
    """Immutable received or produced material with its actual source and role."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    life_id: str = Field(min_length=1)
    event_id: str = Field(min_length=1)
    conversation_id: str = Field(min_length=1)
    request_id: str = Field(min_length=1)
    kind: ExperienceKind
    source: str = Field(min_length=1)
    role: str = Field(min_length=1)
    occurred_at: AwareDatetime
    produced_at: AwareDatetime | None = None
    related_event_ids: tuple[str, ...] = ()
    content_json: str

    @field_validator("content_json")
    @classmethod
    def normalize_content(cls, value: str) -> str:
        return canonical_json(json.loads(value))

    @property
    def content(self) -> JsonValue:
        """Return a fresh value, independent of the retained experience."""
        return json.loads(self.content_json)  # type: ignore[no-any-return]

    def wire_text(self) -> str:
        """Lossless journal envelope. Only the legacy codec encodes this as a state."""
        data = self.model_dump(mode="json", exclude={"content_json"})
        data["content"] = self.content
        return canonical_json(data)

    def source_digest(self) -> str:
        """Bind the decoded event, including its provenance, to the original input."""
        return hashlib.sha256(self.wire_text().encode("utf-8")).hexdigest()

    def utterance(self) -> str | None:
        """Use the actual utterance once, excluding request history and context copies."""
        if (self.kind, self.role) not in {
            (ExperienceKind.OBSERVATION, "user"),
            (ExperienceKind.OUTPUT, "assistant"),
        }:
            return None
        content = self.content
        payload = content.get("payload") if isinstance(content, dict) else None
        text = payload.get("text") if isinstance(payload, dict) else None
        return text if isinstance(text, str) else None

    def split_material(self, codec_version: str = CODEC_VERSION) -> tuple[str, str]:
        """Keep event identity and provenance in Sophia's durable receipt."""
        if codec_version not in (CONTENT_V2, CODEC_VERSION):
            raise ValueError("incompatible content codec")
        content, omitted = separate(
            self.content, retain_generation=codec_version == CONTENT_V2
        )
        material = canonical_json(
            {"kind": self.kind.value, "role": self.role, "content": content}
        )
        header = self.model_dump(mode="json", exclude={"kind", "role", "content_json"})
        return material, canonical_json({"header": header, "omitted": omitted})

    def provenance_for(self, text: str, codec_version: str) -> str:
        """Match the retained material exactly before reconstructing its header."""
        material, provenance = self.split_material(codec_version)
        if material != text and codec_version == CONTENT_V2:
            # Two v2 writers shipped on the branch. The second detached
            # experience_generation before the representation was versioned.
            material, provenance = self.split_material()
        if text != material:
            raise ValueError("encoded material does not recover its experience")
        return provenance

    @classmethod
    def from_material(
        cls, text: str, provenance: str, codec_version: str = CODEC_VERSION
    ) -> Experience:
        data = json.loads(text)
        detached = json.loads(provenance)
        restore(data["content"], detached["omitted"])
        data.update(detached["header"])
        experience = cls.from_wire_text(canonical_json(data))
        if experience.provenance_for(text, codec_version) != provenance:
            raise ValueError("invalid experience material or provenance")
        return experience

    @classmethod
    def from_wire_text(cls, text: str) -> Experience:
        data = json.loads(text)
        if (
            not isinstance(data, dict)
            or "content" not in data
            or "content_json" in data
        ):
            raise ValueError("invalid encoded experience")
        data["content_json"] = canonical_json(data.pop("content"))
        return cls.model_validate(data)


def vector_bytes(vectors: torch.Tensor, *, allow_empty: bool = False) -> bytes:
    """Serialize finite complex rows losslessly for the Sophia journal."""
    if (
        vectors.dtype != torch.complex64
        or vectors.ndim != 2
        or vectors.shape[1] != WIDTH
        or (not allow_empty and not len(vectors))
        or not torch.isfinite(vectors).all()
    ):
        raise ValueError(f"expected finite complex64 rows of width {WIDTH}")
    return (
        vectors.detach()
        .cpu()
        .resolve_conj()
        .resolve_neg()
        .numpy()
        .astype("<c8", copy=False)
        .tobytes()
    )


def vector_rows(data: bytes, *, allow_empty: bool = False) -> torch.Tensor:
    if len(data) % VECTOR_BYTES or (not allow_empty and not data):
        raise ValueError("invalid encoded vector length")
    rows = (
        np.frombuffer(data, dtype="<c8")
        .astype(np.complex64, copy=True)
        .reshape(-1, WIDTH)
    )
    result = torch.from_numpy(rows)
    if not torch.isfinite(result).all():
        raise ValueError("invalid encoded vector values")
    return result


@dataclass(frozen=True)
class EncodedExperience:
    """Journal record. Only material and cues are supplied to Cliste."""

    experience: Experience
    material: bytes
    cues: bytes
    codec_version: str = CODEC_VERSION
    text_cue_codec: str | None = None
    _fresh_provenance: str | None = field(
        default=None, init=False, compare=False, repr=False
    )

    @classmethod
    def from_source(
        cls,
        experience: Experience,
        cues: torch.Tensor | None,
        text_cue_codec: str | None,
    ) -> EncodedExperience:
        """Split once and keep provenance only on the immutable encoder result."""
        text, provenance = experience.split_material()
        encoded = cls(
            experience=experience,
            text_cue_codec=text_cue_codec,
            material=vector_bytes(_encode_material(text)),
            cues=vector_bytes(cues, allow_empty=True) if cues is not None else b"",
        )
        # This init=False field cannot be supplied by a journal or carried over
        # by dataclasses.replace when either the event or the rows change.
        object.__setattr__(encoded, "_fresh_provenance", provenance)
        return encoded

    @property
    def derived_text_cues(self) -> bool:
        return self.text_cue_codec is not None

    def to_bytes(self) -> bytes:
        """Persist the complete source envelope separately from its vector rows."""
        # Do not duplicate an entire dense row per fragment in the journal.
        # The codec is explicit, and replay verifies every regenerated byte.
        saved: JsonValue = (
            {
                "codec": self.text_cue_codec,
                "sha256": hashlib.sha256(self.cues).hexdigest(),
            }
            if self.derived_text_cues
            else base64.b64encode(self.cues).decode("ascii")
        )
        return canonical_json(
            {
                "codec_version": self.codec_version,
                "experience": self.experience.wire_text(),
                "material": base64.b64encode(self.material).decode("ascii"),
                "cues": saved,
            }
        ).encode("utf-8")

    @classmethod
    def from_bytes(cls, payload: bytes) -> EncodedExperience:
        data = json.loads(payload)
        if (
            set(data) != {"codec_version", "experience", "material", "cues"}
            or data["codec_version"] not in READABLE_CODECS
        ):
            raise ValueError("incompatible experience representation")
        experience = Experience.from_wire_text(data["experience"])
        saved = data["cues"]
        if isinstance(saved, dict):
            text = experience.utterance()
            if text is None or data["codec_version"] == LEGACY_CODEC_VERSION:
                raise ValueError("missing text for local cue replay")
            codec = saved.get("codec")
            if not isinstance(codec, str):
                raise ValueError("missing local text cue codec")
            cues = vector_bytes(text_cues(text, WIDTH, codec=codec))
            if saved != {
                "codec": codec,
                "sha256": hashlib.sha256(cues).hexdigest(),
            }:
                raise ValueError("reconstructed text cues disagree with the journal")
        else:
            cues = base64.b64decode(saved, validate=True)
        encoded = cls(
            codec_version=data["codec_version"],
            experience=experience,
            material=base64.b64decode(data["material"], validate=True),
            cues=cues,
            text_cue_codec=saved["codec"] if isinstance(saved, dict) else None,
        )
        encoded.validate()
        return encoded

    def validate(self) -> None:
        if self.codec_version not in READABLE_CODECS:
            raise ValueError("incompatible experience representation")
        self.verified_provenance()
        vector_rows(self.cues, allow_empty=True)

    @cached_property
    def _decoded_material(self) -> str:
        """Strictly validate imported material once per immutable record."""
        text: str = read_utf8(vector_rows(self.material))
        return text

    def verified_provenance(self) -> str | None:
        """Recover the exact original split for receipt reconstruction."""
        if self._fresh_provenance is not None:
            return self._fresh_provenance
        # A caller supplying a mutable buffer must get a fresh read on every check.
        text = (
            self._decoded_material
            if isinstance(self.material, bytes)
            else read_utf8(vector_rows(self.material))
        )
        if self.codec_version == LEGACY_CODEC_VERSION:
            if self.experience.wire_text() != text:
                raise ValueError("encoded material does not recover its experience")
            return None
        return self.experience.provenance_for(text, self.codec_version)


class ExperienceEncoder:
    """Translate the boundary content with the released generic text codec."""

    def encode(
        self, experience: Experience, cues: torch.Tensor | None = None
    ) -> EncodedExperience:
        text = experience.utterance() if cues is None else None
        if text is not None:
            cues = text_cues(text, WIDTH)
        return EncodedExperience.from_source(
            experience, cues, TEXT_CUE_CODEC if text is not None else None
        )


class AdmissionReceipt(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    life_id: str = Field(min_length=1)
    event_id: str = Field(min_length=1)
    sequence: int = Field(gt=0)
    codec_version: str
    whole_digest: str
    material_digest: str
    material_members_digest: str
    cue_members_digest: str
    time_digest: str
    occurred_at: AwareDatetime
    status: Literal["committed"] = "committed"
    # Stored alongside the journal receipt. Never an input to Cliste or a public projection.
    provenance: str | None = Field(default=None, repr=False, exclude=True)
    source_digest: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$", repr=False, exclude=True
    )

    def in_conversation(self, conversation_id: str) -> bool:
        """Join a verified receipt to its conversation after Cliste returns it."""
        if self.provenance is None:
            return False
        return bool(
            json.loads(self.provenance)["header"]["conversation_id"] == conversation_id
        )

    def to_bytes(self) -> bytes:
        if self.provenance is None and self.source_digest is None:
            return self.model_dump_json().encode("utf-8")
        data = self.model_dump(mode="json")
        if self.provenance is not None:
            data["provenance"] = self.provenance
        if self.source_digest is not None:
            data["source_digest"] = self.source_digest
        return canonical_json(data).encode("utf-8")


@dataclass(frozen=True)
class RecalledOccurrence:
    """Detached vector members of an exact recalled outer whole."""

    receipt: AdmissionReceipt
    material: torch.Tensor
    cues: torch.Tensor
    whole: torch.Tensor | None = None
    material_whole: torch.Tensor | None = None
    time_vector: torch.Tensor | None = None


@dataclass(frozen=True)
class DecodedExperience:
    receipt: AdmissionReceipt
    experience: Experience
    cues: torch.Tensor


@lru_cache(maxsize=1)
def _byte_codebook() -> SequenceCodebook:
    """Cliste codecs 0.3.1 digital alphabet for utf8_vectors at Sophia's width."""
    # One Latin-1 index per possible UTF-8 octet. The public row decoder
    # discovers EOS without the full reader's encode-and-compare pass.
    alphabet = "".join(chr(i) for i in range(245) if i not in (192, 193))
    return SequenceCodebook(alphabet, dim=WIDTH, seed=19018)


@lru_cache(maxsize=1)
def _byte_positions() -> torch.Tensor:
    """Fixed positions for one Cliste 0.3.1 row, including its end pointer."""
    keys: torch.Tensor = _byte_codebook().positions(torch.arange(WIDTH // 64))
    return keys


@torch.no_grad()
def _encode_material(text: str) -> torch.Tensor:
    """Reuse the same position keys across rows, keeping Cliste's reduction order."""
    data = text.encode("utf-8")
    capacity = WIDTH // 64 - 1
    if len(data) <= capacity:
        single: torch.Tensor = utf8_vectors(text, dim=WIDTH)
        return single
    codec = _byte_codebook()
    positions = _byte_positions()
    symbols = {ord(c): i for i, c in enumerate(codec.alphabet)}
    rows = []
    start = 0
    while start < len(data):
        end = min(start + capacity, len(data))
        # A row must end on a complete Unicode scalar, even at a full boundary.
        while end < len(data) and data[end] & 0xC0 == 0x80:
            end -= 1
        indices = [symbols[byte] for byte in data[start:end]]
        indices.append(codec.end_id)
        ids = torch.tensor(indices, device=codec.prototypes.device, dtype=torch.int64)
        rows.append((codec.prototypes[ids] * positions[: len(indices)]).sum(0))
        start = end
    return torch.stack(rows)


_DECODE_BATCH = 16


@lru_cache(maxsize=1)
def _byte_tables() -> tuple[torch.Tensor, torch.Tensor]:
    """Cache only fixed position keys and character prototypes, never event data."""
    codec = _byte_codebook()
    # utf8_vectors at width 2048 holds up to 31 bytes plus an end pointer.
    positions = _byte_positions().conj_physical()
    prototypes = torch.view_as_real(codec.prototypes).flatten(1).T
    return positions, prototypes


@torch.no_grad()
def _decode_byte_batch(rows: torch.Tensor) -> str:
    """Score every position of a bounded block against the complete byte alphabet."""
    if rows.dtype != torch.complex64 or not torch.isfinite(rows).all():
        raise ValueError("expected finite complex64 rows")
    codec = _byte_codebook()
    positions, prototypes = _byte_tables()
    probes = rows[:, None, :] * positions
    # Re(a * conj(b)) = a.real * b.real + a.imag * b.imag. Only the
    # winning symbol is needed, so the positive scale 1 / WIDTH cancels.
    with torch.autocast("cpu", enabled=False):
        scores = torch.view_as_real(probes).flatten(2) @ prototypes
    chunks = []
    for indices in scores.argmax(dim=-1).tolist():
        try:
            end = indices.index(codec.end_id)
        except ValueError as error:
            raise ValueError("missing end of retained text") from error
        word = "".join(codec.alphabet[i] for i in indices[:end])
        chunks.append(word.encode("latin1").decode("utf-8"))
    return "".join(chunks)


def _read_retained_text(material: torch.Tensor, batched: bool = False) -> str:
    """Decode receipt-checked rows once. Never use the journal as the answer."""
    if material.ndim != 2 or material.shape[1] != WIDTH or not len(material):
        raise ValueError("invalid retained material shape")
    if batched and material.device.type == "cpu":
        return "".join(
            _decode_byte_batch(rows) for rows in material.split(_DECODE_BATCH)
        )
    codec = _byte_codebook()
    chunks = []
    for row in material:
        result = codec.decode(row)
        if not result["terminated"]:
            raise ValueError("missing end of retained text")
        chunks.append(result["text"].encode("latin1").decode("utf-8"))
    return "".join(chunks)


class ExperienceDecoder:
    """Read the actual retained material; the journal is never a readback source."""

    def decode(self, recalled: RecalledOccurrence) -> DecodedExperience:
        receipt = recalled.receipt
        if receipt.codec_version not in READABLE_CODECS:
            raise ValueError("incompatible experience representation")
        if (
            content_digest(recalled.material) != receipt.material_members_digest
            or content_digest(recalled.cues) != receipt.cue_members_digest
        ):
            raise ValueError("recalled members disagree with their durable receipt")
        # Only use the batched reduction when the reconstructed event can
        # be checked independently against its original source digest.
        text = _read_retained_text(
            recalled.material,
            receipt.codec_version == CODEC_VERSION
            and receipt.source_digest is not None,
        )
        if receipt.codec_version == LEGACY_CODEC_VERSION:
            experience = Experience.from_wire_text(text)
        else:
            if receipt.provenance is None:
                raise ValueError("missing experience provenance")
            experience = Experience.from_material(
                text, receipt.provenance, receipt.codec_version
            )
        if (
            receipt.source_digest is not None
            and experience.source_digest() != receipt.source_digest
        ):
            raise ValueError("decoded experience disagrees with its source digest")
        if (experience.life_id, experience.event_id, experience.occurred_at) != (
            receipt.life_id,
            receipt.event_id,
            receipt.occurred_at,
        ):
            raise ValueError("recalled material identity disagrees with its receipt")
        return DecodedExperience(receipt, experience, recalled.cues)
