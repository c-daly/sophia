"""Offline codec qualification and guards against testing during live turns."""

from dataclasses import replace
import json

import pytest
import torch
from cliste.codecs.text import SequenceCodebook, read_utf8, utf8_vectors

from sophia.cognition import experience as codec
from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience_store import CorruptExperienceStore
from sophia.ingestion.conversation_delivery import ConversationDeliveryCoordinator
from test_continuing_memory import JournalDouble, coordinator, experience
from test_conversation_recollection import speech
from test_language_decisions import InspectableJournal

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "text",
    [
        "",
        " \t\n\u0000 café 東京 🦉\n",
        "a" * 30 + "🦉" + "b" * 31 + "ø",
        "".join(chr(i) for i in range(128)) + "\u07ff\u0800\uffff\U0010ffff",
        "A repeated observation. " * 80,
    ],
)
def test_released_codec_and_receipt_reader_agree(text):
    rows = utf8_vectors(text, dim=codec.WIDTH)
    assert read_utf8(rows) == text
    assert codec._read_retained_text(rows) == text
    event = experience("offline", text)
    encoded = codec.ExperienceEncoder().encode(event)
    material = read_utf8(codec.vector_rows(encoded.material))
    assert material == event.split_material()[0]
    assert (
        codec.Experience.from_material(material, encoded.verified_provenance()) == event
    )
    assert codec.EncodedExperience.from_bytes(encoded.to_bytes()) == encoded


@pytest.mark.parametrize(
    "result",
    [{"terminated": False, "text": "x"}, {"terminated": True, "text": "\xff"}],
)
def test_reader_requires_a_terminator_and_valid_utf8(monkeypatch, result):
    rows = utf8_vectors("x", dim=codec.WIDTH)
    monkeypatch.setattr(SequenceCodebook, "decode", lambda *_: result)
    with pytest.raises(ValueError):
        codec._read_retained_text(rows)


def test_conversation_decodes_only_recalled_speech_and_never_reencodes_it(monkeypatch):
    memory = ContinuingMemory(JournalDouble(), "test-life")
    service = coordinator(memory)
    intake = ConversationDeliveryCoordinator(service, None)
    reads = []
    decode = service._decoder.decode

    def forbidden(*args, **kwargs):
        pytest.fail("codec round-trip in a live conversation")

    def decode_once(occurrence):
        reads.append(occurrence.receipt.event_id)
        with monkeypatch.context() as scope:
            scope.setattr(SequenceCodebook, "encode", forbidden)
            return decode(occurrence)

    monkeypatch.setattr(codec, "read_utf8", forbidden)
    monkeypatch.setattr(service._decoder, "decode", decode_once)
    first = speech(1, "Bronze ledger rests in Tokay")
    try:
        intake.process_message(first)
        assert not reads
        result = intake.process_message(speech(2, "Bronze ledger"))
        assert reads == [first["event_id"]]
        assert [item["text"] for item in result.recollection["evidence"]] == [
            first["payload"]["text"]
        ]
        reads.clear()
        intake.process_message(speech(3, "Thatch"))
        assert not reads
    finally:
        memory.close()


def test_verifying_a_known_write_still_checks_rows_journal_and_identity(monkeypatch):
    journal = InspectableJournal()
    memory = ContinuingMemory(journal, "test-life")
    service = coordinator(memory)
    event = experience("written")
    try:
        receipt = service.admit(event)
        assert "source_digest" not in receipt.model_dump()
        assert json.loads(receipt.to_bytes())["source_digest"] == event.source_digest()
        monkeypatch.setattr(
            service._decoder, "decode", lambda *_: pytest.fail("self-test")
        )
        service.verify_admission(event, receipt, inspect=journal.inspect_entry)
        with pytest.raises(CorruptExperienceStore):
            service.verify_admission(experience("written", "wrong"), receipt)
        with pytest.raises(CorruptExperienceStore):
            service.verify_admission(event, receipt, inspect=lambda *_: None)
        journal.entries[0] = replace(journal.entries[0], payload=b"{}")
        with pytest.raises(CorruptExperienceStore):
            service.verify_admission(event, receipt, inspect=journal.inspect_entry)
        with pytest.raises(ValueError, match="absent"):
            service.verify_admission(event, receipt.model_copy(update={"sequence": 2}))
    finally:
        memory.close()


def test_valid_but_wrong_decoder_output_and_damaged_rows_are_rejected(monkeypatch):
    memory = ContinuingMemory(JournalDouble(), "test-life")
    service = coordinator(memory)
    try:
        receipt = service.admit(experience("one", "original"))
        occurrence = memory.readback(receipt)
        damaged = replace(occurrence, material=torch.zeros_like(occurrence.material))
        with pytest.raises(ValueError, match="members"):
            service._decoder.decode(damaged)
        wrong = experience("one", "different").split_material()[0]
        monkeypatch.setattr(codec, "_read_retained_text", lambda *_: wrong)
        with pytest.raises(ValueError, match="source digest"):
            service.readback(receipt)
    finally:
        memory.close()


def test_journal_suffix_rejects_a_changed_source_digest():
    journal = JournalDouble()
    memory = ContinuingMemory(journal, "test-life")
    receipt = coordinator(memory).admit(experience("original"))
    memory.close()
    journal.snapshot = None
    changed = receipt.model_copy(update={"source_digest": "0" * 64})
    journal.entries[0] = replace(journal.entries[0], receipt=changed.to_bytes())
    with pytest.raises(ValueError, match="durable receipt"):
        ContinuingMemory(journal, "test-life")
    assert journal.writer is None


@pytest.mark.parametrize("checkpoint", [False, True])
def test_pre_digest_receipt_can_still_be_replayed_and_retried(checkpoint):
    journal = JournalDouble()
    memory = ContinuingMemory(journal, "test-life")
    event = experience("old")
    receipt = coordinator(memory).admit(event)
    memory.close()
    old = receipt.model_copy(update={"source_digest": None})
    journal.entries[0] = replace(journal.entries[0], receipt=old.to_bytes())
    if not checkpoint:
        journal.snapshot = None
    reopened = ContinuingMemory(journal, "test-life")
    service = coordinator(reopened)
    try:
        assert service.admit(event) == old
        assert service.readback(old).experience == event
        service.verify_admission(event, old)
        assert journal.entries[0].receipt == old.to_bytes()
    finally:
        reopened.close()
