# Sophia's Cliste dependency

Sophia uses the installed `cliste-core` and `cliste-codecs` libraries behind its
internal cognition interface. Cliste uses PyTorch and NumPy for vector and memory
operations. The ordinary installation and CI use the locked CPU tensor wheels.
The optional `ml` group adds CPU Torchvision for model-backed development tests;
the `otel` extra enables the SDK and OTLP exporter.

```bash
poetry env use python3.12
poetry check --lock --strict
poetry install --sync -E otel
poetry run python -m pip check
poetry run python -c 'from sophia.cognition.learner import Learner; from cliste.core import Memory; assert Learner is Memory'
```

## Reviewing graph changes

Hermes encodes each learned type's name. Sophia stores the resulting embedding
in the same Milvus content index as ordinary nodes. The graph UUID is the storage
key. For example, the vector for `planet` stays the same when a new planet
joins the group. The `IS_A` edges record which nodes belong to that group.
These are graph search embeddings. AM continues to encode its own states.

Type emergence fills missing name embeddings during normal maintenance.
If Hermes or Milvus is unavailable, the type and its memberships survive
and a later scan can fill the gap. Existing content vectors are preserved
when a node acquires members. The seeded structural and reserved nodes
need no vectors. No migration of old member averages is required.

Type rollup reconciles explicit membership reports by default. A claim
that a tusk is part of a narwhal leaves the type of each endpoint alone.
Setting
`SOPHIA_MAINTENANCE_ROLLUP_SIM_THRESHOLD` to a value from 0 to 1 also
enables proposals from the names of ungrouped types directly under
`entity`. Choose a threshold for the configured encoder. A threshold
calibrated on member averages has a different meaning for name embeddings.
Unset it to keep only explicit rollup. The former
`SOPHIA_MAINTENANCE_TYPE_MATCH_THRESHOLD` no longer selects a parent.

### Scheduling and AM review

During startup, jobs that need the shared graph client can be deferred
until it is ready. Other jobs continue to run. A deferred job keeps its
identity, priority and remaining attempts in Redis across a restart.
Inspect the `deferred` maintenance event and the
`sophia:maintenance:queue:<priority>:deferred` lists. Once the graph
client is ready, the scheduler consumes those jobs before new work of
the same priority. A handler failure still counts toward its retry limit.

Sophia treats each directed relationship as a claim. For example,
a sedan can be both a car and a machine. A change to either claim leaves
the other available. `GET /hcg/types` lists the names in `parents`. The
legacy `parent` value is present only for a single direct parent and null
otherwise. A lookup that requires one answer can abstain while both
memberships remain valid. A node's base `type` stays unchanged.

Relationship discovery handles completed reports after proposal processing.
Periodic discovery and rollup also revisit outstanding work. Type
correction can flag a membership for review when structural evidence
makes it worth reconsidering. The presence of a shared parent is
insufficient to remove either membership. Refining a provisional
`root_fallback` can retire that specific link when it has no direct
support. An explicitly named root survives refinement.

When AM is available, Sophia uses either endpoint to recall earlier
occurrences. It checks the direction, original utterance, proposal, graph
result and resolved endpoints before attaching evidence references. AM
can return related material freely. These references let a later review
inspect the evidence without recounting it. See
[Confidence in the HCG](HCG_CONFIDENCE.md).

An assertion, challenge or withdrawal and its `SophiaRelationshipChange`
record commit in the same Neo4j transaction. A withdrawal preserves the
relationship node, its endpoints and attached evidence. The
`WithdrawnRelationship` label excludes it from current traversal. A
fresh assertion can restore the original identity. A report that predates
a withdrawal cannot reverse the withdrawal on replay.

AM receives the named participants and the operation from the committed
snapshot. Database identities stay in provenance. The change enters the
continuing journal outside chat history, with a stable event identity for
retries. A separate delivery pass at startup and every 30 seconds retries
unacknowledged events for that life, including edits made while AM was
unavailable. Unknown participant meanings keep their events pending.
The `sophia.memory.review_changes` span measures review and recurring
groups. Repeating a review cannot repeat the structural edit or supply
another observation about the world.

All readers of the same database must understand withdrawn relationships.
Deploy the updated Foundry HCG readers before enabling these writers on a
shared graph. An older reader can still traverse a retired edge because
the connectors are deliberately preserved.

## Action critic

The planner imports `cliste.core.credit` from the released core wheel. The
GitHub tag is `v0.3.02`. Python normalizes this version to `0.3.2`, which
appears in both filenames and package metadata. The codec wheel requires
exactly that core version. Check both packages from the locked installation.

```bash
poetry run python -c 'from importlib.metadata import version; from cliste.core.credit import Critic; assert version("cliste-core") == version("cliste-codecs") == "0.3.2"'
```

## Manual contextual reliability report

Run the [report](../src/sophia/cognition/reliability_report.py) from this
repository with Sophia's Neo4j connection settings. Supply the memory life
and database to inspect.

```bash
poetry run python -m sophia.cognition.reliability_report --life-id sophia --database neo4j
```

Forecasts run only on request. The report reads committed `action_feedback`
in journal order through a fixed upper sequence. It prints aggregate JSON
for actions and pursued prerequisites separately. It writes nothing to the
journal and does not replay the planner or run a learner. Conversations,
demonstrations without judgments and graph maintenance supply no reviews.

### Inspecting decisions in Apollo

Open **Forecasts** in Apollo and choose **Run report**. The authenticated
`GET /diagnostics/cognition/forecasts` endpoint accepts an optional
`life_id`, `start_sequence` and `end_sequence`. Bounds include both
endpoints and refer to review receipts. Earlier observations remain
available as evidence for those decisions. The response gives the life,
journal high watermark, pending count in the interval and up to 5,000
reviews with prediction, support, outcome and comparison directions.
Larger selections return HTTP 422 so a smaller interval can be chosen.
The CLI streams the same scoring logic over a full life without this
display limit. The viewer returns no underlying facts or execution IDs.

### How replay avoids hindsight

[JudgmentHistory](../src/sophia/cognition/goal_evaluation.py) retains the
last matching feedback sequence and the number of matches from the critic's
existing recall. Both are zero when there were no matches. The plan carries
this `decision.feedback_ref` into the eventual review. The reference stays
in provenance, outside encoded facts and cues. Ranking and dispatch continue
to use the same actor credit and critic reply.

The report groups reviews by exact starting facts, desired state and choice.
For each judgment it uses only the matching history through the saved
sequence. If two decisions precede either result, neither gets to learn
from the other. The current result joins the history after prediction.
The report also reconstructs the sign of actor credit from all replies in
that prefix. Zero is uncommitted.

The [estimator](../src/sophia/cognition/reliability.py) predicts goal
attainment given the critic's reply. Repeated negative advice can predict
success. Version 1 weights the latest resolved match by 1, the preceding
match by 1/2, then 1/3 and so on. It adds one positive and one negative
example for smoothing. Oracle grades, incomplete observations and explicitly
unresolved trials supply no outcome evidence. Eligible older observations
can inform later decisions even if their own forecasts are unavailable.

### Reading the counts

- `replayed` counts estimates reconstructed from decision-time references.
  `recorded` counts historical `decision.shadow` snapshots read as stored.
- `without_shadow` counts older reviews with neither a snapshot nor a
  reference. `history_mismatch` counts inconsistent references, including
  a different number of matching reviews at the saved sequence. Both are
  excluded from scoring. `oracle` counts teacher reviews separately.
- Each recorded or replayed estimate contributes to exactly one of
  `unresolved`, `abstained` (no matching signal or a tie), `correct` or
  `wrong`. `pending_rows` counts journal rows awaiting a committed receipt.
- Comparisons use only joint predictions. Read `shadow_only_correct` and
  `other_only_correct` alongside `paired` and the two agreement counts.
  Baselines are the critic, actor credit sign and simple majorities over
  the whole context and over matching signals.

Only followed choices can produce these observations. Rejected options
have no measured outcome. Use a separate test life for simulated traffic.
[Sophia #282](https://github.com/c-daly/sophia/issues/282) tracks calibration
and evidence review before any decision policy changes.

## Container installation

The GPU-capable ML deployment has its own dependency lock in `deployment/ml`.
It resolves Sophia's package and the same Cliste and Foundry releases with CUDA
Torch and Torchvision. Build that image with `SOPHIA_INSTALL_ML=1` or use a
separate Poetry environment from `deployment/ml`. Pull request builds qualify
the ordinary container. The ML container qualification is available through
manual workflow dispatch.

The normal installation downloads the public [Cliste core and codecs 0.3.2 wheels](https://github.com/c-daly/cliste-poibli/releases/tag/v0.3.02)
and resolves [Foundry v0.7.08](https://github.com/c-daly/logos/releases/tag/v0.7.08)
from its Git release tag. Poetry's lock records both wheel checksums and the
resolved Foundry source commit (`85812f6d6`). The Docker base pins the
corresponding image digest. The shared CI and publishing workflows have their
own Foundry pin at `5ec785a47` (v0.7.5).
An optional historical checkpoint can be supplied through
`SOPHIA_COMPATIBILITY_HISTORY` for the previous-history compatibility check.

The development Neo4j service and the generated Sophia test stack default
to ports 7474 and 7687. To run an isolated test stack alongside the
development service, set `SOPHIA_TEST_NEO4J_HTTP_PORT` and
`SOPHIA_TEST_NEO4J_BOLT_PORT` to unused host ports before starting Compose.
Set `SOPHIA_TEST_REDIS_PORT` to an unused port as well when Redis is running
locally. The test runners discover the published Compose mappings.

The adapter uses the existing `Memory`, `byte_equal`, `content_digest`,
`utf8_vectors`, `SequenceCodebook` and `read_utf8` implementations. When HCG storage is available,
Sophia restores one continuing experiential memory before starting its proposal
worker. The life belongs to the Sophia deployment and its Neo4j database.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `SOPHIA_MEMORY_LIFE_ID` | `sophia` | Stable identity of the continuing memory in the configured database |
| `SOPHIA_MEMORY_CHECKPOINT_INTERVAL` | `64` | Completed experiences between periodic snapshots |

Neo4j stores the permanent experience journal, exact encoded constituents,
admission receipts and Cliste checkpoints. A single renewable writer lease
protects the life from concurrent owners. A retry of an identical event returns
its existing receipt and a conflicting payload for that event is rejected.
On restart, the owner restores a checkpoint and replays the ordered remaining
journal. It validates reconstructed identities and experience times against the
durable receipts before serving requests. A graceful shutdown saves any changes
since the last checkpoint and releases the writer lease.

Lease renewal continues independently during long history restores and other
memory operations. The `/health` response includes the `experiential_memory`
dependency so a failed restore or unavailable writer is visible to operators.

### Checkpoint rotation and recovery

Sophia writes a full Associative Memory snapshot in batches of at most 16
chunks of 256 KiB each. Each batch commits separately. Sophia reads the staged
bytes back in order, checks their length and SHA-256 digest, and publishes the
manifest and both recovery pointers in one small transaction. Each step
checks the writer lease, claim generation, journal watermarks and checkpoint
pointers. Restore reads the same bounded pages under the life lock.

An interrupted save leaves the last published checkpoint usable. After
publication, the previous verified snapshot remains available as a fallback.
Sophia verifies older copies before retiring them and deletes at most 16 chunks
per transaction. The next save clears any unfinished staging or retirement.
Quarantined copies, the permanent journal and admission receipts are retained.

Allow disk space for the staged copy alongside both retained copies, the
journal, transaction logs and any quarantined data. Sophia still holds the full
serialized snapshot in memory. Saves remain synchronous and their duration
grows with the amount of data. Changing the interval affects save frequency
and the length of journal replay after a restart.

### Codec checks

Fresh admissions encode the source once and keep the split provenance on
the immutable encoder result. New private receipts also include a SHA-256
digest of the canonical source event. Checking a known write verifies the
retained members and receipt directly. Reading a remembered experience
decodes actual retained rows once and checks the reconstructed event against
the digest. The digest cannot supply missing content. Existing receipts
remain readable with their original member and identity checks. No existing
receipt is rewritten to add a source digest.

For current CPU receipts with a source digest, Sophia scores up to 16 rows
together with PyTorch. At width 2,048 each row holds up to 31 UTF-8 bytes
and an end symbol. Only fixed position keys and character prototypes are
reused. A full block of complex probes occupies 8 MiB per active reader.
Each row still needs its own end symbol and valid UTF-8, and the reconstructed
event must match the source digest. The stored representation is unchanged.

Older receipts and other devices use the public row decoder. Both paths use
the byte alphabet, seed and position keys of the locked Cliste codecs 0.3.2
representation. Review those parameters and the row capacity when changing
the wheel. Journal recovery and validation of imported or replaced
records retain the strict reader. Restoring after a failed write can still
require that integrity check on the next request.

The [CI workflow](../.github/workflows/ci.yml) runs the cognition suite on
pull requests, pushes to main and develop, and nightly at 03:00 UTC. Its
[codec tests](../tests/unit/cognition/test_experience_codec.py) exercise
the full encode, decode and re-encode comparison on synthetic data, including
Unicode boundaries and malformed readings. A conversation regression forbids
round-trip checks during ordinary turns and checks the recalled quotation.
No timer or diagnostic worker runs inside Sophia. Run the checks locally with
`poetry run pytest tests/unit/cognition/test_experience_codec.py`.

## Conversation evidence

### Recall from speech

When Sophia admits an utterance, AM looks for related earlier experiences.
For a user message from Hermes, Sophia can pass along up to three excerpts
from the same conversation, in the order returned by AM. Each excerpt
identifies the original speaker, time and any truncation at 1,024 characters.
Earlier replies can be recalled too. A quote records what was said and may
be mistaken or superseded.

Sophia publishes this result during intake, independently of graph work.
Hermes can use it on a later request. A completed search without quotes
replaces the earlier result. The Redis entry expires, while the original
utterances remain in the journal. The provider record links the cue and
quoted experiences for inspection. A later recollection cannot explain a
reply that was already sent.

### Recognition before graph writes

The graph worker has a proposal receipt before it starts resolving mentions.
Sophia coordinates graph retrieval and optional recall. For each named
mention with an embedding she requests up to five content candidates from
Milvus and keeps those with squared L2 distance below 0.5. One HCG read
supplies the current names, types and binding references for those candidates.

Sophia asks AM only when multiple stored candidates match a mention and
another mention identifies one node outside that set. Without both, the
worker records `not_needed` and skips cue construction and history search.
This gate applies only to recognition. Speech recall and the later grounded
query are independent.

When needed, the transient question combines the candidates' encoded
names and types with literal regions of the proposed names. The question
uses at most 32 distinct cue rows. Graph identifiers stay in Sophia. Cliste
does not query the graph and the graph client does not call Cliste. The
question leaves the original proposal, its cues and the journal sequence
unchanged. Recall stops at the proposal's admission, even when later turns
arrive while the graph worker is catching up.

Sophia checks up to eight earlier results from the same conversation.
It excludes the current request and occurrences dated after the proposal.
An earlier utterance can explain what was said. Only a complete grounded
annotation from a Hermes proposal with a user origin can establish which
nodes occurred together. The recorded references and encoded meanings of
those nodes must still match the live candidates.

| Evidence | Decision |
| --- | --- |
| One candidate matches the trimmed name exactly | Reuse that node. |
| Multiple candidates match and exactly one occurred with another unambiguous item in this proposal | Reuse the supported node if the readback was complete. |
| Unresolved same-name candidates tied at the nearest distance | Leave the mention and its name-only edges unresolved. |
| Other competing or missing support for same-name candidates | Allocate a separate node and record the ambiguity. |
| Only differently named neighbors, even at zero distance | Keep the mention separate and record a possible alias. |
| One nearby pending node has the same name | Reuse that pending node before its vector is indexed. |
| Several nearby pending nodes have the same name | Keep a separate identity and record all compatible pending candidates. |

An edge names its endpoints. If the proposal resolves one name to multiple
identities, edges using that name stay unresolved. Multiple mentions that
all resolve to the same identity still supply a usable endpoint.

For example, a close match between `night two` and `night three` cannot
redirect a ringing event to the night recorded as silent. The same rule
can also split genuine aliases. Recognition does not consolidate them,
repair old edges or decide type membership.

The durable `recognition` step retains the evidence and proposed decisions
before graph mutation. Its inspection links identify recalled observations
and encounters. Inspect `node:<index>` for the selected and nearest
identities. Follow `recognition_support` to see which earlier encounters
actually informed the selection.
Retries reuse the saved plan. A standalone processor without a memory reader
can still resolve a single compatible candidate. The ordinary delivery worker
keeps its writer ownership and retry checks if memory or graph access fails.
The grounded recall below runs after graph processing and serves a separate
purpose of supplying conversation context.

### Recall from graph annotations

Sophia consults Associative Memory (AM) for earlier occurrences sharing
the complete set of grounded graph cues. Only earlier graph annotations
from another request in the same conversation can support a shared mention.
One distinct additional member returns `accepted`. Several return `multiple`,
with an attributed contribution for each distinct member. Each contribution
keeps the earliest supporting occurrence. Repetition gives no member
priority. An incomplete or stale binding can still withhold the result.

For example, separate mentions of A with B and A with C support both pairs
when A is recalled. They supply no evidence that B and C occurred together.
The explicit shared-mention language intent preserves each pair's support
and defers when the claims exceed the language contract. Ordinary chat
receives the available evidence through the asynchronous context path.

For a multiple result, open the query's `selected_contribution` inspection
links. Each links to one earlier source with its text, role and time.
Its `selected_member` links identify exactly which extras that source
supplied. The first 32 groups are available independently of the capped
candidate list. Partial views set `evidence_truncated` and give the reason.
The original query readback retains the full groups.

For chat with `metadata.sophia_voice=true`, Sophia can include state
explicitly made available for that conversation. The optional
`current_state.properties.reply_state` object contains a matching
`conversation_id` and a nonempty `content` object. The verified delivery
origin identifies the conversation. Conflicting copies are rejected.
Sophia samples the state during
proposal processing and records the time as `as_of`. A replay uses that
sample. Absent state leaves the reply unconstrained by this channel.
This interface supplies no automatic inference of feelings or goals.
