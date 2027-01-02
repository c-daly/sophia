# Confidence in the HCG

Each HCG node has its own `confidence` between zero and one. On a content
node this estimates confidence in the identification of that referent. On a
relationship node it estimates confidence in the particular directed claim.
On a record of an activity it concerns the activity as recorded. For example,
confidence that an action was attempted says nothing about whether it worked.

Consider “Jupiter is a planet.” Jupiter, the concept planet and the
`IS_A` connecting them are three separate judgments. Confidence in one
doesn't determine either of the others. A source's reliability about a topic
can itself be a fourth claim with its own rating.

Sophia computes the estimates. The HCG retains the evidence totals with the
claim. Original experiences and proposal receipts keep their existing history.
Replaying a receipt, consulting the graph and repeating a response supply no
new evidence.

## Starting estimates

| Basis at creation | Initial confidence |
| --- | ---: |
| Explicit finite estimate supplied by a local writer | Supplied value, including 0 or 1 |
| Observed activity from the executor or media ingestion | 2/3 |
| Emergent type, resolved parent or reused type name | 0.6 |
| Provisional placement at a realm root, proposal, imagination or unknown origin | 0.5 |

These values and the evidence weights below are working assumptions. Their
calibration against later, independently established outcomes remains open.
Hermes's estimate of extraction quality stays in `extraction_confidence`.
It measures a different question from the truth of the extracted claim.

## What changes a score

Sophia accepts an explicit affirmation or denial from a user proposal with
the expected Hermes delivery identity and link to the originating observation.
Both endpoints must be unambiguous resolved mentions in the report. A name
found only in retrieved context cannot contribute. One occurrence can support
each resolved identity once, even when multiple aliases appear.

An affirmation supports the directed relationship. A denial contests that
relationship while still identifying the participants. Opposite readings of
the same claim in one proposal give it no vote. Questions, uncertain or
qualified predicates, assistant output and unmarked extractions give no vote.
The directed answer selector excludes explicitly denied and unasserted
relations from positive answers. It can still use a different supported answer.
It applies no confidence threshold.

Hermes passes this information in the existing edge properties as
`assertion`, with values `affirmed`, `denied` and `unasserted`. The local
parser is conservative. It recognizes direct subject and object clauses
and can leave valid statements containing modifiers, dates or multiple
clauses unasserted. The original utterance remains available. For a rolling
upgrade, deploy the reader in Sophia before enabling the new Hermes output.

An explicit `IS_A` report addresses one child and one parent. An existing
membership can receive evidence immediately even when the subject has
several parents. When no such link exists, Sophia queues the grounded
report in the same transaction as its ingestion receipt. Maintenance can
add the missing link once proposal processing completes. A denial alone
leaves the proposed link absent. When the positive claim becomes available,
the earlier objection can be applied. A challenge preserves the link.
Withdrawing it requires a separate, explicit decision.

Only the original occurrence can change a report tally. A deferred new link
receives that report's vote at the time of the edit. A stored link credited
during ingestion receives none during review. Repeated delivery, a match in
associative memory (AM), an inferred structural conflict and a graph
maintenance record all contribute zero votes. Distinct parents do not
divide a fixed confidence budget.

### Evidence about actions

Measure the utility of a claim for a decision by what actually happened
when an action was taken toward its active goal. Track abstentions and
unknown outcomes separately. For example, a lift can fail because the
mechanism jammed even when the chosen tool fits. A critic can correctly
predict that failure. Its positive grade measures the quality of its
prediction.

To evaluate whether a particular report helped, hold the world and history
fixed and compare the selected action with and without the report. Check
the same intervention on an incidental detail. A choice that changes on
any edit may depend on the familiar situation as a whole. The runtime
currently has no general way to assign an executed action to each fact it
depended upon. It does not automatically increase claim confidence after a
successful action.

### How much a report counts

For an initial estimate `p`, start with two units of prior weight.
For each source, let `s` and `d` count supporting and denying occurrences,
and let `r` be its reliability. Compute the weighted counts as follows.

```text
weight per report from this source = 2r / (1 + s + d)
alpha = 2p       + sum(weight × s)
beta  = 2(1 − p) + sum(weight × d)
confidence = alpha / (alpha + beta)
```

This is a weighted Beta update. An endpoint estimate uses a zero count on
one side, so contrary evidence can still change it. Each source's total
contribution approaches twice its rating. Repetition from one source has
diminishing effect. Distinct, independently attributed sources contribute
separately. Anonymous reports share one group at 0.5 across conversations.
Changing a conversation ID alone cannot create independent corroboration.

| Evidence about Robert calling Lucy | Confidence in that CALL |
| --- | ---: |
| Initial estimate | 0.500 |
| Someone reports the call | 0.600 |
| Sophia repeats it | 0.600 |
| Someone asks about a call to Lucy or Julia | 0.600 |
| Another unattributed affirmation | 0.625 |
| One unattributed denial | 0.545 |
| A second unattributed denial | 0.500 |

### Using a source rating

An application that knows the source of a conversation can tag a local HCG
node or relationship `source_reliability` and set `confidence_source_for`
to the conversation ID. Choose a scope where the attribution is justified.
For example, in a conversation dedicated to a single source and subject,
an application can record the following relationship with the HCG client.

```python
rating_id = hcg.add_edge(
    source_uuid=reporter_id,
    target_uuid=subject_id,
    relation="RELIABLE_FOR",
    properties={
        "tags": ["source_reliability"],
        "confidence_source_for": conversation_id,
        "confidence": 0.8,
    },
)
```

Exactly one eligible local record must match. A proposal cannot assign itself
this role. The rating above weights the first report by 0.8, yielding
1.8 / 2.8 ≈ 0.643 for a previously neutral claim. The source cannot raise its
own rating through that report. Source identity and topic boundaries require
external knowledge. The current delivery envelope identifies a conversation
and a role, so a mixed-speaker conversation should remain unattributed.

## Timing and inspection

The reliable proposal path applies evidence after embedding persistence and
before completion. The graph updates and their receipt commit in one Neo4j
transaction. Separate occurrences lock shared claims in a consistent order.
Prior graph and vector writes have their own receipts and can resume on retry.

At startup Sophia repairs legacy records in the background in batches of 256.
It preserves valid authored estimates and separates recognizable earlier
Hermes extraction scores without inventing old votes. This includes Foundry
seed data carrying the `:Node` label. Standalone `:Plan` demo records and
operational records such as delivery receipts fall outside this scope.

A source rating change takes effect on the next report for an affected
claim, at startup, or in the next periodic maintenance pass.
The default interval is one hour when periodic
maintenance is enabled. Calling `hcg.repair_confidence()` requests a pass
immediately. Removing the reliability tag withdraws that source's weight.

After reports arrive, the public graph properties include `confidence_prior`,
`confidence_alpha`, `confidence_beta`, `confidence_unattributed_for` and
`confidence_unattributed_against`. The graph context sent to Hermes includes
the estimate and leaves out the accounting fields and attribution keys.

The system does not infer that two similar claims are equivalent, that two
different objects are mutually exclusive or that a critic's judgment of one
action settles unrelated facts. Each of those connections would need evidence
about the particular claim.
