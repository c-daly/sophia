"""Choose an answer to an explicit query using Sophia's committed evidence."""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

from logos_events.language import (
    AbstainAct,
    CommunicativeIntent,
    DeferAct,
    Evidence,
    InformAct,
    LanguageDecision,
    RelationIntent,
    first_decision_id,
    user_generation,
    user_observation_id,
)

from sophia.cognition.directed_relation_selection import DirectedRelationSelector
from sophia.cognition.experience import AdmissionReceipt, ExperienceKind, canonical_json
from sophia.cognition.language_decisions import (
    LanguageDecisionPublication,
    LanguageDecisionPublisher,
)
from sophia.cognition.shared_mention_selection import select_shared_mention
from sophia.ingestion.association_delivery import (
    GraphProcessingResult,
    association_query_event_id,
)
from sophia.ingestion.association_store import (
    AssociationDeliveryPlan,
    StoredAssociationPlan,
)

if TYPE_CHECKING:
    from sophia.ingestion.conversation_delivery import ConversationDelivery

logger = logging.getLogger(__name__)


class LanguageSelection:
    """Select only for a verified, explicit originating user intent.

    Graph processing establishes identities. Relation lookup and association
    supply separate evidence. A retained decision is authoritative on retry.
    """

    def __init__(
        self,
        publisher: LanguageDecisionPublisher,
        relations: DirectedRelationSelector,
    ) -> None:
        self._publisher = publisher
        self._relations = relations

    def process(
        self,
        delivery: ConversationDelivery,
        graph: GraphProcessingResult,
        annotation: AdmissionReceipt,
        plan: StoredAssociationPlan | None,
        association_available: bool,
    ) -> LanguageDecisionPublication | None:
        if (
            delivery.source != "hermes"
            or delivery.role != "user"
            or delivery.generation is None
        ):
            return None
        metadata = delivery.payload.get("metadata")
        if not isinstance(metadata, dict) or "language_intent" not in metadata:
            return None

        event_id = user_observation_id(delivery.conversation_id, delivery.request_id)
        if event_id not in delivery.related_event_ids:
            logger.warning("Language intent has no originating user observation")
            return None
        retained = self._publisher.read_occurrence(event_id)
        if retained is None:
            logger.warning("Language intent's originating observation is absent")
            return None
        observed, user_receipt = retained
        if (
            observed.kind != ExperienceKind.OBSERVATION
            or observed.source != "hermes"
            or observed.role != "user"
            or observed.conversation_id != delivery.conversation_id
            or observed.request_id != delivery.request_id
            or user_receipt.sequence > annotation.sequence
            or user_generation(
                observed.conversation_id, observed.request_id, observed.occurred_at
            )
            != delivery.generation
        ):
            logger.warning("Language intent's originating observation disagrees")
            return None

        # The original raw request is the authority for explicit caller input.
        content = observed.content
        payload = content.get("payload") if isinstance(content, dict) else None
        request = payload.get("request") if isinstance(payload, dict) else None
        source_text = payload.get("text") if isinstance(payload, dict) else None
        if (
            not isinstance(source_text, str)
            or delivery.payload.get("raw_text") != source_text
        ):
            logger.warning(
                "Language intent's proposal text differs from the observation"
            )
            return None
        original_metadata = (
            request.get("metadata") if isinstance(request, dict) else None
        )
        if (
            not isinstance(original_metadata, dict)
            or "language_intent" not in original_metadata
        ):
            logger.warning("Language intent is absent from the original user request")
            return None
        try:
            intent = CommunicativeIntent.model_validate_json(
                canonical_json(original_metadata["language_intent"])
            )
            proposed_intent = CommunicativeIntent.model_validate_json(
                canonical_json(metadata["language_intent"])
            )
        except ValueError:
            logger.warning("Language intent is invalid")
            return None
        if proposed_intent != intent:
            logger.warning("Language intent changed during proposal extraction")
            return None

        life_id = annotation.life_id
        decision_id = first_decision_id(
            life_id, delivery.conversation_id, delivery.request_id, delivery.generation
        )
        prior = self._publisher.read_decision(decision_id)
        if prior is not None:
            return self._publisher.publish(prior)

        query = intent.query
        names = (
            (query.anchor_name,)
            if isinstance(query, RelationIntent)
            else query.cue_names
        )
        grounded: list[str] = []
        act: InformAct | AbstainAct | DeferAct
        evidence: tuple[Evidence, ...] = ()
        basis = annotation
        decided_at = annotation.occurred_at
        for name in names:
            if not re.search(
                r"(?<!\w)" + re.escape(name.casefold()) + r"(?!\w)",
                source_text.casefold(),
            ):
                act = DeferAct(
                    reason="A requested mention was absent from the observation."
                )
                break
            matches = {
                mention.node_uuid
                for mention in graph.resolved_mentions
                if mention.name.casefold() == name.casefold()
            }
            if len(matches) != 1:
                act = (
                    AbstainAct(reason="ambiguous_reference")
                    if matches
                    else DeferAct(reason="A requested mention could not be grounded.")
                )
                break
            grounded.append(next(iter(matches)))
        else:
            if len(set(grounded)) != len(grounded):
                act = AbstainAct(reason="ambiguous_reference")
            elif isinstance(query, RelationIntent):
                selected = self._relations.select(
                    anchor_uuid=grounded[0],
                    relation=query.relation,
                    direction=query.direction,
                    conversation_id=delivery.conversation_id,
                    request_id=delivery.request_id,
                    user_generation=delivery.generation,
                    basis=annotation,
                )
                act, evidence, basis, decided_at = (
                    selected.act,
                    selected.evidence,
                    selected.basis,
                    selected.decided_at,
                )
            else:
                if isinstance(plan, AssociationDeliveryPlan):
                    query_record = self._publisher.read_occurrence(
                        association_query_event_id(delivery.event_id)
                    )
                    if query_record is not None:
                        occurrence, query_receipt = query_record
                        if (
                            occurrence.source == "sophia"
                            and occurrence.role == "association_query"
                            and occurrence.request_id == delivery.request_id
                            and occurrence.conversation_id == delivery.conversation_id
                            and occurrence.content
                            == plan.result.model_dump(mode="json")
                        ):
                            basis, decided_at = query_receipt, plan.prepared_at
                        else:
                            plan = None
                    else:
                        plan = None
                selected_mention = select_shared_mention(
                    tuple(grounded),
                    plan,
                    context_valid=association_available,
                    life_id=life_id,
                )
                act, evidence = selected_mention.act, selected_mention.evidence

        decision = LanguageDecision(
            decision_id=decision_id,
            life_id=life_id,
            conversation_id=delivery.conversation_id,
            request_id=delivery.request_id,
            user_event_id=event_id,
            user_generation=delivery.generation,
            based_on_sequence=basis.sequence,
            decided_at=decided_at,
            act=act,
            evidence=evidence,
        )
        publication = self._publisher.publish(decision)
        if publication.status == "unavailable":
            # The inference remains durable; do not hold subsequent proposals.
            logger.warning("Language decision retained with projection unavailable")
        return publication
