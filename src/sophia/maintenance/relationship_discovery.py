"""Resolve grounded user reports without lifting facts between unrelated types."""

from __future__ import annotations

import logging

from sophia.hcg_client.client import HCGClient
from sophia.hcg_client.relationships import Evidence, HierarchyCycle, StaleRelationship
from sophia.hcg_client.report_store import Report, ReportStore
from sophia.ingestion.proposal_processing_store import OwnedTransaction
from sophia.maintenance import changes, placement
from sophia.maintenance.realms import GRAFTABLE_REALMS, is_domain_name

logger = logging.getLogger(__name__)


class RelationshipDiscovery:
    """Process the original proposal once, even when a broker event is lost."""

    def __init__(
        self, hcg: HCGClient, life_id: str, *, owned_transaction: OwnedTransaction
    ) -> None:
        self._hcg = hcg
        self._life = life_id
        self._reports = ReportStore(hcg)
        self._owned_transaction = owned_transaction

    def run(self, nodes: list[str] | None = None) -> int:
        batch = self._reports.pending(self._life, nodes)
        affected = self._process(batch)
        # A denial alone cannot manufacture an edge. An assertion in this
        # batch can make an earlier denial actionable. Recheck just once.
        if affected and any(r.supports and not r.credited for r in batch):
            created = {r.claim for r in batch if r.supports and not r.credited}
            affected += self._process(
                [
                    r
                    for r in self._reports.pending(self._life, nodes)
                    if not r.supports and r.claim in created
                ]
            )
        return affected

    def _process(self, reports: list[Report]) -> int:
        affected = 0
        for report in reports:
            reason = Evidence("direct_report", origin=report.proposal_id)
            evidence = changes.consult(report.claim, reason)
            try:
                affected += self._reports.finish(
                    report,
                    lambda: self._apply(report, evidence),
                    owned_transaction=self._owned_transaction,
                )
            except HierarchyCycle:
                # The failed transaction left no edit. Retain the actual
                # directed report as unresolved evidence.
                self._reports.finish(
                    report,
                    lambda: ("cycle", None),
                    owned_transaction=self._owned_transaction,
                )
            except StaleRelationship:
                logger.info(
                    "Relationship changed during discovery. Recheck on next pass."
                )
        return affected

    def _apply(self, report: Report, evidence: Evidence) -> tuple[str, str | None]:
        claim = report.claim
        links = self._hcg.relationships
        endpoints = {
            key: self._hcg.lock_content_node(key)
            for key in sorted({claim.source, claim.target})
        }
        source, target = endpoints[claim.source], endpoints[claim.target]
        if not source or not target:
            return "missing_endpoint", None
        current = links.read(claim)
        if report.credited and (not current or current["id"] != report.credited):
            return "superseded", None
        if (
            current
            and current.get("withdrawn")
            and (
                not report.supports
                or current.get("revision") != report.withdrawn_revision
            )
        ):
            return "superseded", None

        parked = None
        if claim.relation == "IS_A":
            # Ordinary content can become a type by position. Protect seeded
            # structural roots and reserved names from user-driven grafts.
            name = target.get("name")
            if not is_domain_name(source.get("name")) or not (
                is_domain_name(name)
                or isinstance(name, str)
                and name.strip().lower() in GRAFTABLE_REALMS
            ):
                return "protected", None
            if report.supports and not current:
                direct = self._hcg.get_is_a_edges([claim.source], strict=True)
                for node in self._hcg.get_nodes_batch(
                    list(direct.get(claim.source, {}))
                ):
                    if (
                        node["name"] == source["type"]
                        and node["name"] in GRAFTABLE_REALMS
                    ):
                        parked = placement.parking_edge(self._hcg, claim, node["uuid"])
                        break

        if not report.supports and not current:
            return "missing_claim", None
        result = links.apply(
            claim,
            "assert" if report.supports else "challenge",
            evidence,
            expected=current if current and not current.get("withdrawn") else None,
            replace=parked,
            properties=report.properties,
            life_id=self._life,
        )
        # An existing claim was already credited by ingestion. New claims
        # receive the original observation's vote here, never another for AM.
        if result.changed and not report.credited:
            self._hcg.apply_reports(
                {result.edge: report.supports}, conversation_id=report.conversation
            )
        return "asserted" if report.supports else "challenged", result.edge
