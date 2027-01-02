"""Record the maintenance boundary. Neo4j transaction semantics are tested separately."""

from sophia.hcg_client.relationships import Outcome


class RecordingRelationships:
    def __init__(self, hcg):
        self.hcg = hcg
        self.operations = []

    def read(self, claim):
        for edge in self.hcg.query_edges_from(claim.source):
            if edge["target"] == claim.target and edge["relation"] == claim.relation:
                return {**edge, "source": claim.source}
        return None

    def apply(
        self,
        claim,
        action,
        evidence,
        *,
        properties=None,
        replace=None,
        life_id=None,
        bidirectional=False,
    ):
        assert action == "assert"
        current = self.read(claim)
        if current and not replace:
            return Outcome(current["id"])
        if replace:
            self.hcg.retire(replace)
        self.operations.append((claim, evidence, life_id))
        key = self.hcg.add_edge(
            claim.source,
            claim.target,
            claim.relation,
            properties=properties,
            **({"bidirectional": True} if bidirectional else {}),
        )
        return Outcome(key, True, replace["target"] if replace else None)


class WithRelationships:
    def write_transaction(self, write):
        return write()

    def get_is_a_edges(self, uuids):
        return {
            key: {
                edge["target"]: edge.get("id")
                for edge in self.query_edges_from(key)
                if edge["relation"] == "IS_A"
            }
            for key in uuids
        }

    def retire(self, edge):
        self.edges.remove(edge)
