"""CORE-04: Evidence dependence graph and replication contracts (ESI-004, ESI-005, ESI-017)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ReplicationKind(str, Enum):
    """Explicit classification of dependence between evidence records (CORE-04)."""

    INDEPENDENT_REPLICATION = "independent"
    PARTIAL_SAMPLE_OVERLAP = "partial_overlap"
    SHARED_OUTCOME_GWAS = "shared_outcome"
    SHARED_EXPOSURE_COHORT = "shared_exposure"
    CROSS_TISSUE_CONSISTENCY = "cross_tissue"
    CROSS_PLATFORM_CONSISTENCY = "cross_platform"
    INTERNAL_SENSITIVITY = "sensitivity"
    TECHNICAL_REPLICATION = "technical"
    UNKNOWN_DEPENDENCE = "unknown"


@dataclass(frozen=True, slots=True)
class EvidenceNode:
    """A single analytical evidence node in an EvidenceGraph."""

    node_id: str
    analysis_type: str
    outcome_cohort: str
    exposure_cohort: str
    tissue_or_modality: str = "UNSPECIFIED"
    constituent_cohorts: tuple[str, ...] = ()
    status: str = "VALID"  # VALID, SOURCE_UNAVAILABLE, NOT_RUN, FAILED

    def all_cohorts(self) -> frozenset[str]:
        base = {self.outcome_cohort, self.exposure_cohort}
        base.update(self.constituent_cohorts)
        return frozenset(c for c in base if c and c != "UNSPECIFIED")


@dataclass(frozen=True, slots=True)
class EvidenceEdge:
    """Explicit dependence edge between two EvidenceNodes."""

    source_id: str
    target_id: str
    kind: ReplicationKind
    shared_cohorts: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ReplicationSummary:
    """Graph-derived replication accounting; never allows PP.H4 to inflate replication counts."""

    total_valid_nodes: int
    n_independent_outcome_cohorts: int
    n_independent_exposure_cohorts: int
    n_independent_replications: int
    n_cross_tissue_consistent: int
    n_overlapping_confirmations: int
    n_source_unavailable: int
    edges: tuple[EvidenceEdge, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_valid_nodes": self.total_valid_nodes,
            "n_independent_outcome_cohorts": self.n_independent_outcome_cohorts,
            "n_independent_exposure_cohorts": self.n_independent_exposure_cohorts,
            "n_independent_replications": self.n_independent_replications,
            "n_cross_tissue_consistent": self.n_cross_tissue_consistent,
            "n_overlapping_confirmations": self.n_overlapping_confirmations,
            "n_source_unavailable": self.n_source_unavailable,
            "edges": [
                {
                    "source_id": e.source_id,
                    "target_id": e.target_id,
                    "kind": e.kind.value,
                    "shared_cohorts": list(e.shared_cohorts),
                }
                for e in self.edges
            ],
        }


@dataclass
class EvidenceGraph:
    """Records shared information sources and computes true independent replication counts (CORE-04)."""

    nodes: list[EvidenceNode] = field(default_factory=list)

    def add_node(self, node: EvidenceNode) -> None:
        if any(n.node_id == node.node_id for n in self.nodes):
            raise ValueError(f"Duplicate EvidenceNode id: {node.node_id!r}")
        self.nodes.append(node)

    def classify_pair(self, a: EvidenceNode, b: EvidenceNode) -> EvidenceEdge:
        shared_all = tuple(sorted(a.all_cohorts() & b.all_cohorts()))
        if a.outcome_cohort == b.outcome_cohort:
            if a.tissue_or_modality != b.tissue_or_modality:
                return EvidenceEdge(a.node_id, b.node_id, ReplicationKind.CROSS_TISSUE_CONSISTENCY, shared_all)
            return EvidenceEdge(a.node_id, b.node_id, ReplicationKind.SHARED_OUTCOME_GWAS, shared_all)
        if a.exposure_cohort == b.exposure_cohort and a.exposure_cohort != "UNSPECIFIED":
            return EvidenceEdge(a.node_id, b.node_id, ReplicationKind.SHARED_EXPOSURE_COHORT, shared_all)
        if shared_all:
            return EvidenceEdge(a.node_id, b.node_id, ReplicationKind.PARTIAL_SAMPLE_OVERLAP, shared_all)
        return EvidenceEdge(a.node_id, b.node_id, ReplicationKind.INDEPENDENT_REPLICATION, ())

    def summarize_replication(self, *, primary_node_id: str | None = None) -> ReplicationSummary:
        """Compute independent replication counts strictly from cohort independence (ESI-004, ESI-005)."""
        valid = [n for n in self.nodes if n.status == "VALID"]
        unavail = sum(1 for n in self.nodes if n.status in {"SOURCE_UNAVAILABLE", "NOT_RUN"})
        if not valid:
            return ReplicationSummary(0, 0, 0, 0, 0, 0, unavail, ())

        primary = next((n for n in valid if n.node_id == primary_node_id), valid[0])
        edges: list[EvidenceEdge] = []
        n_indep = 0
        n_cross_tissue = 0
        n_overlap = 0

        for other in valid:
            if other.node_id == primary.node_id:
                continue
            edge = self.classify_pair(primary, other)
            edges.append(edge)
            if edge.kind is ReplicationKind.INDEPENDENT_REPLICATION:
                n_indep += 1
            elif edge.kind is ReplicationKind.CROSS_TISSUE_CONSISTENCY:
                n_cross_tissue += 1
            elif edge.kind in {
                ReplicationKind.PARTIAL_SAMPLE_OVERLAP,
                ReplicationKind.SHARED_OUTCOME_GWAS,
                ReplicationKind.SHARED_EXPOSURE_COHORT,
            }:
                n_overlap += 1

        # Greedy independent outcome cohort clusters (no constituent overlap)
        indep_outcome_sets: list[frozenset[str]] = []
        for n in valid:
            oc = frozenset({n.outcome_cohort} | set(n.constituent_cohorts))
            if not any(oc & existing for existing in indep_outcome_sets):
                indep_outcome_sets.append(oc)

        indep_exp = len({n.exposure_cohort for n in valid if n.exposure_cohort != "UNSPECIFIED"})

        return ReplicationSummary(
            total_valid_nodes=len(valid),
            n_independent_outcome_cohorts=len(indep_outcome_sets),
            n_independent_exposure_cohorts=indep_exp,
            n_independent_replications=n_indep,
            n_cross_tissue_consistent=n_cross_tissue,
            n_overlapping_confirmations=n_overlap,
            n_source_unavailable=unavail,
            edges=tuple(edges),
        )
