"""SHA-256 pinned OBO ontology validation and explicit cone compatibility (ADR-012; XVI-01-CONE-A)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from enter_core.claims.decorators import claim
from enter_core.types.result import Provenance, Result

_PINS_DIR = Path(__file__).resolve().parent / "pins"
_COMPAT_PATH = Path(__file__).resolve().parent / "compat.yaml"


def verify_obo_pin(obo_name: str = "enter_terms.obo") -> tuple[bool, str, str]:
    """Verify the SHA-256 digest of a pinned OBO file."""
    obo_path = _PINS_DIR / obo_name
    sha_path = _PINS_DIR / f"{obo_name}.sha256"
    expected = sha_path.read_text(encoding="utf-8").strip().split()[0]
    actual = hashlib.sha256(obo_path.read_bytes()).hexdigest()
    return actual == expected, actual, expected


def load_pinned_terms(obo_name: str = "enter_terms.obo") -> dict[str, str]:
    """Load term ID -> canonical name after verifying the OBO SHA-256 pin."""
    ok, actual, expected = verify_obo_pin(obo_name)
    if not ok:
        raise RuntimeError(f"OBO pin SHA-256 mismatch for {obo_name}: {actual} != {expected}")
    terms: dict[str, str] = {}
    cur_id: str | None = None
    for line in (_PINS_DIR / obo_name).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s == "[Term]":
            cur_id = None
        elif s.startswith("id: "):
            cur_id = s[4:].strip()
        elif s.startswith("name: ") and cur_id is not None:
            terms[cur_id] = s[6:].strip()
    return terms


def _load_compat_pairs() -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    cur_child: str | None = None
    cur_parent: str | None = None
    for line in _COMPAT_PATH.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("- child:"):
            cur_child = s.split(":", 1)[1].strip().strip('"').strip("'")
            cur_parent = None
        elif s.startswith("parent:"):
            cur_parent = s.split(":", 1)[1].strip().strip('"').strip("'")
        elif s.startswith("compatible:") and "true" in s.lower() and cur_child and cur_parent:
            pairs.add((cur_child, cur_parent))
            pairs.add((cur_parent, cur_child))
    return pairs


@dataclass(frozen=True, slots=True)
class OntologyCompatOut:
    term_a: str
    term_b: str
    name_a: str
    name_b: str
    compatible: bool
    relation: str
    obo_sha256_verified: bool


@claim("ONTOLOGY.VALIDATE")
def check_cone_compatibility(term_a: str, term_b: str) -> Result[OntologyCompatOut]:
    """Validate two ontology term IDs against pinned OBO and check explicit compatibility table."""
    terms = load_pinned_terms()
    if term_a not in terms:
        raise ValueError(f"Unknown or unpinned ontology term: {term_a!r}")
    if term_b not in terms:
        raise ValueError(f"Unknown or unpinned ontology term: {term_b!r}")
    pairs = _load_compat_pairs()
    if term_a == term_b:
        compat = True
        rel = "IDENTICAL"
    elif (term_a, term_b) in pairs:
        compat = True
        rel = "PINNED_COMPAT_TABLE"
    else:
        compat = False
        rel = "INCOMPATIBLE"

    entry = check_cone_compatibility.__enter_claim__  # type: ignore[attr-defined]
    return Result(
        value=OntologyCompatOut(
            term_a=term_a,
            term_b=term_b,
            name_a=terms[term_a],
            name_b=terms[term_b],
            compatible=compat,
            relation=rel,
            obo_sha256_verified=True,
        ),
        flags=(),
        provenance=Provenance(
            claim_id=entry.id,
            function="enter_core.ontology.validate.check_cone_compatibility",
            params={"term_a": term_a, "term_b": term_b},
            rubric=entry.to_rubric(),
        ),
        schema="enter_core/ontology_compat@1",
    )
