"""Machine-readable claims register v2 loader, canonical JSON compiler, evidence collector, and table generator.

Implements ADR-004, ADR-017, EC-029, EC-032, and EC-077 through EC-082:
- Separates method origin, implementation verification, statistical calibration, and release maturity.
- Compiles register.yaml -> canonical register.json so runtime loading uses stdlib json identically
  regardless of whether PyYAML is installed (EC-032).
- Provides collect_evidence() verifying that linked test files and symbols actually exist on disk (EC-029).
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from enter_core.types.result import DocumentaryRubric


class ClaimStatus(str, Enum):
    VALIDATED = "VALIDATED"
    ESTABLISHED_METHOD = "ESTABLISHED_METHOD"
    CONDITIONAL = "CONDITIONAL"
    ALGORITHMIC_GUARD = "ALGORITHMIC_GUARD"
    EXPERIMENTAL = "EXPERIMENTAL"
    DEFERRED = "DEFERRED"


class MethodOrigin(str, Enum):
    ESTABLISHED_REFERENCE_METHOD = "ESTABLISHED_REFERENCE_METHOD"
    ORIGINAL_METHOD = "ORIGINAL_METHOD"
    ADAPTED_REFERENCE_METHOD = "ADAPTED_REFERENCE_METHOD"
    DESCRIPTIVE_DIAGNOSTIC = "DESCRIPTIVE_DIAGNOSTIC"
    ALGORITHMIC_GUARD = "ALGORITHMIC_GUARD"


class VerificationLevel(str, Enum):
    NOT_TESTED = "NOT_TESTED"
    UNIT_TESTED = "UNIT_TESTED"
    PROPERTY_TESTED = "PROPERTY_TESTED"
    NUMERICALLY_VERIFIED = "NUMERICALLY_VERIFIED"
    REFERENCE_EQUIVALENT = "REFERENCE_EQUIVALENT"


class CalibrationStatus(str, Enum):
    NOT_APPLICABLE = "NOT_APPLICABLE"
    NOT_EVALUATED = "NOT_EVALUATED"
    PARTIALLY_EVALUATED = "PARTIALLY_EVALUATED"
    CALIBRATED_WITHIN_SCOPE = "CALIBRATED_WITHIN_SCOPE"
    CALIBRATION_FAILED = "CALIBRATION_FAILED"


class ReleaseMaturity(str, Enum):
    EXPERIMENTAL = "EXPERIMENTAL"
    PREVIEW = "PREVIEW"
    STABLE = "STABLE"
    DEPRECATED = "DEPRECATED"
    DEFERRED = "DEFERRED"


@dataclass(frozen=True, slots=True)
class ClaimEntry:
    id: str
    function: str
    status: ClaimStatus
    scope: str
    non_transfer: str
    evidence: dict[str, list[str]]
    citations: tuple[str, ...]
    owners: tuple[str, ...]
    proof_sha256: str | None = None
    method_origin: MethodOrigin = MethodOrigin.ADAPTED_REFERENCE_METHOD
    verification_level: VerificationLevel = VerificationLevel.UNIT_TESTED
    calibration_status: CalibrationStatus = CalibrationStatus.NOT_EVALUATED
    release_maturity: ReleaseMaturity = ReleaseMaturity.STABLE

    def to_rubric(self) -> DocumentaryRubric:
        return DocumentaryRubric(
            method_id=self.id,
            scope_code=self.status.value,
            scope_statement=self.scope,
            non_transfer_statement=self.non_transfer,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "function": self.function,
            "status": self.status.value,
            "scope": self.scope,
            "non_transfer": self.non_transfer,
            "evidence": {k: list(v) for k, v in sorted(self.evidence.items())},
            "citations": list(self.citations),
            "owners": list(self.owners),
            "proof_sha256": self.proof_sha256,
            "method_origin": self.method_origin.value,
            "verification_level": self.verification_level.value,
            "calibration_status": self.calibration_status.value,
            "release_maturity": self.release_maturity.value,
        }


def _infer_axes(status: ClaimStatus, evidence: dict[str, list[str]]) -> tuple[MethodOrigin, VerificationLevel, CalibrationStatus, ReleaseMaturity]:
    if status is ClaimStatus.EXPERIMENTAL:
        return MethodOrigin.ORIGINAL_METHOD, VerificationLevel.UNIT_TESTED, CalibrationStatus.NOT_EVALUATED, ReleaseMaturity.EXPERIMENTAL
    if status is ClaimStatus.ALGORITHMIC_GUARD:
        return MethodOrigin.ALGORITHMIC_GUARD, VerificationLevel.UNIT_TESTED, CalibrationStatus.NOT_APPLICABLE, ReleaseMaturity.STABLE
    if status is ClaimStatus.DEFERRED:
        return MethodOrigin.ORIGINAL_METHOD, VerificationLevel.NOT_TESTED, CalibrationStatus.NOT_EVALUATED, ReleaseMaturity.DEFERRED
    if status is ClaimStatus.ESTABLISHED_METHOD:
        origin = MethodOrigin.ESTABLISHED_REFERENCE_METHOD
    else:
        origin = MethodOrigin.ADAPTED_REFERENCE_METHOD
    has_ref = bool(evidence.get("reference"))
    has_prop = bool(evidence.get("property"))
    if has_ref:
        vlevel = VerificationLevel.REFERENCE_EQUIVALENT
    elif has_prop:
        vlevel = VerificationLevel.PROPERTY_TESTED
    elif any(evidence.values()):
        vlevel = VerificationLevel.UNIT_TESTED
    else:
        vlevel = VerificationLevel.NOT_TESTED
    cal = CalibrationStatus.PARTIALLY_EVALUATED if evidence.get("calibration") else CalibrationStatus.NOT_EVALUATED
    return origin, vlevel, cal, ReleaseMaturity.STABLE


def _parse_register_yaml(path: Path) -> list[dict[str, Any]]:
    """Parse register.yaml using PyYAML if installed, or a minimal stdlib parser for zero-extra installs."""
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]

        data = yaml.safe_load(text)
        if not isinstance(data, list):
            raise ValueError("claims/register.yaml must contain a top-level YAML list.")
        return data
    except ImportError:
        return _minimal_yaml_list_parser(text)


def _minimal_yaml_list_parser(text: str) -> list[dict[str, Any]]:
    """Minimal deterministic YAML parser for register.yaml when pyyaml is not installed."""
    entries: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    in_evidence = False
    ev_key: str | None = None

    def _clean(val: str) -> str:
        val = val.strip()
        if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
            return val[1:-1]
        return val

    def _parse_inline_list(val: str) -> list[str]:
        inner = val.strip()[1:-1].strip()
        if not inner:
            return []
        return [_clean(x) for x in inner.split(",")]

    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if raw.startswith("- "):
            if cur is not None:
                entries.append(cur)
            cur = {"evidence": {}, "citations": [], "owners": []}
            in_evidence = False
            ev_key = None
            k, _, v = raw[2:].partition(":")
            cur[k.strip()] = _clean(v)
        elif cur is not None:
            if indent == 2:
                in_evidence = False
                ev_key = None
                k, _, v = stripped.partition(":")
                k = k.strip()
                v = v.strip()
                if k == "evidence":
                    if v == "{}":
                        cur["evidence"] = {}
                    else:
                        in_evidence = True
                elif v.startswith("[") and v.endswith("]"):
                    cur[k] = _parse_inline_list(v)
                else:
                    cur[k] = _clean(v)
            elif in_evidence and indent == 4 and not stripped.startswith("- "):
                k, _, v = stripped.partition(":")
                ev_key = k.strip()
                cur["evidence"][ev_key] = _parse_inline_list(v) if v.strip().startswith("[") else []
            elif in_evidence and ev_key is not None and stripped.startswith("- "):
                cur["evidence"][ev_key].append(_clean(stripped[2:]))
    if cur is not None:
        entries.append(cur)
    return entries


def compile_register_json(yaml_path: Path | None = None, json_path: Path | None = None) -> Path:
    """Compile register.yaml into canonical register.json for dependency-free runtime loading (EC-032)."""
    base = Path(__file__).resolve().parent
    yp = yaml_path or (base / "register.yaml")
    jp = json_path or (base / "register.json")
    raw_items = _parse_register_yaml(yp)
    jp.write_text(json.dumps(raw_items, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return jp


class ClaimsRegistry:
    """In-memory index of claims loaded canonically from register.json (falling back to register.yaml)."""

    def __init__(self, path: Path | None = None) -> None:
        base = Path(__file__).resolve().parent
        if path is not None:
            self.path = path
        elif (base / "register.json").exists():
            self.path = base / "register.json"
        else:
            self.path = base / "register.yaml"
        self._entries: dict[str, ClaimEntry] = {}
        self._load()

    def _load(self) -> None:
        if self.path.suffix == ".json":
            raw_items = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            raw_items = _parse_register_yaml(self.path)
        for item in raw_items:
            cid = str(item["id"])
            if cid in self._entries:
                raise ValueError(f"Duplicate claim ID in claims register: {cid}")
            status = ClaimStatus(str(item["status"]))
            ev_raw = item.get("evidence") or {}
            ev = {str(k): [str(x) for x in v] for k, v in ev_raw.items()}
            inferred_origin, inferred_v, inferred_cal, inferred_mat = _infer_axes(status, ev)
            self._entries[cid] = ClaimEntry(
                id=cid,
                function=str(item["function"]),
                status=status,
                scope=str(item["scope"]),
                non_transfer=str(item["non_transfer"]),
                evidence=ev,
                citations=tuple(str(c) for c in (item.get("citations") or [])),
                owners=tuple(str(o) for o in (item.get("owners") or [])),
                proof_sha256=str(item["proof_sha256"]) if item.get("proof_sha256") else None,
                method_origin=MethodOrigin(str(item["method_origin"])) if item.get("method_origin") else inferred_origin,
                verification_level=VerificationLevel(str(item["verification_level"])) if item.get("verification_level") else inferred_v,
                calibration_status=CalibrationStatus(str(item["calibration_status"])) if item.get("calibration_status") else inferred_cal,
                release_maturity=ReleaseMaturity(str(item["release_maturity"])) if item.get("release_maturity") else inferred_mat,
            )

    def require(self, claim_id: str) -> ClaimEntry:
        if claim_id not in self._entries:
            raise KeyError(f"Claim ID {claim_id!r} not found in {self.path}")
        return self._entries[claim_id]

    def all_entries(self) -> list[ClaimEntry]:
        return list(self._entries.values())

    def registry_digest(self) -> str:
        """Deterministic SHA-256 digest of the canonical claims registry."""
        payload = [e.to_dict() for e in sorted(self._entries.values(), key=lambda x: x.id)]
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def validate(self) -> list[str]:
        """Check that every claim resolves to a decorated function and VALIDATED has evidence."""
        errors: list[str] = []
        for entry in self._entries.values():
            if entry.status is ClaimStatus.VALIDATED:
                has_ev = any(len(v) > 0 for v in entry.evidence.values())
                if not has_ev:
                    errors.append(f"{entry.id}: VALIDATED claim lacks linked evidence.")
            mod_name, _, attr_name = entry.function.rpartition(".")
            if not mod_name or not attr_name:
                errors.append(f"{entry.id}: malformed function path {entry.function!r}")
                continue
            try:
                mod = importlib.import_module(mod_name)
                fn = getattr(mod, attr_name)
            except Exception as exc:
                errors.append(f"{entry.id}: failed to resolve {entry.function}: {exc}")
                continue
            bound = getattr(fn, "__enter_claim__", None)
            if bound is None:
                errors.append(f"{entry.id}: function {entry.function} is missing @claim decorator.")
            elif bound.id != entry.id:
                errors.append(
                    f"{entry.id}: function {entry.function} bound to mismatched claim {bound.id}."
                )
            if entry.status is ClaimStatus.EXPERIMENTAL and not mod_name.startswith("enter_core.experimental"):
                errors.append(f"{entry.id}: EXPERIMENTAL claim lives outside enter_core.experimental.")
        return errors

    def collect_evidence(self, repo_root: Path | None = None) -> tuple[list[str], dict[str, int]]:
        """Verify that linked test files and test symbols exist on disk (EC-029, EC-078)."""
        root = repo_root or Path(__file__).resolve().parents[3]
        errors: list[str] = []
        n_refs = 0
        n_found = 0
        ast_cache: dict[Path, set[str]] = {}

        for entry in self._entries.values():
            for ev_kind, refs in entry.evidence.items():
                for ref in refs:
                    if not ref.startswith("tests/"):
                        continue
                    n_refs += 1
                    file_part, _, sym_part = ref.partition("::")
                    fpath = root / file_part
                    if not fpath.exists():
                        errors.append(f"{entry.id} ({ev_kind}): missing test file {file_part}")
                        continue
                    if sym_part:
                        if fpath not in ast_cache:
                            tree = ast.parse(fpath.read_text(encoding="utf-8"))
                            names: set[str] = set()
                            for node in ast.walk(tree):
                                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                                    names.add(node.name)
                            ast_cache[fpath] = names
                        target_sym = sym_part.split("::")[-1]
                        if target_sym not in ast_cache[fpath]:
                            errors.append(f"{entry.id} ({ev_kind}): symbol {target_sym!r} not found in {file_part}")
                            continue
                    n_found += 1
        return errors, {"n_test_refs": n_refs, "n_discovered": n_found, "n_missing": len(errors)}


REGISTRY = ClaimsRegistry()


def _latex_escape(s: str) -> str:
    for ch, repl in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#")):
        s = s.replace(ch, repl)
    return s


def generate_claims_table(fmt: str = "markdown", registry: ClaimsRegistry | None = None) -> str:
    """Generate a publication-ready claims table in Markdown or LaTeX."""
    reg = registry or REGISTRY
    entries = reg.all_entries()
    if fmt == "markdown":
        lines = [
            "| Claim ID | Status | Origin | Verification | Function | Scope | Non-Transfer |",
            "|---|---|---|---|---|---|---|",
        ]
        for e in entries:
            lines.append(
                f"| `{e.id}` | **{e.status.value}** | {e.method_origin.value} | "
                f"{e.verification_level.value} | `{e.function}` | {e.scope} | {e.non_transfer} |"
            )
        return "\n".join(lines) + "\n"
    if fmt == "latex":
        lines = [
            r"\begin{tabular}{lllll}",
            r"\hline",
            r"Claim ID & Status & Function & Scope & Non-Transfer \\",
            r"\hline",
        ]
        for e in entries:
            lines.append(
                f"{_latex_escape(e.id)} & {_latex_escape(e.status.value)} & "
                f"\\texttt{{{_latex_escape(e.function)}}} & {_latex_escape(e.scope)} & "
                f"{_latex_escape(e.non_transfer)} \\\\"
            )
        lines.extend([r"\hline", r"\end{tabular}"])
        return "\n".join(lines) + "\n"
    raise ValueError(f"Unsupported format {fmt!r}; expected 'markdown' or 'latex'.")
