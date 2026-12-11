"""Machine-readable claims register loader, validator, and paper-table generator (ADR-004)."""

from __future__ import annotations

import importlib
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

    def to_rubric(self) -> DocumentaryRubric:
        return DocumentaryRubric(
            method_id=self.id,
            scope_code=self.status.value,
            scope_statement=self.scope,
            non_transfer_statement=self.non_transfer,
        )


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


class ClaimsRegistry:
    """In-memory index of claims loaded from claims/register.yaml."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (Path(__file__).resolve().parent / "register.yaml")
        self._entries: dict[str, ClaimEntry] = {}
        self._load()

    def _load(self) -> None:
        raw_items = _parse_register_yaml(self.path)
        for item in raw_items:
            cid = str(item["id"])
            if cid in self._entries:
                raise ValueError(f"Duplicate claim ID in register.yaml: {cid}")
            status = ClaimStatus(str(item["status"]))
            ev_raw = item.get("evidence") or {}
            ev = {str(k): [str(x) for x in v] for k, v in ev_raw.items()}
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
            )

    def require(self, claim_id: str) -> ClaimEntry:
        if claim_id not in self._entries:
            raise KeyError(f"Claim ID {claim_id!r} not found in {self.path}")
        return self._entries[claim_id]

    def all_entries(self) -> list[ClaimEntry]:
        return list(self._entries.values())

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
            "| Claim ID | Status | Function | Scope | Non-Transfer |",
            "|---|---|---|---|---|",
        ]
        for e in entries:
            lines.append(
                f"| `{e.id}` | **{e.status.value}** | `{e.function}` | {e.scope} | {e.non_transfer} |"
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
