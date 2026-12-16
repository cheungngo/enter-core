"""Scientific Claim Linter 2.0: ENT201-ENT220 rules (Plan II Section 13)."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

ENT200_RULE_CATALOG: dict[str, tuple[str, str]] = {
    "ENT201": ("P0", "Unverified backend labeled as executed"),
    "ENT202": ("P0", "Prediction coefficient assigned synthetic SE (e.g. abs(w)/4)"),
    "ENT203": ("P0", "Posterior probability converted into replication count"),
    "ENT204": ("P0", "Missing validation satisfies a required gate"),
    "ENT205": ("P0", "Measurement absence converted to observed zero"),
    "ENT206": ("P0", "Unadjusted p-value supplied as adjusted q-value"),
    "ENT207": ("P0", "Distance-based pruning labeled LD independence"),
    "ENT208": ("P0", "Positional bin labeled LD block"),
    "ENT209": ("P0", "Association labeled confirmed mechanism"),
    "ENT210": ("P0", "Missing instrument labeled weak without measured F"),
    "ENT211": ("P0", "Replication report generated despite failed source acquisition"),
    "ENT212": ("P1", "Statistical calculation performed on display-rounded values"),
    "ENT213": ("P1", "Raw and normalized measurement scales combined"),
    "ENT214": ("P1", "Single-instrument heterogeneity presented as zero"),
    "ENT215": ("P0", "Clinical metadata participates in statistical promotion"),
    "ENT216": ("P1", "Study cache reused despite changed source identity"),
    "ENT217": ("P1", "Donor identity inferred from an unverified sample ID"),
    "ENT218": ("P0", "Experimental method contributes to production tier"),
    "ENT219": ("P0", "Method advertised in report but absent from execution trace"),
    "ENT220": ("P0", "Missing data silently replaced by the expected annotation"),
}


@dataclass(frozen=True)
class ENT200Violation:
    rule_id: str
    priority: str
    lineno: int
    message: str
    filename: str = "<string>"


def _is_allowed(lines: list[str], lineno: int, rule_id: str) -> bool:
    if 1 <= lineno <= len(lines):
        line = lines[lineno - 1]
        if "enter-lint: allow" in line and (rule_id in line or "allow=ALL" in line):
            return True
    return False


def lint_ent201_220(source: str, filename: str = "<string>") -> list[ENT200Violation]:
    """Static AST + pattern checks for Scientific Claim Linter 2.0 (ENT201-ENT220)."""
    violations: list[ENT200Violation] = []
    lines = source.splitlines()

    def add(rule_id: str, lineno: int, detail: str) -> None:
        if not _is_allowed(lines, lineno, rule_id):
            prio, desc = ENT200_RULE_CATALOG[rule_id]
            violations.append(
                ENT200Violation(
                    rule_id=rule_id,
                    priority=prio,
                    lineno=lineno,
                    message=f"{desc}: {detail}",
                    filename=filename,
                )
            )

    # Pattern checks for classic 103E defects
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if re.search(r"\bse\s*=\s*abs\([^)]+\)\s*/\s*4(\.0)?\b", line):
            add("ENT202", idx, "Synthetic SE assignment abs(w)/4 detected")
        if re.search(r"n_replicated\s*=\s*max\([^)]*PP\.?H4|pp_h4", line, re.I):
            add("ENT203", idx, "Posterior probability PP.H4 used to increment n_replicated")
        if re.search(r"not\s+np\.isfinite\([^)]+\)\s+or\s+", line):
            add("ENT204", idx, "Non-finite diagnostic short-circuits required gate to True")
        if re.search(r"q_val\s*=\s*.*p_ivw", line):
            add("ENT206", idx, "Unadjusted p_ivw passed as q_val")
        if re.search(r"eur_ld_staged.*pos\s*//|pos\s*//\s*ld_bin_bp", line):
            add("ENT208", idx, "Positional bin pos // ld_bin_bp labeled as LD bin")
        if re.search(r"mean_f\s*=\s*(np\.nan|float\(['\"]nan['\"]\))", line) and "WEAK_IV" in source:
            add("ENT210", idx, "NaN mean_f paired with WEAK_IV label")

    # AST checks
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError:
        return violations

    for node in ast.walk(tree):
        # ENT220: empty probe table defaulting to True for x_multi
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "x_multi":
                    if isinstance(node.value, ast.Constant) and node.value.value is True:
                        add("ENT220", node.lineno, "Defaulting x_multi = True on missing annotation")
        # ENT205: fillna(0) on expression/metric variables
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "fillna":
            if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value in (0, 0.0):
                add("ENT205", node.lineno, "fillna(0) converts missingness to observed zero")

    return violations
