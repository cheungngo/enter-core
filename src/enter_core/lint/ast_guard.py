"""Plugin-based AST guard forbidding silent zero-imputation and experimental leakage (Enter-Q)."""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence


RULE_CODES: dict[str, str] = {
    "EC001": "Silent zero-coercion via boolean `or 0` / ternary fallback",
    "EC002": "Silent zero imputation via fillna(0) / nan_to_num(nan=0)",
    "EC003": "Structural mutation of BAR_INCREMENT != 0",
    "EC004": "Silent dict.get(key, 0) numeric coercion",
    "EC005": "Unbounded recursive os.walk() or Path.rglob() (FUSE safety violation)",
}


@dataclass(frozen=True)
class ASTViolation:
    path: str
    cell_index: int | None
    lineno: int
    col: int
    rule_id: str
    message: str

    def sort_key(self) -> tuple[str, int, int, int, str]:
        return (self.path, -1 if self.cell_index is None else self.cell_index, self.lineno, self.col, self.rule_id)


RulePlugin = Callable[[ast.AST, list[str], str, int | None], list[ASTViolation]]

_PRODUCTION_PREFIXES = (
    "combine",
    "multitest",
    "meta",
    "coloc",
    "governance",
    "spatial",
    "network",
    "cross_ancestry",
)


def _is_zero_literal(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and float(node.value) == 0.0
    )


def _has_allow_comment_span(lines: list[str], node: ast.AST) -> bool:
    start = getattr(node, "lineno", 1)
    end = getattr(node, "end_lineno", start) or start
    for ln in range(max(1, start - 1), min(len(lines), end) + 1):
        if "enter-lint-allow" in lines[ln - 1]:
            return True
    return False


def _is_isnan_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    fn = node.func
    if isinstance(fn, ast.Attribute) and fn.attr in ("isnan", "isna", "isnull"):
        return True
    if isinstance(fn, ast.Name) and fn.id == "isnan":
        return True
    return False


def _rule_silent_zero_imputation(
    tree: ast.AST, lines: list[str], path: str, cell_index: int | None
) -> list[ASTViolation]:
    violations: list[ASTViolation] = []

    def add(node: ast.AST, rule_id: str, msg: str) -> None:
        if not _has_allow_comment_span(lines, node):
            violations.append(
                ASTViolation(
                    path=path,
                    cell_index=cell_index,
                    lineno=getattr(node, "lineno", 1),
                    col=int(node.col_offset) if hasattr(node, "col_offset") else 0,
                    rule_id=rule_id,
                    message=msg,
                )
            )

    for node in ast.walk(tree):
        # 1. .get(k, 0) / .get(k, 0.0) and .fillna(0) / .fill_nan(0)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr == "get" and len(node.args) >= 2 and _is_zero_literal(node.args[1]):
                add(node, "DICT_GET_ZERO", "Forbidden `.get(k, 0)` silent zero fallback; use Lifted.")
            elif attr in ("fillna", "fill_nan"):
                if (node.args and _is_zero_literal(node.args[0])) or any(
                    kw.arg == "value" and _is_zero_literal(kw.value) for kw in node.keywords
                ):
                    add(node, "FILLNA_ZERO", f"Forbidden `.{attr}(0)` silent zero-imputation.")
            elif attr == "where" and len(node.args) == 3 and _is_isnan_call(node.args[0]):
                if _is_zero_literal(node.args[1]) or _is_zero_literal(node.args[2]):
                    add(node, "NP_WHERE_ISNAN_ZERO", "Forbidden `np.where(isnan(...), ..., 0)` zero-imputation.")
            elif attr in ("nansum", "nanmean"):
                add(node, "NP_NAN_AGGREGATION", f"Unannotated `np.{attr}` hides missingness; add allow-comment or use lifted_mean.")
            elif attr == "where" and len(node.args) == 2 and _is_zero_literal(node.args[1]):
                add(node, "PANDAS_WHERE_ZERO", "Forbidden 2-arg `.where(cond, 0)` silent zero-imputation.")
            elif attr == "mask" and len(node.args) >= 2 and _is_zero_literal(node.args[1]):
                add(node, "PANDAS_MASK_ZERO", "Forbidden `.mask(cond, 0)` silent zero-imputation.")
            elif attr == "filled" and ((len(node.args) >= 1 and _is_zero_literal(node.args[0])) or (len(node.args) >= 2 and _is_zero_literal(node.args[1]))):
                add(node, "MA_FILLED_ZERO", "Forbidden `ma.filled(..., 0)` silent zero-imputation.")
            elif attr == "nan_to_num":
                add(node, "NAN_TO_NUM", "Forbidden `nan_to_num` silent coercion.")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "getattr" and len(node.args) >= 3 and _is_zero_literal(node.args[2]):
                add(node, "GETATTR_ZERO", "Forbidden `getattr(obj, attr, 0)` silent zero fallback.")
            elif node.func.id in ("max", "min") and any(kw.arg == "default" and _is_zero_literal(kw.value) for kw in node.keywords):
                add(node, "EXTREMUM_DEFAULT_ZERO", f"Forbidden `{node.func.id}(..., default=0)` silent zero fallback.")
            elif node.func.id == "defaultdict" and node.args and isinstance(node.args[0], ast.Name) and node.args[0].id in ("int", "float"):
                add(node, "DEFAULTDICT_ZERO", f"Forbidden `defaultdict({node.args[0].id})` silent zero-imputation.")

        # 2. Bare nan_to_num import or call
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "nan_to_num":
                    add(node, "BARE_NAN_TO_NUM_IMPORT", "Forbidden bare `nan_to_num` import.")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "nan_to_num":
            add(node, "NAN_TO_NUM", "Forbidden bare `nan_to_num(...)` call.")

        # 3. `x or 0` / `x or 0.0`
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            if any(_is_zero_literal(v) for v in node.values[1:]):
                add(node, "OR_ZERO_FALLBACK", "Forbidden `x or 0` silent zero fallback.")

        # 4. BAR_INCREMENT mutation (outside Final annotation in types/evidence.py)
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "BAR_INCREMENT":
                    add(node, "BAR_INCREMENT_MUTATION", "Forbidden reassignment of BAR_INCREMENT.")
                elif isinstance(tgt, ast.Attribute) and tgt.attr == "BAR_INCREMENT":
                    add(node, "BAR_INCREMENT_MUTATION", "Forbidden attribute mutation of BAR_INCREMENT.")

        # 5. Placeholder `else 0.0` ternary in @claim functions
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            is_claimed = any(
                (isinstance(d, ast.Call) and isinstance(d.func, ast.Name) and d.func.id == "claim")
                or (isinstance(d, ast.Name) and d.id == "claim")
                for d in node.decorator_list
            )
            if is_claimed:
                for sub in ast.walk(node):
                    if isinstance(sub, ast.IfExp) and _is_zero_literal(sub.orelse):
                        # Allow explicit math guards like `if total > 0.0 else 0.0` when annotated
                        if not _has_allow_comment_span(lines, sub):
                            # Only flag if test checks None/missing
                            if isinstance(sub.test, ast.Compare) and any(
                                isinstance(c, ast.Constant) and c.value is None for c in sub.test.comparators
                            ):
                                add(sub, "CLAIM_PLACEHOLDER_ZERO", "Placeholder `else 0.0` on None inside @claim function.")

        # 6. Enter-Q typestate quarantine: forbid importing enter_core.experimental in production layers
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            in_prod = any(f"/{pref}/" in path.replace("\\", "/") for pref in _PRODUCTION_PREFIXES)
            if in_prod:
                if isinstance(node, ast.ImportFrom) and node.module and "experimental" in node.module:
                    add(node, "EXPERIMENTAL_IMPORT_QUARANTINE", "Production module cannot import enter_core.experimental (ADR-005 / Enter-Q).")
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if "experimental" in alias.name:
                            add(node, "EXPERIMENTAL_IMPORT_QUARANTINE", "Production module cannot import enter_core.experimental (ADR-005 / Enter-Q).")

    return violations


DEFAULT_PLUGINS: tuple[RulePlugin, ...] = (_rule_silent_zero_imputation,)


def _strip_notebook_magics(source: str) -> str:
    """Handle single-line `%` and cell-level `%%` Jupyter magics."""
    lines = source.splitlines()
    if lines and lines[0].lstrip().startswith("%%"):
        return ""
    cleaned = [("" if ln.lstrip().startswith(("%", "!")) else ln) for ln in lines]
    return "\n".join(cleaned)




def rule_unbounded_walk(
    tree: ast.AST,
    lines: list[str],
    path: str,
    cell_index: int | None,
) -> list[ASTViolation]:
    """EC005: Flag unbounded os.walk() or .rglob() calls unless annotated `# enter: allow-walk`."""
    out: list[ASTViolation] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            is_os_walk = (
                attr == "walk"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "os"
            )
            is_rglob = attr == "rglob"
            if is_os_walk or is_rglob:
                lineno = getattr(node, "lineno", 1)
                line_txt = lines[lineno - 1] if 1 <= lineno <= len(lines) else ""
                if "enter: allow-walk" not in line_txt and "enter: allow-zero" not in line_txt:
                    out.append(
                        ASTViolation(
                            path=path,
                            cell_index=cell_index,
                            lineno=lineno,
                            col=int(node.col_offset) if hasattr(node, "col_offset") else -1,
                            rule_id="EC005",
                            message="Unbounded recursive os.walk()/rglob() prohibited on FUSE; use bounded_glob(..., max_depth<=2)",
                        )
                    )
    return out


FUSE_SAFE_PLUGINS: tuple[RulePlugin, ...] = (*DEFAULT_PLUGINS, rule_unbounded_walk)


def lint_python_source(
    source: str,
    *,
    path: str = "<string>",
    cell_index: int | None = None,
    plugins: Sequence[RulePlugin] = DEFAULT_PLUGINS,
) -> list[ASTViolation]:
    """Lint Python source string across registered AST rule plugins."""
    cleaned = _strip_notebook_magics(source)
    if not cleaned.strip():
        return []
    tree = ast.parse(cleaned, filename=path)
    lines = cleaned.splitlines()
    out: list[ASTViolation] = []
    for plugin in plugins:
        out.extend(plugin(tree, lines, path, cell_index))
    out.sort(key=lambda v: v.sort_key())
    return out


def lint_path(
    target: str | Path,
    *,
    plugins: Sequence[RulePlugin] = DEFAULT_PLUGINS,
) -> list[ASTViolation]:
    """Lint a .py file, .ipynb notebook, or directory tree recursively."""
    p = Path(target)
    violations: list[ASTViolation] = []
    if p.is_dir():
        for child in sorted(p.rglob("*")):
            if child.suffix in (".py", ".ipynb") and "__pycache__" not in child.parts:
                violations.extend(lint_path(child, plugins=plugins))
        violations.sort(key=lambda v: v.sort_key())
        return violations

    if p.suffix == ".ipynb":
        nb = json.loads(p.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") == "code":
                src = "".join(cell.get("source", []))
                violations.extend(lint_python_source(src, path=str(p), cell_index=idx, plugins=plugins))
    elif p.suffix == ".py":
        src = p.read_text(encoding="utf-8")
        violations.extend(lint_python_source(src, path=str(p), cell_index=None, plugins=plugins))
    violations.sort(key=lambda v: v.sort_key())
    return violations


def format_sarif(violations: Sequence[ASTViolation], *, tool_version: str = "0.3.0") -> dict[str, object]:
    """Format ASTViolation list as SARIF 2.1.0 for GitHub Code Scanning."""
    results = []
    for v in violations:
        results.append(
            {
                "ruleId": v.rule_id,
                "level": "error",
                "message": {"text": v.message},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": v.path},
                            "region": {"startLine": v.lineno, "startColumn": v.col + 1},
                        }
                    }
                ],
            }
        )
    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {"driver": {"name": "enter-lint", "version": tool_version}},
                "results": results,
            }
        ],
    }
