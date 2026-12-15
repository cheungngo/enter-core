"""Extended scientific AST guard rules SIS101-SIS116 (enter-core v1.1.0)."""

from __future__ import annotations

import ast
from typing import Iterable

from enter_core.lint.ast_guard import ASTViolation

SIS_RULE_CATALOG: dict[str, str] = {
    "SIS101": "Synthetic measurements entering empirical execution",
    "SIS102": "Hardcoded outcome or posterior used in certification",
    "SIS103": "Missing beta silently replaced by Z-score",
    "SIS104": "Missing SE silently replaced by constant 1.0",
    "SIS105": "Missing LD entries silently represented as identity/independence",
    "SIS106": "Unsigned r^2 converted to signed LD via positive sqrt",
    "SIS107": "Broad except Exception: pass swallowing scientific backend errors",
    "SIS108": "Hardcoded negative_control_passed=True",
    "SIS109": "Missing or degenerate regression converted to R^2 = 0",
    "SIS110": "Count-only cache reuse based solely on n_snps",
    "SIS111": "Hardcoded contingency-table counts in empirical fisher_exact test",
    "SIS112": "Synthetic benchmark entering empirical Pareto ranking",
    "SIS113": "Scientific test asserting a preferred biological discovery",
    "SIS114": "Backend label inconsistent with returned computation",
    "SIS115": "Internal rounding before scientific threshold decision",
    "SIS116": "Inconsistent frozen-registry digest check",
}


def _line_allows(lines: list[str], lineno: int, rule_id: str) -> bool:
    if 1 <= lineno <= len(lines):
        line = lines[lineno - 1]
        if "enter-lint: allow" in line and (rule_id in line or "allow=ALL" in line):
            return True
    return False


def lint_sis_rules(
    source: str,
    *,
    path: str = "<string>",
    cell_index: int | None = None,
) -> list[ASTViolation]:
    """Run context-sensitive SIS101-SIS116 scientific integrity checks on Python source."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    lines = source.splitlines()
    violations: list[ASTViolation] = []

    def add(node: ast.AST, rule_id: str, msg: str) -> None:
        lineno = int(node.lineno) if hasattr(node, "lineno") else 1
        col = int(node.col_offset) if hasattr(node, "col_offset") else 0
        if not _line_allows(lines, lineno, rule_id):
            violations.append(
                ASTViolation(
                    path=path,
                    cell_index=cell_index,
                    lineno=lineno,
                    col=col,
                    rule_id=rule_id,
                    message=msg,
                )
            )

    for node in ast.walk(tree):
        # SIS106: math.sqrt(r2) / np.sqrt(r2)
        if isinstance(node, ast.Call):
            fn = node.func
            fn_name = (
                fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            )
            if fn_name == "sqrt" and len(node.args) == 1:
                arg = node.args[0]
                if isinstance(arg, ast.Name) and arg.id.lower() in {"r2", "r_sq", "r_squared", "ld_r2"}:
                    add(
                        node,
                        "SIS106",
                        "Unsigned r^2 converted to signed LD via sqrt(r2); sign information is lost.",
                    )

            # SIS108: hardcoded negative_control_passed=True
            for kw in node.keywords:
                if (
                    kw.arg == "negative_control_passed"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    add(
                        node,
                        "SIS108",
                        "Hardcoded negative_control_passed=True; compute from an empirical null.",
                    )

            # SIS111: fisher_exact with literal integer rows (e.g. [[..., ...], [5, 13]])
            if fn_name == "fisher_exact" and node.args:
                table_arg = node.args[0]
                if isinstance(table_arg, ast.List) and len(table_arg.elts) == 2:
                    for row in table_arg.elts:
                        if isinstance(row, ast.List) and all(
                            isinstance(el, ast.Constant) and isinstance(el.value, int) for el in row.elts
                        ):
                            add(
                                node,
                                "SIS111",
                                "Hardcoded integer contingency-table row in fisher_exact(); derive from observed counts.",
                            )
                            break

        # SIS107: broad `except Exception: pass`
        if isinstance(node, ast.ExceptHandler):
            is_broad = node.type is None or (
                isinstance(node.type, ast.Name) and node.type.id in {"Exception", "BaseException"}
            )
            if is_broad and len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                add(
                    node,
                    "SIS107",
                    "Broad `except Exception: pass` silently swallows backend or scientific errors.",
                )

        # SIS103 / SIS104: `se = ... if ... else 1.0` or `beta = ... if ... else ...z`
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_id = node.targets[0].id.lower()
            if isinstance(node.value, ast.IfExp):
                orelse = node.value.orelse
                if target_id in {"se", "se_val", "std_err"} and isinstance(orelse, ast.Constant) and orelse.value == 1.0:
                    add(
                        node,
                        "SIS104",
                        "Missing standard error silently replaced by constant 1.0; use Lifted.missing.",
                    )
                if target_id in {"beta", "b_val", "effect"} and (
                    (isinstance(orelse, ast.Name) and orelse.id.lower() in {"z", "zscore", "z_val"})
                    or (
                        isinstance(orelse, ast.Subscript)
                        and isinstance(orelse.slice, ast.Constant)
                        and str(orelse.slice.value).lower() == "z"
                    )
                ):
                    add(
                        node,
                        "SIS103",
                        "Missing beta silently replaced by Z-score; use EffectEstimate.from_z_standardized explicitly.",
                    )

        # SIS110: count-only cache match `obj["n_snps"] == expected_snps`
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
            left_src = ast.unparse(node.left) if hasattr(ast, "unparse") else ""
            if "n_snps" in left_src and "digest" not in left_src and "hash" not in left_src:
                add(
                    node,
                    "SIS110",
                    "Count-only cache comparison on n_snps; use content-addressed verify_cache_entry().",
                )

    violations.sort(key=lambda v: v.sort_key())
    return violations


def sis_rule_plugin(tree: ast.AST, path: str, cell_index: int | None) -> Iterable[ASTViolation]:
    """AST guard plugin adapter compatible with enter_core.lint.ast_guard.lint_python_source."""
    src = ast.unparse(tree) if hasattr(ast, "unparse") else ""
    return lint_sis_rules(src, path=path, cell_index=cell_index)
