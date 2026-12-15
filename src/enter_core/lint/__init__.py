"""Layer 4 AST linter and silent-zero-coercion guard."""

from enter_core.lint.ast_guard import (
    ASTViolation,
    DEFAULT_PLUGINS,
    FUSE_SAFE_PLUGINS,
    RULE_CODES,
    RulePlugin,
    format_sarif,
    lint_path,
    lint_python_source,
    rule_unbounded_walk,
)

__all__ = [
    "ASTViolation",
    "DEFAULT_PLUGINS",
    "FUSE_SAFE_PLUGINS",
    "RULE_CODES",
    "RulePlugin",
    "format_sarif",
    "lint_path",
    "lint_python_source",
    "rule_unbounded_walk",
]

from enter_core.lint.sis_rules import SIS_RULE_CATALOG, lint_sis_rules, sis_rule_plugin
