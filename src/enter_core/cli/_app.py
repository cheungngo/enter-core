"""CLI entry point `enter` (exit codes: 0=pass, 1=verification/lint failed, 2=config/usage error)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from enter_core.claims.registry import REGISTRY, generate_claims_table
from enter_core.governance.ledger import verify_from_config
from enter_core.governance.lockfile import LockfileError, pin_lockfile
from enter_core.governance.strict_json import dumps_strict
from enter_core.lint.ast_guard import lint_path


def _cmd_verify(args: argparse.Namespace) -> int:
    try:
        ledger, lock, failures = verify_from_config(
            args.config,
            data_root=args.data_root,
            lock_path=args.lock,
            strict=not args.non_strict,
        )
    except Exception as exc:
        print(f"CONFIG/USAGE ERROR: {exc}", file=sys.stderr)
        return 2
    if args.out_dir:
        ledger.write_artifacts(args.out_dir)
    if failures:
        print(dumps_strict({"status": "FAILED", "failures": failures}))
        return 1
    print(dumps_strict({"status": "PASSED", "n_entries": len(ledger.entries)}))
    return 0


def _cmd_pin(args: argparse.Namespace) -> int:
    try:
        ledger, _, _ = verify_from_config(
            args.config,
            data_root=args.data_root,
            lock_path=None,
            strict=False,
        )
        lf, archive = pin_lockfile(
            args.lock,
            digests=ledger.current_digests(),
            config_sha256=ledger.config_sha256,
            force=args.force,
        )
    except LockfileError as exc:
        print(f"LOCKFILE ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"CONFIG/USAGE ERROR: {exc}", file=sys.stderr)
        return 2
    print(
        dumps_strict(
            {
                "status": "PINNED",
                "n_digests": len(lf.digests),
                "self_sha256": lf.self_sha256,
                "archive": str(archive) if archive else None,
            }
        )
    )
    return 0


def _cmd_lint(args: argparse.Namespace) -> int:
    all_v = []
    for target in args.paths:
        p = Path(target)
        if not p.exists():
            print(f"PATH NOT FOUND: {target}", file=sys.stderr)
            return 2
        all_v.extend(lint_path(p))
    if all_v:
        for v in all_v:
            print(f"{v.path}:{v.lineno}:{v.col}: [{v.rule_id}] {v.message}", file=sys.stderr)
        return 1
    print("enter lint: clean (0 violations)")
    return 0


def _cmd_claims(args: argparse.Namespace) -> int:
    if args.claims_cmd == "validate":
        errors = REGISTRY.validate()
        if errors:
            for e in errors:
                print(f"CLAIM ERROR: {e}", file=sys.stderr)
            return 1
        print(f"claims register valid ({len(REGISTRY.all_entries())} claims)")
        return 0
    if args.claims_cmd == "table":
        print(generate_claims_table(fmt=args.format), end="")
        return 0
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="enter", description="enter_core governance, lint, and claims CLI.")
    sub = parser.add_subparsers(dest="cmd")

    p_ver = sub.add_parser("verify", help="Verify caches against lockfile (fail-closed by default).")
    p_ver.add_argument("--config", required=True)
    p_ver.add_argument("--data-root", required=True)
    p_ver.add_argument("--lock", required=True)
    p_ver.add_argument("--out-dir", default=None)
    p_ver.add_argument("--non-strict", action="store_true")
    p_ver.set_defaults(func=_cmd_verify)

    p_pin = sub.add_parser("pin", help="Pin cache digests to a lockfile.")
    p_pin.add_argument("--config", required=True)
    p_pin.add_argument("--data-root", required=True)
    p_pin.add_argument("--lock", required=True)
    p_pin.add_argument("--force", action="store_true")
    p_pin.set_defaults(func=_cmd_pin)

    p_lint = sub.add_parser("lint", help="Run AST guard on Python files or notebooks.")
    p_lint.add_argument("paths", nargs="+")
    p_lint.set_defaults(func=_cmd_lint)

    p_cl = sub.add_parser("claims", help="Validate claims register or generate paper tables.")
    cl_sub = p_cl.add_subparsers(dest="claims_cmd")
    p_cl_val = cl_sub.add_parser("validate", help="Validate claims/register.yaml against code.")
    p_cl_val.set_defaults(func=_cmd_claims)
    p_cl_tbl = cl_sub.add_parser("table", help="Render claims table.")
    p_cl_tbl.add_argument("--format", choices=["markdown", "latex"], default="markdown")
    p_cl_tbl.set_defaults(func=_cmd_claims)

    try:
        ns = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 2
        return 0 if code == 0 else 2

    if not hasattr(ns, "func"):
        parser.print_help()
        return 2
    return int(ns.func(ns))


if __name__ == "__main__":
    raise SystemExit(main())
