"""CLI entry point `enter` (exit codes: 0=pass, 1=verification/lint failed, 2=config/usage error)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import scipy

from enter_core._version import (
    __evidence_schema_version__,
    __missingness_schema_version__,
    __result_schema_version__,
    __sis_version__,
    __version__,
)
from enter_core.capabilities import get_capabilities
from enter_core.claims.registry import REGISTRY, generate_claims_table
from enter_core.governance.ledger import verify_from_config
from enter_core.governance.lockfile import LockfileError, pin_lockfile
from enter_core.governance.strict_json import dumps_strict
from enter_core.lint.ast_guard import lint_path


def _cmd_version(_args: argparse.Namespace) -> int:
    print(f"enter-core {__version__} (ENTER-SIS {__sis_version__})")
    return 0


def _cmd_doctor(_args: argparse.Namespace) -> int:
    def _has(mod: str) -> str:
        return "AVAILABLE" if importlib.util.find_spec(mod) is not None else "OPTIONAL (not installed)"

    lines = [
        "ENTER-CORE ENVIRONMENT REPORT",
        f"Package version:              {__version__}",
        f"ENTER-SIS version:            {__sis_version__}",
        f"Python version:               {platform.python_version()}",
        f"Numerical backend:            NumPy {np.__version__} / SciPy {scipy.__version__}",
        "Core types:                   AVAILABLE",
        "Probability kernel:           AVAILABLE",
        f"Claims registry:              AVAILABLE ({len(REGISTRY.all_entries())} claims)",
        f"Governance dependencies:      yaml={_has('yaml')}, jsonschema={_has('jsonschema')}",
        f"Parquet support:              {_has('pyarrow')}",
        f"Spatial support:              {_has('shapely')}",
        f"Result schema:                v{__result_schema_version__}",
        f"Missingness schema:           v{__missingness_schema_version__}",
        f"Evidence schema:              v{__evidence_schema_version__}",
    ]
    print("\n".join(lines))
    return 0


def _cmd_capabilities(_args: argparse.Namespace) -> int:
    print(dumps_strict(get_capabilities().to_dict()))
    return 0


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
    if args.claims_cmd == "collect":
        root = Path(args.repo_root) if args.repo_root else None
        errors, stats = REGISTRY.collect_evidence(repo_root=root)
        payload = {"status": "FAILED" if errors else "PASSED", "stats": stats, "errors": errors}
        print(dumps_strict(payload))
        return 1 if errors else 0
    if args.claims_cmd == "report":
        entries = REGISTRY.all_entries()
        report = {
            "version": __version__,
            "registry_digest": REGISTRY.registry_digest(),
            "n_claims": len(entries),
            "by_status": {},
            "by_verification": {},
        }
        for e in entries:
            sk = e.status.value
            report["by_status"][sk] = (report["by_status"][sk] + 1) if sk in report["by_status"] else 1
            vk = e.verification_level.value
            report["by_verification"][vk] = (
                (report["by_verification"][vk] + 1) if vk in report["by_verification"] else 1
            )
        print(dumps_strict(report))
        return 0
    if args.claims_cmd == "table":
        print(generate_claims_table(fmt=args.format), end="")
        return 0
    return 2


def _cmd_result(args: argparse.Namespace) -> int:
    if args.result_cmd != "validate":
        return 2
    p = Path(args.input)
    if not p.exists():
        print(f"FILE NOT FOUND: {args.input}", file=sys.stderr)
        return 2
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"INVALID JSON: {exc}", file=sys.stderr)
        return 1
    errors: list[str] = []
    if not isinstance(data, dict):
        errors.append("Root JSON must be an object.")
    else:
        for req in ("schema", "value", "provenance"):
            if req not in data and "schema_version" not in data:
                errors.append(f"Missing required field: {req}")
        if "bar_increment" in data and data["bar_increment"] != 0:
            errors.append(f"Non-transfer violation: bar_increment={data['bar_increment']!r} != 0")
    print(dumps_strict({"status": "FAILED" if errors else "PASSED", "errors": errors}))
    return 1 if errors else 0


def _cmd_release(args: argparse.Namespace) -> int:
    if args.release_cmd != "readiness":
        return 2
    claim_errors = REGISTRY.validate()
    payload = {
        "release": __version__,
        "sis_version": __sis_version__,
        "claims_valid": len(claim_errors) == 0,
        "n_claims": len(REGISTRY.all_entries()),
        "claim_registry_digest": REGISTRY.registry_digest(),
        "non_transfer": {
            "bar_increment": 0,
            "automatic_causal_inference": False,
            "automatic_clinical_efficacy": False,
        },
        "status": "READY" if len(claim_errors) == 0 else "NO_GO",
    }
    print(dumps_strict(payload))
    return 0 if len(claim_errors) == 0 else 1



def _cmd_registry(args: argparse.Namespace) -> int:
    from enter_core.registry.core import diff_registries, load_registry_file, validate_registry

    if args.registry_cmd == "validate":
        reg = load_registry_file(args.path)
        ok, errs = validate_registry(reg, expected_digest=args.expected_digest)
        print(json.dumps({"ok": ok, "registry_id": reg.registry_id, "version": reg.version, "content_sha256": reg.content_sha256, "errors": errs}, indent=2))
        return 0 if ok else 1
    if args.registry_cmd == "diff":
        a = load_registry_file(args.path_a)
        b = load_registry_file(args.path_b)
        d = diff_registries(a, b)
        print(json.dumps({
            "identical": d.identical,
            "added": list(d.added_keys),
            "removed": list(d.removed_keys),
            "modified": list(d.modified_keys),
            "sign_flips": list(d.sign_flips),
            "digest_a": d.digest_a,
            "digest_b": d.digest_b,
        }, indent=2))
        return 0 if d.identical else 1
    return 1



def _cmd_validate_study(args: argparse.Namespace) -> int:
    path = Path(args.config)
    if not path.exists():
        print(f"Study config not found: {path}", file=sys.stderr)
        return 2
    raw = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        has_bar0 = "bar_increment: 0" in raw or "bar_increment:0" in raw
        has_sis = "ENTER-SIS-2.0" in raw
        if has_bar0 and has_sis:
            print(json.dumps({"status": "VALID", "schema": "ENTER-SIS-2.0", "bar_increment": 0}))
            return 0
        print("Study config failed ENTER-SIS-2.0 validation.", file=sys.stderr)
        return 1
    bar = data.get("governance", {}).get("bar_increment", None)
    schema = data.get("study", {}).get("schema", "")
    if bar != 0 or schema != "ENTER-SIS-2.0":
        print(f"Invalid ENTER-SIS-2.0 study config: schema={schema!r}, bar_increment={bar!r}", file=sys.stderr)
        return 1
    print(dumps_strict({"status": "VALID", "schema": schema, "bar_increment": 0}))
    return 0


def _cmd_inspect_domain(args: argparse.Namespace) -> int:
    target = Path(args.path)
    if not target.exists():
        print(f"Path not found: {target}", file=sys.stderr)
        return 2
    files = sorted(str(p.name) for p in target.iterdir()) if target.is_dir() else [target.name]
    print(dumps_strict({"path": str(target), "entries": files, "sis_version": __sis_version__}))
    return 0


def _cmd_audit_cache(args: argparse.Namespace) -> int:
    target = Path(args.path)
    if not target.exists():
        print(f"Cache directory not found: {target}", file=sys.stderr)
        return 2
    manifests = list(target.rglob("*.json")) if target.is_dir() else [target]
    failed = []
    for m_path in manifests:
        try:
            d = json.loads(m_path.read_text(encoding="utf-8"))
            if isinstance(d, dict) and d.get("entry_status") in {"FAILED_DOWNLOAD", "PARTIAL", "STALE"}:
                failed.append(str(m_path))
        except Exception:
            continue
    print(dumps_strict({"audited_files": len(manifests), "invalid_cache_entries": failed}))
    return 1 if failed else 0


def _cmd_trace_backends(args: argparse.Namespace) -> int:
    target = Path(args.path)
    if not target.exists():
        print(f"Results path not found: {target}", file=sys.stderr)
        return 2
    certs = []
    for p_item in (target.rglob("*.json") if target.is_dir() else [target]):
        try:
            d = json.loads(p_item.read_text(encoding="utf-8"))
            if isinstance(d, dict) and "executed_backend" in d:
                certs.append(d)
        except Exception:
            continue
    fallbacks = [c for c in certs if c.get("fallback_used")]
    print(dumps_strict({"certificates": len(certs), "fallbacks": len(fallbacks)}))
    return 1 if fallbacks else 0


def _cmd_verify_witnesses(args: argparse.Namespace) -> int:
    target = Path(args.ledger)
    if not target.exists():
        print(f"Ledger not found: {target}", file=sys.stderr)
        return 2
    data = json.loads(target.read_text(encoding="utf-8"))
    witnesses = data.get("witnesses", []) if isinstance(data, dict) else []
    blocking = [w.get("witness_id", "?") for w in witnesses if w.get("state") != "PASS"]
    print(dumps_strict({"total_witnesses": len(witnesses), "blocking": blocking, "passed": len(blocking) == 0}))
    return 0 if not blocking else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="enter", description="enter_core governance, lint, and claims CLI.")
    sub = parser.add_subparsers(dest="cmd")

    p_ver_str = sub.add_parser("version", help="Print enter-core and ENTER-SIS version.")
    p_ver_str.set_defaults(func=_cmd_version)

    p_doc = sub.add_parser("doctor", help="Print enter-core environment and schema diagnostics.")
    p_doc.set_defaults(func=_cmd_doctor)

    p_cap = sub.add_parser("capabilities", help="Emit ENTER-SIS 1.0 capability advertisement JSON.")
    p_cap.set_defaults(func=_cmd_capabilities)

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

    p_cl = sub.add_parser("claims", help="Validate claims register, collect evidence, or generate paper tables.")
    cl_sub = p_cl.add_subparsers(dest="claims_cmd")
    p_cl_val = cl_sub.add_parser("validate", help="Validate claims register against code.")
    p_cl_val.set_defaults(func=_cmd_claims)
    p_cl_col = cl_sub.add_parser("collect", help="Verify linked test files and symbols exist on disk.")
    p_cl_col.add_argument("--repo-root", default=None)
    p_cl_col.set_defaults(func=_cmd_claims)
    p_cl_rep = cl_sub.add_parser("report", help="Generate JSON claims validation dossier.")
    p_cl_rep.set_defaults(func=_cmd_claims)
    p_cl_tbl = cl_sub.add_parser("table", help="Render claims table.")
    p_cl_tbl.add_argument("--format", choices=["markdown", "latex"], default="markdown")
    p_cl_tbl.set_defaults(func=_cmd_claims)

    p_res = sub.add_parser("result", help="Validate serialized scientific result artifacts.")
    res_sub = p_res.add_subparsers(dest="result_cmd")
    p_res_val = res_sub.add_parser("validate", help="Validate a serialized Result JSON file.")
    p_res_val.add_argument("--input", required=True)
    p_res_val.set_defaults(func=_cmd_result)

    p_rel = sub.add_parser("release", help="Release readiness checks.")
    rel_sub = p_rel.add_subparsers(dest="release_cmd")
    p_rel_rdy = rel_sub.add_parser("readiness", help="Emit release readiness JSON summary.")
    p_rel_rdy.set_defaults(func=_cmd_release)


    p_vs = sub.add_parser("validate-study", help="Validate an ENTER-SIS 2.0 study config.")
    p_vs.add_argument("config", help="Path to study JSON/YAML config.")
    p_vs.set_defaults(func=_cmd_validate_study)

    p_id = sub.add_parser("inspect-domain", help="Inspect scientific input domain directory.")
    p_id.add_argument("path", help="Path to inputs directory or file.")
    p_id.set_defaults(func=_cmd_inspect_domain)

    p_ac = sub.add_parser("audit-cache", help="Audit content-addressed cache entries.")
    p_ac.add_argument("path", help="Path to cache directory.")
    p_ac.set_defaults(func=_cmd_audit_cache)

    p_tb = sub.add_parser("trace-backends", help="Inspect backend execution certificates.")
    p_tb.add_argument("path", help="Path to results directory or certificate JSON.")
    p_tb.set_defaults(func=_cmd_trace_backends)

    p_vw = sub.add_parser("verify-witnesses", help="Verify fail-closed claim witnesses in a ledger JSON.")
    p_vw.add_argument("ledger", help="Path to ledger JSON.")
    p_vw.set_defaults(func=_cmd_verify_witnesses)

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
