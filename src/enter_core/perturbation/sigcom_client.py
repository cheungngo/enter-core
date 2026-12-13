"""Live SigCom LINCS v1 client with POST-safe HTTP 307/308 redirect preservation.

Layer 2 module (zero external dependencies beyond stdlib + numpy).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import numpy as np

DEFAULT_SIGCOM_DATA_API = "https://maayanlab.cloud/sigcom-lincs/data-api/api/v1"
DEFAULT_SIGCOM_META_API = "https://maayanlab.cloud/sigcom-lincs/metadata-api"

NEURAL_CELL_LINES: frozenset[str] = frozenset(
    {"NPC", "NEU", "SHSY5Y", "SKNSH", "GI1", "LN229", "U251MG", "YH13", "MNEU", "NEU.KCL"}
)
HEPATIC_CELL_LINES: frozenset[str] = frozenset({"HEPG2", "PHH", "HUH7", "HEP3B"})


@dataclass(frozen=True)
class HttpPostDiag:
    """Diagnostic record from a POST-safe JSON request."""

    ok: bool
    status_code: int | None
    resolved_url: str
    redirects: int
    payload: Any
    error: str | None


@dataclass(frozen=True)
class SigComDualLiveOut:
    """Result of dual-query (CNS efficacy + hepatic backfire) live SigCom LINCS run."""

    ok: bool
    resolved_endpoint: str
    redirects: int
    cns_records: tuple[dict[str, Any], ...]
    hepatic_records: tuple[dict[str, Any], ...]
    n_cns_signatures: int
    n_hepatic_signatures: int
    n_neural_signatures: int
    n_hepatic_line_signatures: int
    diag_note: str


@dataclass(frozen=True)
class AgentLiveScore:
    """Per-agent empirical SigCom L1000 score with strict row-level provenance."""

    agent: str
    cns_efficacy_z: float
    hepatic_backfire_z: float
    n_cns_hits: int
    n_neural_hits: int
    n_hepatic_hits: int
    provenance: str


def http_post_json_diag(
    url: str,
    body: Mapping[str, Any],
    *,
    timeout: float = 20.0,
    max_redirects: int = 3,
    user_agent: str = "enter-core-sigcom/0.6.0",
) -> HttpPostDiag:
    """Issue a JSON POST while preserving the POST method & body across HTTP 307/308 redirects."""
    raw = json.dumps(dict(body)).encode("utf-8")
    current_url = url
    redirects = 0

    class _NoAutoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
            return None

    opener = urllib.request.build_opener(_NoAutoRedirect)

    while True:
        req = urllib.request.Request(
            current_url,
            data=raw,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": user_agent,
            },
            method="POST",
        )
        try:
            with opener.open(req, timeout=timeout) as resp:
                status = int(getattr(resp, "status", 200))
                txt = resp.read().decode("utf-8", errors="replace")
                parsed = json.loads(txt) if txt.strip() else {}
                return HttpPostDiag(
                    ok=True,
                    status_code=status,
                    resolved_url=current_url,
                    redirects=redirects,
                    payload=parsed,
                    error=None,
                )
        except urllib.error.HTTPError as he:
            code = int(he.code)
            loc = he.headers.get("Location") if he.headers is not None else None
            if code in (307, 308) and loc and redirects < max_redirects:
                current_url = urllib.parse.urljoin(current_url, loc)
                redirects += 1
                continue
            return HttpPostDiag(
                ok=False,
                status_code=code,
                resolved_url=current_url,
                redirects=redirects,
                payload=None,
                error=f"HTTPError({code}): {he.reason}",
            )
        except Exception as exc:  # noqa: BLE001
            return HttpPostDiag(
                ok=False,
                status_code=None,
                resolved_url=current_url,
                redirects=redirects,
                payload=None,
                error=f"{type(exc).__name__}: {exc}",
            )


def _extract_result_rows(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        if "results" in payload and isinstance(payload["results"], list):
            return [r for r in payload["results"] if isinstance(r, dict)]
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    return []


def _hydrate_sigcom_metadata(
    rows: Sequence[dict[str, Any]],
    *,
    meta_api: str,
    timeout: float,
    max_redirects: int,
) -> list[dict[str, Any]]:
    uuids = [str(r["uuid"]) for r in rows if "uuid" in r and r["uuid"]]
    meta_by_id: dict[str, dict[str, Any]] = {}
    if uuids:
        meta_url = f"{meta_api.rstrip('/')}/signatures/find"
        diag = http_post_json_diag(
            meta_url,
            {"filter": {"where": {"id": {"inq": uuids[:500]}}}},
            timeout=timeout,
            max_redirects=max_redirects,
        )
        if diag.ok and isinstance(diag.payload, list):
            for rec in diag.payload:
                if isinstance(rec, dict) and "id" in rec:
                    meta_by_id[str(rec["id"])] = rec
    enriched: list[dict[str, Any]] = []
    for r in rows:
        uid = str(r["uuid"]) if "uuid" in r and r["uuid"] else ""
        meta_rec = meta_by_id[uid] if uid in meta_by_id else {}
        meta_sub = meta_rec["meta"] if "meta" in meta_rec and isinstance(meta_rec["meta"], dict) else {}
        pert_name = ""
        for k in ("pert_name", "pert_iname", "compound", "name"):
            if k in meta_sub and meta_sub[k]:
                pert_name = str(meta_sub[k])
                break
            if k in r and r[k]:
                pert_name = str(r[k])
                break
        cell_line = ""
        for k in ("cell_line", "cell_id", "cell_iname"):
            if k in meta_sub and meta_sub[k]:
                cell_line = str(meta_sub[k]).upper()
                break
            if k in r and r[k]:
                cell_line = str(r[k]).upper()
                break
        z_val = float("nan")
        for zk in ("z-sum", "z_sum", "z-down", "z_down", "z-up", "z_up", "score"):
            if zk in r and r[zk] is not None:
                try:
                    z_val = float(r[zk])
                    break
                except (TypeError, ValueError):
                    pass
        enriched.append(
            {
                "uuid": uid,
                "pert_name": pert_name,
                "cell_line": cell_line,
                "score": z_val,
            }
        )
    return enriched


def query_sigcom_dual_live(
    *,
    cns_up_entities: Sequence[str],
    cns_down_entities: Sequence[str],
    hepatic_up_entities: Sequence[str],
    data_api: str = DEFAULT_SIGCOM_DATA_API,
    meta_api: str = DEFAULT_SIGCOM_META_API,
    database: str = "l1000_cp",
    limit: int = 1000,
    timeout: float = 20.0,
    max_redirects: int = 3,
) -> SigComDualLiveOut:
    """Run two live SigCom LINCS queries (CNS efficacy ranktwosided + hepatic lipogenic rank)."""
    base = data_api.rstrip("/")
    cns_body = {
        "meta": {"$validator": "/dcic/signature-commons-schema/v6/meta/user_input/user_input.json"},
        "up_entities": list(cns_up_entities),
        "down_entities": list(cns_down_entities),
        "database": database,
        "limit": int(limit),
    }
    cns_diag: HttpPostDiag | None = None
    for suffix in ("/enrich/ranktwosided", "/enrich/ranktwosided/"):
        cns_diag = http_post_json_diag(
            f"{base}{suffix}", cns_body, timeout=timeout, max_redirects=max_redirects
        )
        if cns_diag.ok:
            break

    hep_body = {
        "meta": {"$validator": "/dcic/signature-commons-schema/v6/meta/user_input/user_input.json"},
        "entities": list(hepatic_up_entities),
        "database": database,
        "limit": int(limit),
    }
    hep_diag: HttpPostDiag | None = None
    for suffix in ("/enrich/rank", "/enrich/rank/"):
        hep_diag = http_post_json_diag(
            f"{base}{suffix}", hep_body, timeout=timeout, max_redirects=max_redirects
        )
        if hep_diag.ok:
            break

    cns_ok = cns_diag is not None and cns_diag.ok
    hep_ok = hep_diag is not None and hep_diag.ok
    cns_rows = (
        _hydrate_sigcom_metadata(
            _extract_result_rows(cns_diag.payload), meta_api=meta_api, timeout=timeout, max_redirects=max_redirects
        )
        if cns_ok and cns_diag is not None
        else []
    )
    hep_rows = (
        _hydrate_sigcom_metadata(
            _extract_result_rows(hep_diag.payload), meta_api=meta_api, timeout=timeout, max_redirects=max_redirects
        )
        if hep_ok and hep_diag is not None
        else []
    )
    n_neu = sum(1 for r in cns_rows if r["cell_line"] in NEURAL_CELL_LINES)
    n_hep_line = sum(1 for r in hep_rows if r["cell_line"] in HEPATIC_CELL_LINES)
    resolved = cns_diag.resolved_url if cns_diag is not None else base
    redirs = cns_diag.redirects if cns_diag is not None else 0
    note = (
        f"LIVE_SIGCOM_DUAL(cns={len(cns_rows)},hep={len(hep_rows)},neu={n_neu},"
        f"hep_lines={n_hep_line},redirs={redirs},url={resolved})"
        if (cns_ok or hep_ok)
        else f"SIGCOM_UNAVAILABLE(cns={cns_diag.error if cns_diag else 'none'},hep={hep_diag.error if hep_diag else 'none'})"
    )
    return SigComDualLiveOut(
        ok=bool(cns_ok or hep_ok),
        resolved_endpoint=resolved,
        redirects=redirs,
        cns_records=tuple(cns_rows),
        hepatic_records=tuple(hep_rows),
        n_cns_signatures=len(cns_rows),
        n_hepatic_signatures=len(hep_rows),
        n_neural_signatures=n_neu,
        n_hepatic_line_signatures=n_hep_line,
        diag_note=note,
    )


def match_pert_scores_to_agents(
    *,
    pillar_aliases: Mapping[str, Sequence[str]],
    cns_records: Sequence[Mapping[str, Any]],
    hepatic_records: Sequence[Mapping[str, Any]],
    benchmark_profiles: Mapping[str, tuple[float, float]] | None = None,
) -> list[AgentLiveScore]:
    """Match live SigCom L1000 signatures to candidate agents with strict row-level provenance."""
    out: list[AgentLiveScore] = []
    for agent, aliases in pillar_aliases.items():
        alias_set = {a.strip().lower() for a in aliases if a.strip()}
        alias_set.add(agent.strip().lower())
        cns_vals: list[float] = []
        n_neu = 0
        for rec in cns_records:
            pname = str(rec["pert_name"]).strip().lower() if "pert_name" in rec else ""
            if pname and any(a in pname or pname in a for a in alias_set):
                sc = float(rec["score"]) if "score" in rec else float("nan")
                if math.isfinite(sc):
                    cns_vals.append(sc)
                    if str(rec["cell_line"]).upper() in NEURAL_CELL_LINES if "cell_line" in rec else False:
                        n_neu += 1
        hep_vals: list[float] = []
        for rec in hepatic_records:
            pname = str(rec["pert_name"]).strip().lower() if "pert_name" in rec else ""
            if pname and any(a in pname or pname in a for a in alias_set):
                sc = float(rec["score"]) if "score" in rec else float("nan")
                if math.isfinite(sc):
                    hep_vals.append(sc)

        if cns_vals:
            cns_z = float(np.median(np.asarray(cns_vals, dtype=np.float64)))
            hep_z = float(np.median(np.asarray(hep_vals, dtype=np.float64))) if hep_vals else float("nan")
            prov = "LIVE_SIGCOM_L1000"
        elif benchmark_profiles is not None and agent in benchmark_profiles:
            cns_z, hep_z = benchmark_profiles[agent]
            prov = "BENCHMARK_FALLBACK"
        else:
            cns_z = float("nan")
            hep_z = float("nan")
            prov = "MISSING_NO_L1000_MATCH"

        out.append(
            AgentLiveScore(
                agent=agent,
                cns_efficacy_z=float(cns_z),
                hepatic_backfire_z=float(hep_z),
                n_cns_hits=len(cns_vals),
                n_neural_hits=n_neu,
                n_hepatic_hits=len(hep_vals),
                provenance=prov,
            )
        )
    return out


def aggregate_stack_live_scores(
    *,
    stack_name: str,
    components: Sequence[str],
    agent_scores: Mapping[str, AgentLiveScore],
    fallback_cns_z: float = float("nan"),
    fallback_hep_z: float = float("nan"),
) -> AgentLiveScore:
    """Aggregate constituent agent live scores into a multi-pillar stack composite score.

    Tags the stack ``LIVE_SIGCOM_COMPOSITE(k/m)`` when >= 1 component has live L1000
    coverage, preventing live empirical matches from being masked as pure benchmark fallback.
    """
    live_cns: list[float] = []
    live_hep: list[float] = []
    n_cns_hits = 0
    n_neu_hits = 0
    n_hep_hits = 0
    matched_components = 0

    for comp in components:
        if comp in agent_scores:
            sc = agent_scores[comp]
            if sc.provenance == "LIVE_SIGCOM_L1000" and math.isfinite(sc.cns_efficacy_z):
                matched_components += 1
                live_cns.append(sc.cns_efficacy_z)
                n_cns_hits += sc.n_cns_hits
                n_neu_hits += sc.n_neural_hits
                n_hep_hits += sc.n_hepatic_hits
                if math.isfinite(sc.hepatic_backfire_z):
                    live_hep.append(sc.hepatic_backfire_z)

    total_m = len(components)
    if matched_components > 0:
        cns_z = float(np.mean(np.asarray(live_cns, dtype=np.float64)))
        hep_z = float(np.mean(np.asarray(live_hep, dtype=np.float64))) if live_hep else fallback_hep_z
        prov = f"LIVE_SIGCOM_COMPOSITE({matched_components}/{total_m})"
    else:
        cns_z = fallback_cns_z
        hep_z = fallback_hep_z
        prov = "BENCHMARK_FALLBACK"

    return AgentLiveScore(
        agent=stack_name,
        cns_efficacy_z=cns_z,
        hepatic_backfire_z=hep_z,
        n_cns_hits=n_cns_hits,
        n_neural_hits=n_neu_hits,
        n_hepatic_hits=n_hep_hits,
        provenance=prov,
    )
