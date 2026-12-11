"""@claim decorator binding public functions to claims/register.yaml (ADR-004, ADR-005)."""

from __future__ import annotations

from typing import Callable, TypeVar

from enter_core.claims.registry import REGISTRY, ClaimStatus

F = TypeVar("F", bound=Callable[..., object])


def claim(claim_id: str) -> Callable[[F], F]:
    """Attach a verified ClaimEntry to a public enter_core function."""
    entry = REGISTRY.require(claim_id)

    def deco(fn: F) -> F:
        if entry.status is ClaimStatus.EXPERIMENTAL and not fn.__module__.startswith(
            "enter_core.experimental"
        ):
            raise ImportError(
                f"Claim {claim_id} is EXPERIMENTAL but lives in {fn.__module__} "
                "(outside enter_core.experimental)."
            )
        setattr(fn, "__enter_claim__", entry)
        return fn

    return deco
