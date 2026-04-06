"""k-sensitivity analysis: metrics across a range of neighbourhood sizes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rqb.metrics import continuity, trustworthiness

if TYPE_CHECKING:
    import numpy.typing as npt


def k_sensitivity(
    x_high: npt.NDArray[Any], x_low: npt.NDArray[Any],
    k_values: list[int] | None = None,
) -> dict[str, list[int] | list[float]]:
    """Run trustworthiness and continuity across k values.

    Returns dict with keys: k_values, trustworthiness, continuity.
    """
    if k_values is None:
        n = x_high.shape[0]
        max_k = min(50, n - 1)
        k_values = list(range(5, max_k + 1, 5))
        if not k_values:
            k_values = [min(5, n - 1)]

    trust: list[float] = []
    cont: list[float] = []
    for k in k_values:
        trust.append(trustworthiness(x_high, x_low, k))
        cont.append(continuity(x_high, x_low, k))

    return {
        "k_values": k_values,
        "trustworthiness": trust,
        "continuity": cont,
    }
