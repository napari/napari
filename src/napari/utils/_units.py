"""Units utilities."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

import numpy as np
import pint

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt

# define preferred scale bar values
PREFERRED_VALUES = [
    1,
    2,
    5,
    10,
    15,
    20,
    25,
    50,
    75,
    100,
    125,
    150,
    200,
    500,
    750,
]


PREFERRED_TICK_VALUES = [1, 1.5, 2, 2.5, 3, 4, 5, 7.5]


def _generate_ticks(
    base: Decimal, exp: int, min_value: Decimal, max_value: Decimal
) -> np.ndarray:
    step = base * Decimal(10) ** exp

    # ignore typing because checkers are not happy with numpy and Decimal
    tick_min = np.ceil(min_value / step) * step  # pyrefly: ignore [no-matching-overload]
    tick_max = np.floor(max_value / step) * step  # pyrefly: ignore [no-matching-overload]

    # actually generate ticks with the given step
    return np.arange(tick_min, tick_max + step, step).astype(float)  # pyrefly: ignore [no-matching-overload]


def compute_nice_ticks(
    min_value: float, max_value: float, target_ticks: int = 5
) -> tuple[np.ndarray, int]:
    """Compute round tick values spanning a range.

    Parameters
    ----------
    min_value : float
        Lower bound of the range the ticks should span.
    max_value : float
        Upper bound of the range the ticks should span.
    target_ticks : int, optional
        Desired number of ticks, by default 5. The actual number may
        differ, since ticks are restricted to round values.

    Returns
    -------
    ticks : np.ndarray
        The tick values.
    decimals : int
        Decimal places needed to show the ticks exactly.
    """
    best_ticks = np.empty(0, float)
    best_decimals = 0

    if min_value == max_value:
        return best_ticks, best_decimals

    # Decimal needed for small values float imprecision
    # we need to convert to str first, otherwise Decimal just takes the
    # literal float value, imprecision and all
    minv = Decimal(str(min_value))
    maxv = Decimal(str(max_value))

    span = maxv - minv
    ideal_step = span / (target_ticks - 1)

    # ignore typing because checkers are not happy with numpy and Decimal
    ideal_exponent = int(np.floor(np.log10(ideal_step)))  # pyrefly: ignore [no-matching-overload]
    exp_candidates = range(ideal_exponent - 1, ideal_exponent + 2)

    for exp in exp_candidates:
        for base in PREFERRED_TICK_VALUES:
            ticks = _generate_ticks(Decimal(base), exp, minv, maxv)

            # get number of ticks closer to target_ticks
            if abs(len(ticks) - target_ticks) <= abs(
                len(best_ticks) - target_ticks
            ):
                best_ticks = ticks
                # ticks are multiples of the step, so the step's last
                # significant digit is the precision every tick needs
                # (e.g. 0.75 -> 2)
                step = Decimal(base) * Decimal(10) ** exp
                exponent = step.normalize().as_tuple().exponent
                best_decimals = max(0, -int(exponent))

    return best_ticks, best_decimals


def units_conversion_factors(
    layer_units: Sequence[pint.Unit],
    world_units: Sequence[pint.Unit] | None,
) -> npt.NDArray:
    """Return per-axis factors converting lengths from layer to world units,
    e.g if the later is in um and the former in mm.
    """
    if world_units is None:
        # World units can be None if layers have disagreeing units.
        # Return 1s for now...
        return np.ones(len(layer_units))

    reg = pint.get_application_registry()

    factors = [
        reg.get_base_units(layer_unit)[0] / reg.get_base_units(world_unit)[0]
        for world_unit, layer_unit in zip(
            world_units[-len(layer_units) :], layer_units, strict=True
        )
    ]
    return np.array(factors)
