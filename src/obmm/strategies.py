"""Quoting strategies for the market-making simulation.

Every strategy implements ``quote(t, mid, inventory) -> (bid, ask)``, where
either side may be ``None`` to mean "do not quote this side".
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol


class Strategy(Protocol):
    name: str

    def quote(self, t: float, mid: float, inventory: int) -> tuple[float | None, float | None]: ...


@dataclass
class SymmetricQuoter:
    """Quote a fixed spread centred on the mid, ignoring inventory."""

    spread: float
    name: str = "symmetric"

    def quote(self, t: float, mid: float, inventory: int) -> tuple[float | None, float | None]:
        half = self.spread / 2
        return mid - half, mid + half


@dataclass
class InventoryLimitQuoter:
    """Symmetric quoter that stops quoting the side that would breach ``max_inventory``.

    Fills are one unit each, so pulling the bid at ``inventory >= max_inventory``
    (and the ask at ``inventory <= -max_inventory``) keeps |inventory| bounded.
    """

    spread: float
    max_inventory: int
    name: str = "symmetric+limit"

    def quote(self, t: float, mid: float, inventory: int) -> tuple[float | None, float | None]:
        half = self.spread / 2
        bid = mid - half if inventory < self.max_inventory else None
        ask = mid + half if inventory > -self.max_inventory else None
        return bid, ask


@dataclass
class AvellanedaStoikov:
    """Inventory-aware quoter from Avellaneda & Stoikov (2008).

    Reservation price:  r = s - q * gamma * sigma^2 * (T - t)
    Optimal spread:     gamma * sigma^2 * (T - t) + (2 / gamma) * ln(1 + gamma / k)
    Quotes are placed symmetrically around r, not around the mid. Long
    inventory (q > 0) pushes both quotes down, making a sell more likely.
    """

    gamma: float
    sigma: float
    k: float
    horizon: float
    name: str = "avellaneda-stoikov"

    def reservation_price(self, t: float, mid: float, inventory: int) -> float:
        return mid - inventory * self.gamma * self.sigma**2 * (self.horizon - t)

    def optimal_spread(self, t: float) -> float:
        tau = self.horizon - t
        return self.gamma * self.sigma**2 * tau + (2 / self.gamma) * math.log(1 + self.gamma / self.k)

    def quote(self, t: float, mid: float, inventory: int) -> tuple[float | None, float | None]:
        r = self.reservation_price(t, mid, inventory)
        half = self.optimal_spread(t) / 2
        return r - half, r + half

    def average_spread(self) -> float:
        """Time-average of the optimal spread over [0, T]; used to size the naive quoter."""
        return self.gamma * self.sigma**2 * self.horizon / 2 + (2 / self.gamma) * math.log(
            1 + self.gamma / self.k
        )
