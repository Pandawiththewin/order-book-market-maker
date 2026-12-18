"""A limit order book matching engine with price-time priority.

Prices are integer ticks and quantities are integer lots, so there is no
floating-point rounding anywhere in the matching logic.

Data structures
---------------
* ``self._levels[side]``: dict of price -> PriceLevel. A PriceLevel holds a
  FIFO deque of resting orders plus the total live quantity at that price.
* ``self._heaps[side]``: a binary heap of the prices that have a level
  (bids stored negated so both heaps are min-heaps). Prices whose level has
  been emptied are removed lazily the next time the top of the heap is read.
* ``self._orders``: dict of order id -> Order for every resting order, which
  makes cancel O(1): the order is flagged as cancelled and its quantity is
  subtracted from the level. The dead entry is dropped from the deque when it
  reaches the front during matching (lazy deletion).

Complexity: limit/market orders are O(log L + F) where L is the number of
price levels and F the number of fills; cancel is O(1) unless it empties a
level, in which case removing the price is amortised O(log L).
"""

from __future__ import annotations

import heapq
import itertools
from collections import deque
from dataclasses import dataclass, field
from enum import Enum


class Side(Enum):
    BUY = "buy"
    SELL = "sell"

    @property
    def opposite(self) -> "Side":
        return Side.SELL if self is Side.BUY else Side.BUY


class OrderBookError(ValueError):
    """Raised for invalid orders (bad quantity/price, duplicate id)."""


class UnknownOrderError(KeyError):
    """Raised when cancelling an order id that is not resting in the book."""


@dataclass(slots=True)
class Order:
    order_id: int
    side: Side
    price: int
    qty: int  # remaining quantity
    seq: int  # arrival sequence number (time priority)
    cancelled: bool = False


@dataclass(frozen=True, slots=True)
class Trade:
    taker_id: int
    maker_id: int
    taker_side: Side
    price: int  # always the resting (maker) order's price
    qty: int


@dataclass(slots=True)
class SubmitResult:
    order_id: int
    trades: list[Trade] = field(default_factory=list)
    filled_qty: int = 0
    resting_qty: int = 0  # quantity left on the book (0 for market orders)
    cancelled_qty: int = 0  # unfilled market-order quantity that was dropped


@dataclass(slots=True)
class PriceLevel:
    orders: deque = field(default_factory=deque)
    total_qty: int = 0
    live_count: int = 0


def _validate_qty(qty: int) -> None:
    if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
        raise OrderBookError(f"quantity must be a positive integer, got {qty!r}")


def _validate_price(price: int) -> None:
    if not isinstance(price, int) or isinstance(price, bool) or price <= 0:
        raise OrderBookError(f"price must be a positive integer tick, got {price!r}")


class OrderBook:
    def __init__(self) -> None:
        self._levels: dict[Side, dict[int, PriceLevel]] = {Side.BUY: {}, Side.SELL: {}}
        self._heaps: dict[Side, list[int]] = {Side.BUY: [], Side.SELL: []}
        self._orders: dict[int, Order] = {}
        self._seq = itertools.count()
        self._next_id = itertools.count(1)
        self._used_ids: set[int] = set()

    # ------------------------------------------------------------------ queries
    def best_price(self, side: Side) -> int | None:
        heap = self._heaps[side]
        levels = self._levels[side]
        while heap:
            key = heap[0]
            price = -key if side is Side.BUY else key
            if price in levels:
                return price
            heapq.heappop(heap)  # stale: level was emptied earlier
        return None

    def best_bid(self) -> int | None:
        return self.best_price(Side.BUY)

    def best_ask(self) -> int | None:
        return self.best_price(Side.SELL)

    def spread(self) -> int | None:
        bid, ask = self.best_bid(), self.best_ask()
        return None if bid is None or ask is None else ask - bid

    def mid(self) -> float | None:
        bid, ask = self.best_bid(), self.best_ask()
        return None if bid is None or ask is None else (bid + ask) / 2

    def volume_at(self, side: Side, price: int) -> int:
        level = self._levels[side].get(price)
        return 0 if level is None else level.total_qty

    def depth(self, n_levels: int = 5) -> dict[str, list[tuple[int, int]]]:
        """Top ``n_levels`` of each side as (price, total quantity), best first."""
        bids = sorted(self._levels[Side.BUY].items(), key=lambda kv: -kv[0])[:n_levels]
        asks = sorted(self._levels[Side.SELL].items(), key=lambda kv: kv[0])[:n_levels]
        return {
            "bids": [(p, lvl.total_qty) for p, lvl in bids],
            "asks": [(p, lvl.total_qty) for p, lvl in asks],
        }

    def total_resting_qty(self, side: Side | None = None) -> int:
        sides = (Side.BUY, Side.SELL) if side is None else (side,)
        return sum(lvl.total_qty for s in sides for lvl in self._levels[s].values())

    def get_order(self, order_id: int) -> Order | None:
        return self._orders.get(order_id)

    def __len__(self) -> int:
        return len(self._orders)

    def __contains__(self, order_id: int) -> bool:
        return order_id in self._orders

    # ---------------------------------------------------------------- commands
    def submit_limit(
        self, side: Side, price: int, qty: int, order_id: int | None = None
    ) -> SubmitResult:
        """Match against the opposite side, then rest any remainder at ``price``."""
        _validate_price(price)
        _validate_qty(qty)
        oid = self._assign_id(order_id)
        result = SubmitResult(order_id=oid)
        remaining = self._match(side, qty, price, oid, result)
        if remaining > 0:
            self._rest(Order(oid, side, price, remaining, next(self._seq)))
            result.resting_qty = remaining
        return result

    def submit_market(self, side: Side, qty: int, order_id: int | None = None) -> SubmitResult:
        """Immediate-or-cancel at any price. Unfilled quantity is dropped."""
        _validate_qty(qty)
        oid = self._assign_id(order_id)
        result = SubmitResult(order_id=oid)
        remaining = self._match(side, qty, None, oid, result)
        result.cancelled_qty = remaining
        return result

    def cancel(self, order_id: int) -> int:
        """Cancel a resting order. Returns the quantity that was removed."""
        order = self._orders.pop(order_id, None)
        if order is None:
            raise UnknownOrderError(order_id)
        level = self._levels[order.side][order.price]
        order.cancelled = True
        level.total_qty -= order.qty
        level.live_count -= 1
        if level.live_count == 0:
            del self._levels[order.side][order.price]  # heap entry goes stale
        removed, order.qty = order.qty, 0
        return removed

    # ---------------------------------------------------------------- internals
    def _assign_id(self, order_id: int | None) -> int:
        if order_id is None:
            order_id = next(self._next_id)
            while order_id in self._used_ids:
                order_id = next(self._next_id)
        elif order_id in self._used_ids:
            raise OrderBookError(f"duplicate order id {order_id}")
        self._used_ids.add(order_id)
        return order_id

    def _rest(self, order: Order) -> None:
        levels = self._levels[order.side]
        level = levels.get(order.price)
        if level is None:
            level = levels[order.price] = PriceLevel()
            key = -order.price if order.side is Side.BUY else order.price
            heapq.heappush(self._heaps[order.side], key)
        level.orders.append(order)
        level.total_qty += order.qty
        level.live_count += 1
        self._orders[order.order_id] = order

    def _match(
        self, side: Side, qty: int, limit: int | None, taker_id: int, result: SubmitResult
    ) -> int:
        """Fill ``qty`` against the opposite side. Returns the unfilled quantity."""
        book_side = side.opposite
        levels = self._levels[book_side]
        remaining = qty
        while remaining > 0:
            best = self.best_price(book_side)
            if best is None:
                break
            if limit is not None and (
                (side is Side.BUY and best > limit) or (side is Side.SELL and best < limit)
            ):
                break
            level = levels[best]
            queue = level.orders
            while remaining > 0 and queue:
                maker = queue[0]
                if maker.cancelled:
                    queue.popleft()
                    continue
                fill = min(remaining, maker.qty)
                maker.qty -= fill
                level.total_qty -= fill
                remaining -= fill
                result.trades.append(Trade(taker_id, maker.order_id, side, best, fill))
                if maker.qty == 0:
                    queue.popleft()
                    level.live_count -= 1
                    del self._orders[maker.order_id]
            if level.live_count == 0:
                del levels[best]
        result.filled_qty = qty - remaining
        return remaining
