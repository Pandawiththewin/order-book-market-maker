import random

import pytest

from obmm.order_book import OrderBook, OrderBookError, Side, UnknownOrderError


def test_empty_book():
    book = OrderBook()
    assert book.best_bid() is None and book.best_ask() is None
    assert book.spread() is None and book.mid() is None
    assert len(book) == 0


def test_resting_orders_set_best_prices_and_depth():
    book = OrderBook()
    book.submit_limit(Side.BUY, 99, 5)
    book.submit_limit(Side.BUY, 98, 7)
    book.submit_limit(Side.BUY, 99, 3)
    book.submit_limit(Side.SELL, 101, 4)
    book.submit_limit(Side.SELL, 102, 6)
    assert book.best_bid() == 99 and book.best_ask() == 101
    assert book.spread() == 2 and book.mid() == 100
    assert book.depth(5) == {"bids": [(99, 8), (98, 7)], "asks": [(101, 4), (102, 6)]}
    assert book.depth(1) == {"bids": [(99, 8)], "asks": [(101, 4)]}


def test_price_time_priority_within_level():
    book = OrderBook()
    a = book.submit_limit(Side.SELL, 100, 5).order_id
    b = book.submit_limit(Side.SELL, 100, 5).order_id
    c = book.submit_limit(Side.SELL, 100, 5).order_id
    res = book.submit_market(Side.BUY, 7)
    assert [(t.maker_id, t.qty) for t in res.trades] == [(a, 5), (b, 2)]
    assert book.get_order(b).qty == 3
    # b keeps its place ahead of c after a partial fill
    res = book.submit_market(Side.BUY, 4)
    assert [(t.maker_id, t.qty) for t in res.trades] == [(b, 3), (c, 1)]


def test_better_price_beats_earlier_time():
    book = OrderBook()
    early = book.submit_limit(Side.BUY, 99, 5).order_id
    better = book.submit_limit(Side.BUY, 100, 5).order_id
    res = book.submit_limit(Side.SELL, 99, 6)
    assert [(t.maker_id, t.price, t.qty) for t in res.trades] == [(better, 100, 5), (early, 99, 1)]


def test_partial_fill_across_levels_and_rest_remainder():
    book = OrderBook()
    book.submit_limit(Side.SELL, 100, 3)
    book.submit_limit(Side.SELL, 101, 3)
    book.submit_limit(Side.SELL, 103, 3)
    res = book.submit_limit(Side.BUY, 102, 10)
    assert [(t.price, t.qty) for t in res.trades] == [(100, 3), (101, 3)]
    assert res.filled_qty == 6 and res.resting_qty == 4
    assert book.best_bid() == 102 and book.best_ask() == 103
    assert book.volume_at(Side.BUY, 102) == 4


def test_trade_price_is_resting_order_price():
    book = OrderBook()
    book.submit_limit(Side.BUY, 95, 10)
    res = book.submit_limit(Side.SELL, 90, 4)  # aggressive seller, crosses deeply
    assert all(t.price == 95 for t in res.trades)
    assert res.trades[0].taker_side is Side.SELL


def test_market_order_sweeps_and_drops_remainder():
    book = OrderBook()
    for price in (100, 101, 102):
        book.submit_limit(Side.SELL, price, 2)
    res = book.submit_market(Side.BUY, 10)
    assert [t.price for t in res.trades] == [100, 101, 102]
    assert res.filled_qty == 6 and res.cancelled_qty == 4 and res.resting_qty == 0
    assert book.best_ask() is None and len(book) == 0


def test_market_order_on_empty_side():
    book = OrderBook()
    res = book.submit_market(Side.SELL, 5)
    assert res.trades == [] and res.cancelled_qty == 5


def test_cancel_removes_order_and_level():
    book = OrderBook()
    a = book.submit_limit(Side.BUY, 99, 5).order_id
    b = book.submit_limit(Side.BUY, 98, 5).order_id
    assert book.cancel(a) == 5
    assert book.best_bid() == 98
    assert a not in book and b in book
    with pytest.raises(UnknownOrderError):
        book.cancel(a)  # already cancelled


def test_cancelled_order_is_skipped_during_matching():
    book = OrderBook()
    a = book.submit_limit(Side.SELL, 100, 5).order_id
    b = book.submit_limit(Side.SELL, 100, 5).order_id
    book.cancel(a)
    assert book.volume_at(Side.SELL, 100) == 5
    res = book.submit_market(Side.BUY, 5)
    assert [t.maker_id for t in res.trades] == [b]


def test_cancel_of_filled_order_is_rejected():
    book = OrderBook()
    a = book.submit_limit(Side.SELL, 100, 5).order_id
    book.submit_market(Side.BUY, 5)
    with pytest.raises(UnknownOrderError):
        book.cancel(a)


def test_level_can_be_recreated_after_being_emptied():
    book = OrderBook()
    a = book.submit_limit(Side.BUY, 100, 1).order_id
    book.cancel(a)
    book.submit_limit(Side.BUY, 100, 2)
    assert book.best_bid() == 100 and book.volume_at(Side.BUY, 100) == 2


@pytest.mark.parametrize("qty", [0, -1, 1.5, True, "3"])
def test_bad_quantity_rejected(qty):
    book = OrderBook()
    with pytest.raises(OrderBookError):
        book.submit_limit(Side.BUY, 100, qty)
    with pytest.raises(OrderBookError):
        book.submit_market(Side.BUY, qty)


@pytest.mark.parametrize("price", [0, -5, 100.5])
def test_bad_price_rejected(price):
    with pytest.raises(OrderBookError):
        OrderBook().submit_limit(Side.BUY, price, 1)


def test_duplicate_order_id_rejected():
    book = OrderBook()
    book.submit_limit(Side.BUY, 100, 1, order_id=42)
    with pytest.raises(OrderBookError):
        book.submit_limit(Side.SELL, 105, 1, order_id=42)


def test_random_flow_invariants():
    """Fuzz: book never crossed, and quantity is conserved through every operation."""
    rng = random.Random(7)
    book = OrderBook()
    submitted = traded = cancelled = dropped = 0
    live: list[int] = []
    for _ in range(20_000):
        r = rng.random()
        if r < 0.6:
            side = rng.choice((Side.BUY, Side.SELL))
            price = rng.randint(90, 110)
            qty = rng.randint(1, 20)
            res = book.submit_limit(side, price, qty)
            submitted += qty
            traded += res.filled_qty
            if res.resting_qty:
                live.append(res.order_id)
            for t in res.trades:
                # trades happen at the maker's price, never worse than the taker's limit
                assert (t.price <= price) if side is Side.BUY else (t.price >= price)
        elif r < 0.85 and live:
            oid = live.pop(rng.randrange(len(live)))
            if oid in book:
                cancelled += book.cancel(oid)
        else:
            qty = rng.randint(1, 30)
            res = book.submit_market(rng.choice((Side.BUY, Side.SELL)), qty)
            submitted += qty
            traded += res.filled_qty
            dropped += res.cancelled_qty
        bid, ask = book.best_bid(), book.best_ask()
        assert bid is None or ask is None or bid < ask
        # each traded lot consumes one lot from the taker and one from a maker
        assert submitted == 2 * traded + book.total_resting_qty() + cancelled + dropped
    assert traded > 0 and cancelled > 0
