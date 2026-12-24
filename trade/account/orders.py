"""Resolve persisted order requests to the exchange orders that actually filled."""

from trade.account.ledger import ZERO, number


def _resolve(db, key, symbol, client, order_id, quantity):
    # Conditional triggers can spawn orders with a new exchange ID and client ID.
    # Prefer an explicit parent-to-child link over a newer regular order row.
    record = db.execute(
        """SELECT order_id,json_extract(payload,'$.status'),
                  json_extract(payload,'$.filled_quantity') FROM archive
           WHERE venue=? AND account_id=? AND symbol=? AND client_order_id=?
             AND stream IN ('conditional_orders','orders')
           ORDER BY (stream='conditional_orders' AND json_extract(payload,'$.status')='triggered') DESC,
                    updated_ms DESC LIMIT 1""",
        (*key, symbol, client),
    ).fetchone()
    terminal = None
    if record:
        child, state, filled = record
        if child and child != "0" and (not order_id or state in ("triggered", "filled")):
            order_id = child
        terminal = state, filled
    if order_id:
        child_state = db.execute(
            """SELECT json_extract(payload,'$.status'),json_extract(payload,'$.filled_quantity')
               FROM archive WHERE venue=? AND account_id=? AND symbol=? AND order_id=? AND stream='orders'""",
            (*key, symbol, order_id),
        ).fetchone()
        terminal = child_state or terminal
        rows = db.execute(
            """SELECT json_extract(payload,'$.quantity') FROM archive
               WHERE venue=? AND account_id=? AND symbol=? AND order_id=? AND stream='fills'""",
            (*key, symbol, order_id),
        )
        executed = sum((number(size) for size, in rows), ZERO)
    else:
        executed = ZERO
    if executed > quantity:
        raise ValueError(f"Executed quantity exceeds the recorded order size for {client}")
    complete = executed == quantity or (
        terminal is not None
        and terminal[0] in ("filled", "canceled", "cancelled", "expired", "expired_in_match", "rejected", "failed")
        and executed == number(terminal[1])
    )
    return order_id, "done" if complete else "pending"


def reconcile_orders(db, key, active, rebuild):
    owners = {}
    pending = set()
    orders = db.execute(
        """SELECT client_id,strategy_id,symbol,role,side,order_id,status,quantity
           FROM order_ownership WHERE venue=? AND account_id=? AND (status!='done' OR ?)""",
        (*key, rebuild),
    ).fetchall()
    known = {(symbol, cid) for cid, _, symbol, _, _, _, status, _ in orders if status != "done"}
    unknown = active.keys() - known
    if unknown:
        raise ValueError(f"Unowned pending orders on {key}: {unknown}")
    for cid, sid, symbol, role, side, oid, status, quantity in orders:
        if status != "done":
            current = active.get((symbol, cid))
            if current and role in ("sl", "tp"):
                if oid and current != oid:
                    raise ValueError(f"Order identity changed for {cid}")
                oid, status = current, "active"
            else:
                oid, status = _resolve(db, key, symbol, cid, oid or current, number(quantity))
                if status == "pending":
                    pending.add(sid)
            db.execute(
                """UPDATE order_ownership SET order_id=?,status=?
                   WHERE venue=? AND account_id=? AND client_id=?""",
                (oid, status, *key, cid),
            )
        if oid:
            identity = sid, side, role
            if owners.setdefault((symbol, oid), identity) != identity:
                raise ValueError(f"Conflicting ownership for {symbol} order {oid}")
    return owners, pending
