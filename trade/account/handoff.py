"""Gradual Binance handoff between two independently reconciled wallets."""

from contextlib import closing, nullcontext
from dataclasses import replace
from pathlib import Path

from trade.account.ledger import ZERO
from trade.account.migration import apply, prepare
from trade.recording.history import connect, initialize_history
from trade.venue.live.account_identity import resolve_crypto_account_id


def resolve_routes(directory, specs):
    """Recover the actual routing before constructing any live adapters."""
    requested = [s for s in specs if getattr(s, "migrate_from", None)]
    path = Path(directory) / "history.sqlite3"
    if not path.exists():
        if requested:
            raise ValueError("Binance migration requires an existing runner ledger")
        return specs, {}
    targets = {}
    active = {}
    with closing(connect(path)) as db:
        initialize_history(db)
        pending = {sid: (old, new) for sid, old, new in db.execute("SELECT * FROM binance_handoffs")}
        for spec in requested:
            sid = spec.strategy_id
            old = resolve_crypto_account_id("binance", spec.migrate_from)
            new = spec.account_id
            if old == new or spec.venue_config.venue != "binance":
                raise ValueError(f"Expected distinct Binance accounts for {sid}")
            route = db.execute(
                """SELECT l.account_id FROM logical_accounts l JOIN configured_accounts c
                   USING(strategy_id,venue,account_id)
                   WHERE l.strategy_id=? AND l.venue='binance' AND c.until_ms IS NULL""", (sid,)
            ).fetchone()
            if route == (new,) and db.execute(
                """SELECT source_account,target_account FROM account_migrations
                   WHERE strategy_id=? AND source_venue='binance' AND target_venue='binance'
                   ORDER BY cutover_ms DESC LIMIT 1""", (sid,)
            ).fetchone() == (old, new):
                continue
            if route != (old,) or pending.pop(sid, (old, new)) != (old, new):
                raise ValueError(f"Unexpected Binance migration route for {sid}")
            if db.execute(
                "SELECT 1 FROM account_migrations WHERE strategy_id=? AND source_venue='binance' AND source_account=?",
                (sid, new),
            ).fetchone():
                raise ValueError(f"Cannot return to a previous Binance wallet for {sid}")
            active[sid] = replace(
                spec, venue_config=replace(spec.venue_config, path=spec.migrate_from),
                account_id=old, bnb_reserve=spec.source_bnb_reserve,
            )
            targets[sid] = spec
        if pending:
            raise ValueError(f"Missing pending Binance migrations for {sorted(pending)}")
        if len({(active[sid].account_id, spec.account_id) for sid, spec in targets.items()}) > 1:
            raise ValueError("Configure one Binance wallet pair per migration")
    return [active.get(s.strategy_id, s) for s in specs], targets


class BinanceHandoff:
    def __init__(self, source, target, standby):
        self.source = source
        self.target = target
        self.standby = standby
        source.draining.update(standby)
        with closing(connect(source.path)) as db, db:
            db.executemany(
                "INSERT OR IGNORE INTO binance_handoffs VALUES (?,?,?)",
                [(sid, source.key[1], target.key[1]) for sid in standby],
            )

    def ready(self):
        source = self.source
        return [
            sid for sid in self.standby
            if sid not in source.pending and not source.accounts[sid].quantity
            and not source.accounts[sid].pending_fees
        ]

    def advance(self, window=None):
        """Reconcile each wallet separately, then commit only between execution batches."""
        source, target = self.source, self.target
        with source.lock:
            if not self.ready():
                return
        with target.lock:
            target.refresh()
            if min(target.unallocated, target.available_margin) <= ZERO:
                target.logger.warning("Binance handoff awaiting destination funding | account=%s", target.key[1])
                return
            checked = target.updated
        with source.lock:
            source.refresh()
            settled = source.updated
        with source.lock, target.lock, (window() if window else nullcontext(True)) as idle:
            if not idle or checked != target.updated or settled != source.updated:
                return
            if any(
                not m.reconciled or m.pending or (m.events and (not m.events.connected or not m.events.queue.empty()))
                for m in (source, target)
            ):
                return
            if any(a.pending_fees for a in target.accounts.values()):
                return
            self._commit()

    def _commit(self):
        source, target = self.source, self.target
        with closing(connect(source.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if any(m._revision(db) != m.revision for m in (source, target)):
                return
            if db.execute(
                "SELECT 1 FROM bnb_reserve WHERE account_id IN (?,?) AND pending_quote IS NOT NULL",
                (source.key[1], target.key[1]),
            ).fetchone():
                return
            available = min(target.unallocated, target.available_margin)
            items = []
            for sid in self.ready():
                account = source.accounts[sid]
                if account.balance <= ZERO or account.balance > available:
                    source.logger.warning("Binance handoff awaiting capital | strategy_id=%s", sid)
                    continue
                if db.execute(
                    "SELECT 1 FROM order_ownership WHERE strategy_id=? AND status!='done'", (sid,)
                ).fetchone():
                    continue
                pipeline = source.pipelines[sid]
                item = prepare(db, sid, account.symbol, source.key, target.key, {
                    "initial_balance": account.initial, "start_time": pipeline.start_time,
                })
                if item.migrated or item.through != source.through:
                    raise ValueError(f"Stale Binance handoff for {sid}")
                items.append(item)
                available -= item.balance
            if not items:
                return
            apply(db, items, target.unallocated, incremental=True)
            db.executemany("DELETE FROM binance_handoffs WHERE strategy_id=?",
                           [(item.strategy_id,) for item in items])
            amount = sum(item.balance for item in items)
            for manager, delta in ((source, amount), (target, -amount)):
                db.execute(
                    "INSERT OR REPLACE INTO account_reconciliation VALUES (?,?,?,?,?)",
                    (*manager.key, manager.through, str(manager.real_equity), str(manager.unallocated + delta)),
                )
        # Both account workers are locked until the committed routes are installed.
        for item in items:
            sid = item.strategy_id
            pipeline = source.pipelines.pop(sid)
            destination = self.standby.pop(sid)
            # A dashboard read may still hold the old venue reference.
            pipeline.venue.settled_account = source.accounts[sid]
            target.accounts[sid] = source.accounts.pop(sid)
            target.baselines[sid] = source.baselines.pop(sid)
            target.pipelines[sid] = pipeline
            target.start = min(target.start, item.through + 1)
            pipeline.spec = destination.spec
            pipeline.venue = destination.venue
            source.prices.pop(sid, None)
            source.draining.remove(sid)
        source.unallocated += amount
        target.unallocated -= amount
        if not source.accounts:
            source.bnb.enabled = False
        source.logger.info(
            "Binance handoff committed | source=%s target=%s strategies=%s remaining=%d",
            source.key[1], target.key[1], [i.strategy_id for i in items], len(self.standby),
        )
