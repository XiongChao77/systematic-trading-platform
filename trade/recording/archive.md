# Strategy history

The live runner uses one `history.sqlite3` in its output directory. Start the
runner with the intended configuration to register the account ownership periods.
Every enabled USDT futures account is collected once per venue. Account identity
remains on each record for reconciliation. Query by `strategy_id` across sources.

For managed crypto accounts, the [logical ledger](../VENUE_ARCHITECTURE.md)
attributes fills and fees to strategies, computes profit from each entry cost
and provides the realized report and strategy NAV. Account snapshots remain
available for reconciliation. A shared account has no independent exchange
wallet balance for any of its strategies.

## Collection

The read-only clients in `trade/venue/live/<venue>/history.py` handle signing,
pagination, API field names and conversion to `history_records.Record`. Bitget
uses Classic USDT futures, Binance uses USD-M USDT contracts and Bybit uses
Unified USDT linear contracts. Binance queries orders and trades by configured
symbol and symbols observed in income history. Use dedicated USDT accounts.
Other wallet activity can affect cash balances and invalidate reconciliation.

The runner captures the previous day's equity during the first UTC minute.
After that window it syncs history and account snapshots. A start later in the
day runs the sync immediately. The initial request covers up to 90 days, subject
to the source's retention and order visibility. Subsequent runs overlap one day
to refresh late records. Each successful page window and its checkpoint commit
together. An error prevents advancement past the failed window. Check
`coverage_gaps` for missed retention windows. Exchange data can be missing even
when a request succeeds.

Run a manual sync or produce a report from the repository root with these commands.

```bash
directory=../quant_output/live_runner/runner-main
.venv/bin/python -m trade.recording.archive \
    --config ../LiveTrading/live_config.json \
    --db "$directory/history.sqlite3" \
    --trace-dir "$directory/execution_traces"

.venv/bin/python -m trade.recording.history_report \
    --db "$directory/history.sqlite3" --timezone UTC \
    --csv "$directory/daily_realized_nav.csv"
```

Use `--snapshots-only` to capture just equity and open positions. Use
`--overlap-days` to request a longer refresh. Reports accept repeated
`--strategy-id` arguments, `--start` and `--end`.

## Stored values

| Stream | Normalized content |
| --- | --- |
| bills | Asset, trade, fee, funding or transfer classification, signed amount and fee, optional cash balance and trade ID |
| orders | Side, position side, type, status, size, price and fill totals |
| conditional_orders | Order fields, trigger price, source and executed order identifiers |
| fills | Trade and order IDs, direction, price, quantity, turnover, liquidity, signed fees and realized PnL |
| equity | USDT equity, wallet balance, unrealized PnL and available balance when supplied |
| positions | Instrument, direction, quantity, entry and mark prices, unrealized PnL, leverage and liquidation price when supplied |

Amounts are decimal strings. Times are UTC milliseconds. The database stores the
common fields without the complete provider response. The original transaction
IDs and source coordinates support reconciliation. The wallet change is
`amount + fee`. Fees on fills describe execution costs and are not booked again.
A missing realized PnL can be resolved from a unique matching trade bill.
Wallet snapshots anchor sources without per-event balances. The realized report
adjusts transfers and source balance changes and rejects unknown USDT bill types,
incomplete coverage or ambiguous shared balances. Daily equity points show
observed capital, including deposits and withdrawals.

The `local_trace` table imports the execution journals. The `fill_analysis`,
`execution_analysis`, `fill_execution_links` and `equity_analysis` views expose
normalized records. The archive contains private account data. Use SQLite's
backup API to copy a running WAL database.
