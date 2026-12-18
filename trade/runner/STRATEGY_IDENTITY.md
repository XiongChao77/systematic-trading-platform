# Live strategy identity

Configure a unique, permanent `strategy_id` on every entry of the `strategy`
array, including disabled entries. Use letters, digits, underscores, dots and
hyphens, starting with a letter, digit or underscore. Never recycle an ID.
Multiple strategies may use the same model. Keep the ID and runner directory
when changing models. Crypto accounts and symbols stay bound to the ledger.

Omit `account_id` from the configuration. Use the same credential directory
for strategies sharing a crypto account. Trading and history resolve the
internal account identifier from the API key. A change of key requires
checking the ledger binding before restart. cTrader resolves the account
through its configured trader login.

The runner uses this key for initial balance and start time in `initial.json`,
prediction columns, schema 5 execution journals, monitoring, and UI routes.
The runner process has its own session ID. Exchange routing uses the actual account. Crypto sizing uses the logical
account. cTrader uses its resolved API account. Keep
`order_owners.json` with the data to preserve existing exchange labels.

## History

The runner directory contains `history.sqlite3`, `strategy_curves.json` and
`portfolio_performance.json`. The existing `configured_accounts` table records
source ownership periods. A switch closes the previous period at startup.
Before switching, settle open orders and positions and sync the old source.
Keep the same reporting currency and transfer the strategy capital separately.
Daily observations show actual equity and include changes to deposited capital.

Use `strategy_id` to select rows in `archive`, `local_trace`, `utc_daily_equity`
and the analysis views. Execution journals cover all venues with tracing enabled.
Bitget, Binance and Bybit provide normalized orders, bills, conditional orders,
fills, equity and positions. See [Strategy history](../recording/archive.md).
Other venues provide daily equity observations while the runner is online.
Account snapshots require exclusive ownership. Ambiguous records keep a null
strategy ID. Exact order links can identify trades on shared accounts.

The [crypto account manager](../VENUE_ARCHITECTURE.md) restores strategy
balances and positions from the ledger before strategy construction.
