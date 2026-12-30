# Live venue architecture

The [account execution queue](runner/ACCOUNT_EXECUTION.md) serializes strategy
work per real account. The [account manager](account/manager.py) synchronizes
exchange activity and owns the [ledger](account/ledger.py). Each crypto
strategy sees a [logical venue](account/venue.py) backed by this manager.

## Venue hierarchy

`Venue` is the common trading contract, represented by
[`VenueBase`](core/venue_base.py). Both branches implement basic trading.
The crypto branch also provides logical accounts, exchange history archiving
and strategy equity curves. cTrader has its own account and execution model.

```mermaid
classDiagram
    VenueBase <|-- CryptoExchangeVenue
    VenueBase <|-- CTraderVenue
    CryptoExchangeVenue <|-- BinanceVenue
    CryptoExchangeVenue <|-- BybitVenue
    CryptoExchangeVenue <|-- BitgetVenue
```

The [crypto contract](venue/live/crypto_exchange_venue.py) defines hedge-mode
orders, pending order reads and cancellation by client and exchange ID.

| Responsibility | Crypto exchanges | cTrader |
| --- | --- | --- |
| Read equity, current position and position opening time | Required | Required |
| Execute trade intents, open and close positions, manage protective orders and report execution outcomes | Required | Required |
| Maintain logical strategy accounts backed by one real account | Required | Outside this contract |
| Archive exchange records and build strategy equity curves | Required | Outside this contract |

The runner supplies market data and combines it with the venue's account and
position views to form an `Observation`. The strategy returns a `TradeIntent`.
Each branch translates that intent into venue operations and returns an
`ExecutionReport`. Exchange-specific API calls stay in the concrete adapters.

## Crypto account model

Each strategy has an internal logical account identified by its permanent
`strategy_id`. Multiple logical accounts share one real exchange account
identified by `(venue, account_id)`. The exchange sees only the real account.
The same model applies independently to each configured real account.

Omit `account_id` from every strategy configuration. The runner and archive
resolve the same internal account identifier from the venue credential path.
For Binance and Bitget, `account_id` is the first 16 hexadecimal characters of the
SHA-256 digest of the API key. Startup checks it against the loaded key.
Bybit uses the same digest with an `api-key-` prefix.
Use one key per account across strategies. Rotating the key changes this
fingerprint and requires reconciling the stored account binding.

### Binance leverage at startup

All live strategies on the same Binance account and symbol must agree on
`broker_config.leverage`, including both hedge directions. Before starting
market feeds, the runner validates all targets, queries each symbol once,
updates differing leverage and reads it back. Conflicts, API errors and
verification failures stop startup. Successful exchange changes persist
if a later symbol fails. Manual migration and account inspection do not
run this step.

```mermaid
flowchart LR
    A[Strategy A] <--> LA[Logical account A]
    B[Strategy B] <--> LB[Logical account B]
    LA <--> E[Shared account execution]
    LB <--> E
    E <--> R[One real exchange account]
    R --> H[Exchange archive]
    E --> H
    H --> L[Strategy ledger]
    L --> LA
    L --> LB
    L --> C[Strategy equity curves]
```

### Capital and startup

One manager owns each `(venue, account_id)`, even for a single strategy.
Use one runner directory per group of accounts and one writer per account.
Configure USDT perpetual contracts in hedge mode before startup.

1. Use `broker_config.initial_equity` only for a new strategy. Restore the
   original baseline, latest balance and positions for an existing strategy.
2. Replay missing fills and funding, including for disabled strategies.
   Compare long and short quantities separately per symbol at common marks.
3. Require restored equities plus new allocations to fit real equity.
   Reject unknown ownership and incomplete recovery before allocating cash.
4. Use the original baseline for fixed sizing and current logical equity
   for compounding. Keep strategy risk rules and account serialization.
   There is no additional real account risk limit.

Deposits increase unallocated cash. Withdrawals consume it first. Any deficit
requires an explicit release from a named strategy. Disabling a strategy
retains its allocation. Internal transfers issue or redeem units at current NAV.

### Configuration

Use the same exchange, account ID and credential directory for strategies
sharing a wallet. Use a distinct permanent `strategy_id` for each one.
A single strategy follows the same path. Use `enable: false` with
`run_live: true` to pause trading and retain capital and reconciliation.
The wallet must be dedicated to this runner. Configure hedge mode manually.
An API key fingerprint identifies the account in the current adapters.
Do not use different keys for the same wallet.

For a new strategy, set the allocation in `broker_config.initial_equity`.
For an existing strategy, use an optional top-level field on its strategy
entry to move capital at startup. An example release of 250 USDT follows.

```json
{
  "capital_transfers": [
    {"reference": "release-2026-12-18", "amount": "-250"}
  ]
}
```

Positive amounts allocate unassigned funds. A reference is unique within a
strategy. Reusing it with the same amount is idempotent. Reusing it with a
different amount fails. Removing the entry does not reverse the posting.
No exchange transfer or withdrawal request is sent. To release extra funds
after a withdrawal, add a negative transfer on the strategy funding it.

Keep `initial.json` and `history.sqlite3` with the runner directory. Existing
strategies retain their original baseline. A historical flat equity observation
can anchor cash before later fills are replayed. Unattributed fills, unknown
working orders, missing history or inventory differences require reconciliation
before startup. A failed startup raises an error in the runner. A strategy with
a persisted account binding cannot silently switch wallets or symbols.

### Execution and recovery

Each strategy owns its quantity, cost, opening time and exits. Strategies
may share a symbol in either direction. Persist ownership before submission.
Only confirmed fills change positions. Reconcile uncertain submissions
before placing another order. Never close the aggregate position or cancel
another strategy's orders.

Realized profit uses the owner's cost. The exchange uses the aggregate cost,
so balances and realized profits can differ. Compare equity at common marks.
Margin and liquidation remain shared on the exchange.

The managed runner sends market entries and uses quantity-limited stops.
Binance uses positionSide, Bitget uses holdSide and tradeSide, and Bybit uses positionIdx.
Bitget and Bybit keep conditional market targets. Exchange
events wake the account worker, with periodic REST polling as a backup.
When a fill changes the logical quantity, the worker removes or resizes
the remaining protection. Sibling cancellation is asynchronous. Two triggers
can race during outages or rapid reversals because the exchange only sees
the aggregate position. Verify these cases on a demo account before live use.

### Binance shared account exits

New take profits rest on the order book as post-only GTX limits. Long exit
prices round up to the tick and short exit prices round down. A post-only
rejection keeps the stop in place. The next protection check retries at the
target or a more favorable passive quote. Existing conditional targets keep
their original order type until filled, canceled or resized.

At fixed holding expiry the runner removes the target and keeps the stop
while it tries a post-only sell at the ask or buy at the bid for five seconds.
After confirming the limit's terminal state and canceling the stop, it sends
only the unfilled quantity to market. A missing quote or explicit rejection
skips the wait. An uncertain response requires reconciliation before another
exit. Recovery cancels any interrupted expiry limit and restores protection
for the remaining position. Other explicit exits still use market orders.

### Binance shared account updates

One account-wide user stream feeds the serialized ledger worker. The other
strategy streams retain their execution trace callbacks. The worker uses
three levels of reconciliation.

1. Apply each trade by persisted client order ownership and deduplicate
   by venue, account, symbol and trade ID. Commit the fill, fee, logical
   PnL, order status and strategy balance together. A trigger alone cannot
   close a position. When a fully filled target closes its strategy and
   no other events or orders await processing, immediately cancel the
   strategy's sole remaining stop. Confirm cancellation using only open
   conditional orders for that symbol. An uncertain cancellation requires
   history recovery. Other final fills check all protection on the symbol.
   Transfers adjust unallocated cash. Funding events request the corresponding
   income records for per-symbol allocation and durable transaction IDs.
2. Every ten seconds, compare hedge quantities and expected USDT wallet cash
   with position and balance snapshots. Use exchange realized PnL for the
   wallet and strategy cost for logical PnL. Discard snapshots crossed by
   queued events. Retry a mismatch after allowing late trades to arrive.
   Check resting targets and conditional stops on every configured symbol,
   including symbols with no position.
3. Recover from history at startup, on stream reconnection, on unexpected
   order changes, unresolved submissions or persistent discrepancies.
   Block new entries while the account stream is disconnected. An unsuccessful
   recovery blocks submissions until the account reconciles. Only history
   recovery advances the history cursor, so a restart can recover missed events
   even after newer strategy snapshots were saved.

The ownership ledger retains the requested quantity. Protection checks
use the exchange order quantity less cumulative fills. If a target's
cumulative fills disagree with the ledger, recover the trades first.
Cancel stale orders across the affected strategies before replacing any
protection. Read open orders again after writes and allow one corrective
pass. A persistent mismatch leaves the account unreconciled. Post-only
rejections remain eligible for retry at the next check.

### Idle work

The live loop signals one idle worker when its event queue drains or its existing
queue wait times out. The worker waits for submitted account operations and
checks for trading activity before each task. A new notification supersedes
the current pass. No trading thread waits for idle work to finish.

Rebate collection, release, reserve maintenance, archive sync, portfolio
reporting, curve generation and monthly backup reminders run serially.
Intervals are minimum delays. A task due between candles waits for the next
idle pass and runs once. An interrupted report stays due. A failed task
does not prevent the remaining tasks from running. Telegram backup button
responses are collected on idle passes while confirmation is outstanding.

Commission pricing, order protection, account reconciliation and UTC midnight
equity capture retain their independent triggers.

### Binance BNB fees and reserve

The fee currency and signed quantity come from each actual fill. For a BNB
commission the strategy pays the USDT equivalent at the close of the spot
BNBUSDT minute immediately preceding the exchange trade timestamp. The
shared candle cache is keyed by UTC open time. Raw archive data retains the
exchange amounts. Only USDT fees appear in the strategy ledger. Paying
BNB leaves wallet USDT unchanged and releases the equivalent USDT into
unallocated funds. BNB inventory and its price changes belong to the wallet.

The idle worker checks the preceding day of income at most every five minutes
and processes archived BNB commission rebates at most once per minute. Each rebate must match a
booked fill by Binance account, symbol and trade ID. It uses the last closed
BNBUSDT spot minute before the rebate timestamp. The worker releases the
full USDT equivalent from unallocated funds to the owning strategy, without
changing units, selling BNB or changing the exchange wallet balance.

The `pending_bnb_rebates` view lists matched bills awaiting release. Missing
prices and insufficient funds defer the credit without blocking orders.
Only the source wallet can release funds to a strategy still on that wallet.
The ledger records each release as a positive fee in `rebates` at release
time, keyed by account and income transaction ID. Replay preserves the
original credit. A handoff carries released credits in its opening balance.

Pricing runs outside the account lock. Positions and protection can update
before pricing finishes. New entries for the affected strategy wait for
valuation. Recovery loads missing candles before startup capital transfers.

To enable automatic reserve purchases for a wallet, include its credential
directory in the top-level configuration relative to the live config file.

```json
{
  "bnb_reserve_paths": ["./binance/quant0"]
}
```

This setting authorizes real conversions and requires the configured Telegram
notifier. The Binance Futures fee discount switch is managed separately.
When ten minutes have elapsed, the next idle pass values available BNB at
the latest closed spot minute.
Below 20 USDT request enough BNB to reach 50 USDT. Use Futures Convert
inside the USD-M wallet. Reject quotes outside 1% of the reference and
require both unallocated and withdrawable USDT to cover the full cost.
Insufficient funds trigger a Telegram warning at most once per 24 hours
during the same shortage. No partial purchase is made. A durable pending
quote blocks another purchase until Binance confirms the outcome.
Investigate unresolved quotes using the conversion history before intervening.

### Archive and strategy curves

Collect [exchange history](recording/archive.md) once per real account.
Preserve orders, conditional orders, fills, bills, positions and equity
snapshots with their exchange identifiers and UTC timestamps. Deduplicate
replayed records and retain the ownership links needed to rebuild the ledger.

Attribute realized PnL, fees and funding to the owning logical account. Count
each economic event once, even when both a fill and a bill report it. Allocate
funding by signed quantity at settlement, using a direction when supplied.
A nonzero settlement with no attributable quantity stops reconciliation.
Commission in another currency requires conversion before booking. The
manager skips valuations while reconciliation fails.

At each valuation time, calculate each strategy's equity in the settlement
currency using signed cash movements.

```text
logical balance = initial allocation + net transfers + realized PnL + signed fees + signed funding
logical equity  = logical balance + unrealized PnL on owned positions
```

Store one UTC equity series per `strategy_id`. Show capital transfers separately
so performance calculations can exclude them. Use real account snapshots to
check that logical equities plus unallocated equity and unresolved amounts
sum to real equity at the same valuation time. Never copy the full real
account equity into every strategy curve.


| SQLite table | Responsibility |
| --- | --- |
| logical_accounts | Original allocation, latest balance, units, equity and open position |
| opening_snapshots | Historical flat account observations used during recovery |
| order_ownership | Client IDs, exchange IDs, roles, quantities and bracket parameters |
| strategy_ledger | Signed cash movements linked to source events |
| capital_transfers | Idempotent transfers with units issued or redeemed |
| account_history_coverage | Last successful REST history recovery per wallet |
| account_reconciliation | Real equity and unallocated funds at each successful check |
| utc_daily_equity | Strategy balance, equity and transfer-adjusted NAV at UTC midnight |

The live overview sums strategy allocations. The detail view also shows
exchange equity and unallocated funds. Portfolio statistics use realized
logical cash movements. Strategy curves use marked equity per unit.

## Moving Binance strategies as they become flat

Use the same runner directory, strategy IDs and model settings. Keep both
credential directories available. Set the following section on each selected
strategy in the live configuration and restart the runner with that configuration.

```json
{
  "binance": {
    "path": "./binance/devquant0",
    "migrate_from": "./binance/quant0"
  }
}
```

The explicit `migrate_from` field enables a one-way handoff. One wallet pair can
be in progress per runner. Use distinct USD-M wallets. Two keys for the same
wallet are unsafe because account identity is derived from the API key.
Fund the destination futures wallet separately. No wallet transfer is submitted.
The runner checks hedge mode and synchronizes configured leverage on both
accounts. Include both paths in `bnb_reserve_paths` only if automatic BNB
purchases are intended on both wallets. Provide extra funds for these purchases.

The source continues to manage existing positions and protection orders.
A flat strategy waits for settled orders, fee valuation, account reconciliation
and sufficient destination funds. The runner checks at startup and during idle
periods. Signals arriving before the handoff finishes can be skipped. There is
no forced close or automatic retry of an earlier entry.

The runner saves pending strategies in `binance_handoffs`. Each committed
batch updates the active route, logical balance, units and migration history
in one SQLite transaction. Restart with the same configuration to resume.
Watch the `Binance handoff committed` log for the remaining count. After it
reaches zero, remove `migrate_from` and any unused source reserve path on
the next restart. Until then, keep the old credentials for history collection.
Reusing a previous source wallet as the destination for the same strategy
is unsupported.

## Moving independent Bitget strategies to a shared Binance account

Stop the runner, flatten the accounts, cancel outstanding orders and archive
the source histories. Keep both configurations available. Run the preflight
from the repository root with a fresh report directory.

```sh
python -m test.manual.test_crypto_migration \
  --source ../LiveTrading/live_config.bitget.json \
  --target ../LiveTrading/live_config.binance_quant0.json \
  --report ../quant_output/migration/quant0-preflight
```

By default the command reads exchange state, rehearses the migration on a
database copy and writes `strategies.csv` and `preflight.json`. Review each
strategy's original allocation, latest settled balance, required funding and
warnings. Review the configured leverage before the first live startup.

Add `--apply` to repeat the checks, back up the database as `before.sqlite3`
and commit the local account changes in one transaction. The migration keeps
the original `strategy_id` and records the route change in `account_migrations`.
Historical trades stay on the source route. Subsequent ledger replay carries
the balance and units across the cutover. The command leaves exchange funds,
leverage, configuration files and runner startup under operator control.
Use the destination configuration for future starts.

## Manual shared-account verification

`python -m test.manual.test_binance_shared_round_trip` checks Binance quant1
without placing live orders by default. Adding `--execute` trades real DOGEUSDT
with two logical accounts. The check verifies that closing one long leaves
the other long and its two protective orders intact, then closes the remainder.
It does not exercise price-triggered execution or simultaneous triggers.
