# Bitget live venue

`BitgetVenue` implements the same runner and dashboard interfaces as
`BinanceVenue`, using Bitget Classic Account REST v2 and private WebSocket v2.
It trades USDT perpetual futures and keeps the shared Binance market-data feed.
Unified Trading Accounts (UTA v3), spot and coin-margined futures are outside
this venue's scope.

## Configuration

Use the usual report hash, model path and broker settings. Select `Bitget` and
provide a credential directory, resolved relative to the live configuration file:

```json
{
  "venue": "Bitget",
  "Bitget": {
    "path": "../../LiveTrading/bitget/trading1"
  }
}
```

The directory must contain three UTF-8 files, each with one value:

```text
trading1/
  apikey
  secret_key
  passphrase
```

`passphrase` is the password chosen when creating the API key. The implementation
uses HMAC-SHA256 credentials. Credential values are not included in configuration
or logs. Keep the directory outside version control.

The venue reads the symbol's current margin mode and account position mode.
The [live runner](../../../VENUE_ARCHITECTURE.md) requires hedge mode.
It submits quantity-specific loss and profit plans per strategy. Strategies
can share a symbol and direction. Configure leverage and margin mode before
starting the runner.

## Standalone adapter behavior

Direct adapter calls support both one-way and hedge mode with one active
position per symbol. Use a dedicated symbol for these calls. The manual
round-trip command must never share an active runner's account.

- Quantities are base-asset units. Contract lot sizes, price ticks, minimum
  notional and maximum order sizes are validated before entry.
- Market entries wait for a terminal order state. Protection uses the actual
  average fill price, with mark-price triggers: position stop-loss at market and
  position take-profit at a limit price. Position protection follows remaining
  exposure after partial closes. A triggered limit take-profit can remain unfilled.
- Limit entries use GTC and support no attached protection, matching the current
  Binance venue restriction. Another entry is blocked while the order rests.
- Failed or uncertain entries are looked up by their unique client order ID.
  Recovery cancels any unfilled remainder, closes filled exposure, and verifies
  that the position is flat. Unconfirmed recovery raises an error; entry POSTs
  are never automatically retried.
- Explicit closes use reduce-only in one-way mode and `tradeSide=close` in hedge
  mode. Only this strategy's triggered protective limit orders are cancelled to
  release reserved position quantity. Remaining protection stays in place until
  the account confirms the position is flat.
- Strategy ownership is encoded in client order IDs. Plan history links triggered
  protective orders to their executable child IDs for fill attribution after a
  restart. Position opening time comes from Bitget's position creation timestamp.
- The private stream logs in, subscribes to orders, positions and trigger orders,
  sends text `ping` heartbeats, and reconnects on failure. REST fill pagination
  reconciles missed executions on connection and every 60 seconds while connected;
  trade IDs provide stable deduplication identities.
  Historical recovery is limited by Bitget's available API history.

## Verification

Run the offline contract tests from the repository root:

```bash
.venv/bin/python -m pytest -q test/regression/test_bitget_venue.py
```

For a later check against the real account:

```bash
.venv/bin/python -m test.manual.test_bitget_connectivity \
  --key-path /home/chao/work/financial-ml-system/LiveTrading/bitget/trading1
```

The smoke command uses `read_only=True`, which blocks every non-GET REST request
and all order submission/cancellation methods. It checks contracts, account
mode, balances, positions, bid/ask, fill history, and private-stream subscriptions.
`--skip-websocket` checks only REST. It does not place a test trade or start a
strategy. Normal `requests` proxy environment variables can be used for REST.

## Account restriction diagnostics

Use this separate GET-only diagnostic to investigate entry rejections such as
`40022`. It continues collecting evidence when an individual endpoint fails;
it does not initialize a live venue, open a WebSocket, or submit/cancel orders.

From the repository root, select the exact strategy from the current live config:

```bash
.venv/bin/python -m test.manual.test_bitget_account_diagnostics \
  --config LiveTrading/live_config.json \
  --strategy-id Doge-bitget-1 \
  --symbol DOGEUSDT \
  --output output/bitget-diagnostics/doge-account.json
```

Repeat `--strategy-id` to check several strategies. All selected keys are tested
against the explicit `--symbol`; choose strategies for that symbol. Alternatively,
use `--key-path LiveTrading/bitget/trading7` instead of `--config`.
Credential paths in the config resolve relative to that config file.

The script reads Classic API authorities (`coow` is futures order write access),
hashed user/parent identifiers, contract status, and futures account settings.
`--include-uta` additionally queries UTA API permissions; success alone does not
establish the account's trading mode. It does not query parent-only subaccount
status, and it cannot expose the exchange's internal restriction reason.

Reports omit balances, raw UIDs, whitelist addresses and credentials. Reports are
created with owner-only permissions and existing files are not overwritten.
Exit code zero means all requested reads succeeded, not that order placement is
allowed. Missing write permission is recorded in `findings`; `trading_access`
always remains `unverified`. Current reads cannot reconstruct historical access.


## Small market round-trip test

The separate `market_round_trip` command checks for an empty symbol position and
no pending regular or trigger orders. By default it performs only preflight.
With `--execute`, it submits one market buy with a quote-time notional at most
10 USDT, rounded down to the quantity step, and immediately market-closes its
fills. Actual fill notional can differ due to market movement. Do not run it
alongside another trader using the same account and symbol.

```bash
.venv/bin/python -m test.manual.test_bitget_market_round_trip \
  --key-path LiveTrading/bitget/trading7 \
  --strategy-id Doge-bitget-1 --symbol DOGEUSDT \
  --execute \
  --output output/bitget-diagnostics/market-round-trip.jsonl
```

This command places real trades and incurs execution costs if filled. It keeps
the existing account mode and leverage, never retries an entry, and verifies
positions and pending orders after cleanup. A rejected entry is reported as
`entry_failed`; `flat=true` means the final check found no position or pending
orders. `cleanup_unconfirmed` requires investigation. The JSONL report preserves
the original exchange error chain. Existing output files are not overwritten.

## API references

- [Request signing](https://www.bitget.com/api-doc/classic/quickStart/intro)
- [Contract filters](https://www.bitget.com/api-doc/classic/contract/market/Get-All-Symbols-Contracts)
- [Order placement and position modes](https://www.bitget.com/api-doc/classic/contract/trade/Place-Order)
- [Position protection](https://www.bitget.com/api-doc/classic/contract/plan/Place-Tpsl-Order)
- [Trigger history and executable order IDs](https://www.bitget.com/api-doc/classic/contract/plan/orders-plan-history)
- [Private WebSocket authentication and heartbeats](https://www.bitget.com/api-doc/classic/quickStart/websocket-intro)

## Execution and background reads

The live runner's account worker owns order submission, closing and failed-entry
recovery. Callers outside that runner must also serialize trading operations for
an account. The venue no longer holds an operation-wide lock across trading,
dashboard reads or reconciliation. Background position events never initiate
flat-position protective-order cancellation. Position TP/SL cancellation after
full closure is handled by Bitget. Existing pending orders still block a new
entry; they are not automatically removed. Triggered protective limit orders
may still be cancelled during an explicit close to release reserved exposure.

Protection snapshots and order attribution maps use short memory-only locks.
Snapshot versions prevent an older refresh from overwriting a newer refresh or
a locally recorded protection order. Dashboard data may briefly lag trading.

Each concurrent REST request leases an exclusive Session from a reusable pool.
Slow dashboard/history responses cannot hold the trading request's Session.
Endpoint pacing remains shared within the venue, with waits outside locks;
requests to the same endpoint can still wait for their permitted send time.
This does not increase exchange limits or coordinate limits across venue instances.
Custom transports can supply `session_factory` to create additional independent
sessions with matching configuration. Shutdown rejects new requests, interrupts
pacing waits, waits for in-flight requests, and closes pooled sessions.
