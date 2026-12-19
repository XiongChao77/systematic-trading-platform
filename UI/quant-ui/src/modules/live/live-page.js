import "./live.css";

import { escapeHtml, formatMoney, formatPrice, pnlTone } from "../../shared/formatters.js";
import { loadLiveStrategies, loadLiveStrategy, releaseLiveViewer } from "./live-api.js";
import { mountOverview } from "./live-overview.js";
import { mountStrategyCurve } from "./strategy-curve.js";

const REFRESH_INTERVAL_MS = 1_000;
const STRATEGY_GROUPS = [["crypto", "Crypto exchanges"], ["ctrader", "cTrader"]];

export async function mountLivePage(container, context) {
  const strategyId = context.params.get("strategy_id");
  if (strategyId) return mountDetail(container, context, strategyId);
  if (context.params.get("view") === "strategies") return mountList(container, context);
  return mountOverview(container, context);
}

function mountList(container, context) {
  const viewerId = globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random()}`;
  const release = () => { releaseLiveViewer(viewerId).catch(() => {}); };
  const onVisibilityChange = () => {
    if (document.hidden) release();
    else refresh();
  };
  document.addEventListener("visibilitychange", onVisibilityChange);
  window.addEventListener("pagehide", release);
  let disposed = false;
  let activeController = null;
  let hasData = false;

  container.innerHTML = `
    <section class="module-page scroll-page live-page">
      <header class="page-header live-list-header">
        <div>
          <button type="button" class="back-button" data-action="back-overview">← Back to Portfolio Overview</button>
          <p class="page-eyebrow">Live monitoring</p>
          <h1>Strategy List</h1>
          <p class="page-subtitle">Current state reported by live runners</p>
        </div>
        <div class="live-list-overview">
          <div data-role="pnl-summary" class="live-pnl-summary" aria-label="Profit and loss by venue group"></div>
          <span data-role="status" class="status-pill busy">Connecting</span>
        </div>
      </header>
      <section class="panel live-list-panel">
        <div data-role="state" class="page-state">
          <span class="spinner"></span>
          <span>Waiting for live strategies...</span>
        </div>
        <div data-role="table-wrap" class="table-wrap hidden">
          <table class="live-strategy-table">
            <thead>
              <tr>
                <th>Strategy</th>
                <th>Account</th>
                <th>Model</th>
                <th>Init Balance</th>
                <th>Balance</th>
                <th title="Used position margin / account equity">Margin utilization</th>
                <th>Unrealized PnL</th>
                <th>Status</th>
              </tr>
            </thead>
            ${STRATEGY_GROUPS.map(([key]) => `<tbody data-group="${key}"></tbody>`).join("")}
          </table>
        </div>
      </section>
    </section>
  `;
  container.querySelector('[data-action="back-overview"]').addEventListener("click", () => {
    context.navigate("live");
  });

  const state = container.querySelector('[data-role="state"]');
  const tableWrap = container.querySelector('[data-role="table-wrap"]');
  const table = tableWrap.querySelector("table");
  const status = container.querySelector('[data-role="status"]');
  const summary = container.querySelector('[data-role="pnl-summary"]');
  renderPnlSummary(summary, null);

  function render(payload) {
    const items = Array.isArray(payload?.items) ? payload.items : [];
    hasData = items.length > 0;
    renderPnlSummary(summary, payload?.pnl_summary);
    const unavailableStrategies = items.filter((item) => item.available !== true).length;
    status.textContent = payload?.runners?.unavailable
      ? `${payload.runners.unavailable} runner unavailable`
      : unavailableStrategies
        ? `${unavailableStrategies} ${unavailableStrategies === 1 ? "strategy" : "strategies"} unavailable`
        : "Live";
    status.className = `status-pill ${payload?.runners?.unavailable || unavailableStrategies ? "busy" : "success"}`;

    if (!items.length) {
      tableWrap.classList.add("hidden");
      state.className = "page-state";
      state.innerHTML = "<strong>No live strategies</strong><span>Waiting for a runner snapshot.</span>";
      return;
    }

    state.classList.add("hidden");
    tableWrap.classList.remove("hidden");
    tableWrap.classList.remove("live-request-failed");
    for (const [key, label] of STRATEGY_GROUPS) {
      const group = items.filter(item => (item.venue.toLowerCase() === "ctrader") === (key === "ctrader"));
      table.querySelector(`tbody[data-group="${key}"]`).innerHTML = group.length ? `
        <tr class="live-group-heading"><th scope="rowgroup" colspan="8">${label} <span>${group.length}</span></th></tr>
        ${group.map(renderStrategyRow).join("")}
      ` : "";
    }
  }

  function renderStrategyRow(item) {
    const available = item.available === true;
    const balanceAvailable = available
      && item.balance !== null
      && item.balance !== undefined
      && Number.isFinite(Number(item.balance));
    const pnlAvailable = available
      && item.unrealized_pnl !== null
      && item.unrealized_pnl !== undefined
      && Number.isFinite(Number(item.unrealized_pnl));
    const pnl = pnlAvailable ? formatMoney(item.unrealized_pnl, true) : "—";
    const margin = available ? formatPercent(item.margin_utilization) : "—";
    const tone = pnlAvailable && Number(item.unrealized_pnl) > 0
      ? "positive"
      : pnlAvailable && Number(item.unrealized_pnl) < 0
        ? "negative"
        : "";
    return `
      <tr class="live-strategy-row${available ? "" : " unavailable"}" tabindex="0" data-strategy-id="${escapeHtml(item.strategy_id)}">
        <td class="strategy-id-cell" title="${escapeHtml(item.display_name)}">${escapeHtml(item.strategy_id)}</td>
        <td>${escapeHtml(item.trader_login || item.account_id)}</td>
        <td title="${escapeHtml(item.model_type)}">${escapeHtml(shortModelType(item.model_type))}</td>
        <td>${formatMoney(item.initial_balance)}</td>
        <td class="${balanceAvailable ? "" : "value-unavailable"}">${balanceAvailable ? formatMoney(item.balance) : "—"}</td>
        <td class="${margin === "—" ? "value-unavailable" : ""}">${margin}</td>
        <td class="${pnlAvailable ? tone : "value-unavailable"}">${pnl}</td>
        <td title="${escapeHtml(connectionSummary(item.connection))}">${renderStatus(item.status, available)}</td>
      </tr>
    `;
  }

  function openRow(row) {
    const selected = row?.dataset.strategyId;
    if (selected) context.navigate("live", { strategy_id: selected });
  }

  table.addEventListener("click", (event) => openRow(event.target.closest("tr")));
  table.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      openRow(event.target.closest("tr"));
    }
  });

  async function refresh() {
    if (disposed || activeController || document.hidden) return;
    activeController = new AbortController();
    try {
      render(await loadLiveStrategies({ viewerId, signal: activeController.signal }));
    } catch (error) {
      if (disposed || error.name === "AbortError") return;
      renderPnlSummary(summary, null, "Unavailable");
      status.textContent = "Unavailable";
      status.className = "status-pill";
      if (hasData) {
        tableWrap.classList.add("live-request-failed");
      } else {
        state.className = "page-state error-state";
        state.innerHTML = `<strong>Live API unavailable</strong><span>${escapeHtml(error.message)}</span>`;
      }
    } finally {
      activeController = null;
    }
  }

  refresh();
  const timer = window.setInterval(refresh, REFRESH_INTERVAL_MS);
  return () => {
    disposed = true;
    document.removeEventListener("visibilitychange", onVisibilityChange);
    window.removeEventListener("pagehide", release);
    release();
    window.clearInterval(timer);
    activeController?.abort();
  };
}

function renderPnlSummary(container, groups, emptyLabel = "Waiting for data") {
  const metric = (label, data, title, unit, signed = true) => {
    const value = data?.value;
    const available = value !== null && value !== undefined && Number.isFinite(Number(value));
    const coverage = data?.total > 0
      ? `${data.included}/${data.total} ${unit}`
      : groups ? "No strategies" : emptyLabel;
    return `<div class="live-pnl-metric" title="${escapeHtml(title)}">
      <dt>${label}</dt>
      <dd class="${available ? (signed ? pnlTone(value) : "") : "value-unavailable"}">${available ? formatMoney(value, signed) : "—"}</dd>
      <small class="${data?.included < data?.total ? "live-pnl-partial" : ""}">${escapeHtml(coverage)}${data?.included < data?.total ? " · Partial" : ""}</small>
    </div>`;
  };
  container.innerHTML = STRATEGY_GROUPS.map(([key, label]) => `
    <section class="live-pnl-group" aria-label="${label} profit and loss">
      <h2>${label}</h2>
      <dl>
        ${metric("Initial Value", groups?.[key]?.initial_value, key === "crypto" ? "Sum of initial strategy allocations." : "Sum of initial balances by cTrader account.", key === "crypto" ? "strategies" : "accounts", false)}
        ${metric("Total Balance", groups?.[key]?.balance, key === "crypto" ? "Sum of available strategy balances, excluding unallocated funds and unrealized PnL." : "Sum of available cTrader account balances.", key === "crypto" ? "strategies" : "accounts", false)}
        ${metric("Unrealized PnL", groups?.[key]?.unrealized_pnl, "Sum of available strategy position unrealized PnL. Unavailable data is excluded.", "strategies")}
      </dl>
    </section>
  `).join("");
}

function mountDetail(container, context, strategyId) {
  const viewerId = globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random()}`;
  const release = () => { releaseLiveViewer(viewerId).catch(() => {}); };
  const onVisibilityChange = () => {
    if (document.hidden) release();
    else refresh();
  };
  document.addEventListener("visibilitychange", onVisibilityChange);
  window.addEventListener("pagehide", release);
  let disposed = false;
  let activeController = null;
  let hasData = false;

  container.innerHTML = `
    <section class="module-page scroll-page live-page live-detail-page">
      <header class="live-detail-header">
        <button data-action="back" class="back-button" type="button" aria-label="Back to strategy list">&#8592;</button>
        <div>
          <p class="page-eyebrow">Live strategy</p>
          <h1 data-role="strategy-name">Loading strategy...</h1>
          <p data-role="subtitle" class="page-subtitle">Loading current state...</p>
        </div>
        <span data-role="status" class="status-pill busy">Connecting</span>
      </header>
      <section class="panel live-portfolio-chart-panel live-strategy-curve" data-role="strategy-curve">
        <div class="live-curve-heading">
          <h2>Backtest and Live Equity</h2>
          <div class="live-curve-ranges" role="group" aria-label="Equity chart date range" hidden>
            <button type="button" class="secondary-button" data-curve-range="transition" aria-pressed="false">Transition</button>
            <button type="button" class="secondary-button" data-curve-range="live" aria-pressed="false">Live Only</button>
            <button type="button" class="secondary-button" data-curve-range="full" aria-pressed="true">Full History</button>
          </div>
        </div>
        <div class="live-curve-legend" data-role="curve-legend" hidden>
          <span><i class="live-curve-swatch backtest" aria-hidden="true"></i>Backtest</span>
          <span data-role="curve-live-key" hidden><i class="live-curve-swatch live" aria-hidden="true"></i>Live</span>
          <span data-role="curve-boundary" hidden></span>
        </div>
        <p role="status" data-role="curve-status">Loading equity history…</p>
        <div class="live-portfolio-chart" data-role="curve-chart" hidden></div>
      </section>
      <div data-role="cards" class="live-detail-grid">
        ${detailCard("strategy", "Strategy Status")}
        ${detailCard("account", "Account")}
        ${detailCard("position", "Current Position")}
        ${detailCard("signal", "Latest Signal")}
      </div>
      <div data-role="state" class="page-state hidden"></div>
    </section>
  `;

  container.querySelector('[data-action="back"]').addEventListener("click", () => {
    context.navigate("live", { view: "strategies" });
  });
  const disposeCurve = mountStrategyCurve(container.querySelector('[data-role="strategy-curve"]'), strategyId);
  const cards = container.querySelector('[data-role="cards"]');
  const state = container.querySelector('[data-role="state"]');
  const status = container.querySelector('[data-role="status"]');
  const subtitle = container.querySelector('[data-role="subtitle"]');

  function render(payload) {
    hasData = true;
    cards.classList.remove("live-request-failed");
    cards.classList.remove("hidden");
    state.classList.add("hidden");
    const connectionPaused = payload.connection && payload.connection.status !== "ready";
    subtitle.textContent = `${payload.symbol} · ${payload.interval}${connectionPaused
      ? ` · ${connectionSummary(payload.connection)}`
      : payload.collection_scope !== "detail" ? " · Loading details…" : ""}`;
    container.querySelector('[data-role="strategy-name"]').textContent = payload.display_name;
    status.textContent = payload.available
      ? titleCase(payload.status)
      : "Unavailable";
    status.className = `status-pill ${statusPillTone(payload.status, payload.available)}`;

    renderCard(container, "strategy", true, [
      ["Strategy ID", payload.strategy_id],
      ["Strategy", payload.display_name],
      ["Symbol", payload.symbol],
      ["Interval", payload.interval],
      ["Risk per trade", formatPercent(payload.risk_per_trade_pct)],
      ["Max daily loss", formatPercent(payload.max_daily_loss_pct)],
      ["Max holding time", formatDuration(payload.max_holding_seconds)],
      ["Status", payload.available ? titleCase(payload.status) : null, statusValueTone(payload.status, payload.available)],
      ...(connectionPaused ? [
        ["Connection", titleCase(payload.connection.status)],
        ["Next retry", formatDateTime(payload.connection.next_retry_at)],
        ["Last account update", formatDateTime(payload.account_updated_at)],
        ["Pause reason", payload.connection.reason || "Reconnecting and authenticating"],
      ] : []),
    ]);

    const accountAvailable = payload.available && payload.availability?.account;
    renderCard(container, "account", accountAvailable, [
      ["Updated", formatDateTime(payload.account_updated_at)],
      [payload.trader_login ? "Trader Login" : "Account", payload.trader_login || payload.account_id, "", "", true],
      ...(Number.isFinite(payload.real_equity) ? [
        ["Exchange equity", formatMoney(payload.real_equity)],
        ["Unallocated cash", formatMoney(payload.unallocated)],
        ["Strategy transfers", formatMoney(payload.net_transfers)],
      ] : []),
      ["Init Balance", formatMoney(payload.initial_balance), "", "", true],
      ["Start time", formatDateTime(payload.start_time), "", "", true],
      ["Balance", formatMoney(payload.account?.balance)],
      ["Equity", formatMoney(payload.account?.equity)],
      ["Used margin", formatMoney(accountAvailable ? payload.account?.used_margin : null)],
      [
        "Margin utilization",
        formatPercent(accountAvailable ? payload.account?.margin_utilization : null),
        "",
        "Used position margin / account equity",
      ],
    ]);

    const positionAvailable = payload.available && payload.availability?.position && payload.collection_scope === "detail";
    const position = payload.position;
    renderCard(container, "position", positionAvailable, [
      ["Updated", formatDateTime(payload.position_updated_at)],
      ["Side", position ? titleCase(position.side) : "Flat"],
      ["Size", position ? formatPrice(position.quantity, 6) : "—"],
      ["Entry", position ? formatPrice(position.entry_price) : "—"],
      ["Current price", position ? formatPrice(position.mark_price) : "—"],
      ["Stop loss", position ? formatProtectionPrice(position.stop_loss_price, position.entry_price, position.side) : "—"],
      ["Take profit", position ? formatProtectionPrice(position.take_profit_price, position.entry_price, position.side) : "—"],
      ["Opened at", position ? formatDateTime(position.opened_at) : "—"],
      ["Remaining holding time", position ? formatDuration(position.remaining_holding_seconds) : "—"],
      [
        "Unrealized PnL",
        position ? formatMoney(position.unrealized_pnl, true) : "$0.00",
        pnlTone(position?.unrealized_pnl),
      ],
    ]);
    renderPositionComponents(container, positionAvailable, position);

    for (const component of ["account", "position"]) {
      const card = container.querySelector(`[data-card="${component}"]`);
      card.querySelector('[data-role="collection-error"]')?.remove();
      if (payload.available && !payload.availability?.[component]) {
        const error = (payload.errors ?? []).find((item) => item.component === component || item.component === "dashboard");
        const message = document.createElement("p");
        message.dataset.role = "collection-error";
        message.textContent = error ? `Fetch failed: ${error.message}` : "Data unavailable";
        card.append(message);
      }
    }

    const signalAvailable = payload.available && payload.availability?.latest_signal;
    const signal = payload.latest_signal;
    renderCard(container, "signal", signalAvailable, [
      ["Model output", signal ? titleCase(signal.model_output) : null],
      ["Probability", formatProbability(signal?.probability)],
      ["Net score", signal?.net_score ?? null],
      ["Decision", signal ? titleCase(signal.decision) : null],
      ["Reason", signal?.reason || "—"],
      ["Candle time", formatDateTime(signal?.updated_at)],
    ]);
    const signalCard = container.querySelector('[data-card="signal"]');
    signalCard.querySelector('[data-role="signal-waiting"]')?.remove();
    if (payload.available && !signalAvailable) {
      const waiting = document.createElement("p");
      waiting.dataset.role = "signal-waiting";
      waiting.textContent = "Waiting for the first closed-candle signal in this runner session.";
      signalCard.append(waiting);
    }
  }

  async function refresh() {
    if (disposed || activeController || document.hidden) return;
    activeController = new AbortController();
    try {
      render(await loadLiveStrategy(strategyId, { viewerId, signal: activeController.signal }));
    } catch (error) {
      if (disposed || error.name === "AbortError") return;
      status.textContent = "Unavailable";
      status.className = "status-pill";
      if (hasData) {
        cards.classList.add("live-request-failed");
      } else {
        cards.classList.add("hidden");
        state.className = "page-state error-state";
        state.innerHTML = `<strong>Strategy unavailable</strong><span>${escapeHtml(error.message)}</span>`;
      }
    } finally {
      activeController = null;
    }
  }

  refresh();
  const timer = window.setInterval(refresh, REFRESH_INTERVAL_MS);
  return () => {
    disposed = true;
    document.removeEventListener("visibilitychange", onVisibilityChange);
    window.removeEventListener("pagehide", release);
    release();
    window.clearInterval(timer);
    activeController?.abort();
    disposeCurve();
  };
}

function detailCard(name, title) {
  return `
    <section data-card="${name}" class="panel live-detail-card unavailable">
      <div class="panel-header"><h2>${title}</h2></div>
      <dl></dl>
    </section>
  `;
}

function renderCard(container, name, available, fields) {
  const card = container.querySelector(`[data-card="${name}"]`);
  card.classList.toggle("unavailable", !available);
  card.querySelector("dl").innerHTML = fields.map(([label, value, tone = "", description = "", persistent = false]) => {
    if (!available && !persistent) value = null;
    const unavailable = value === null || value === undefined || value === "—";
    const classes = [unavailable ? "value-unavailable" : "", unavailable ? "" : tone]
      .filter(Boolean)
      .join(" ");
    return `
      <div>
        <dt${description ? ` title="${escapeHtml(description)}"` : ""}>${escapeHtml(label)}</dt>
        <dd class="${classes}">${escapeHtml(value ?? "—")}</dd>
      </div>
    `;
  }).join("");
}

function renderPositionComponents(container, available, position) {
  const card = container.querySelector('[data-card="position"]');
  card.querySelector('[data-role="position-components"]')?.remove();
  if (!available || !position) return;

  const components = Array.isArray(position.components) && position.components.length
    ? position.components
    : [position];
  const section = document.createElement("section");
  section.className = "live-position-components";
  section.dataset.role = "position-components";
  section.innerHTML = `
    <h3>Venue positions</h3>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Size</th>
            <th>Entry price</th>
            <th>SL</th>
            <th>TP</th>
          </tr>
        </thead>
        <tbody>
          ${components.map((component) => `
            <tr>
              <td>${escapeHtml(formatPrice(component.quantity, 6))}</td>
              <td>${escapeHtml(formatPrice(component.entry_price))}</td>
              <td>${escapeHtml(formatProtectionPrice(component.stop_loss_price, component.entry_price, position.side))}</td>
              <td>${escapeHtml(formatProtectionPrice(component.take_profit_price, component.entry_price, position.side))}</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    </div>
  `;
  card.append(section);
}

function connectionSummary(connection) {
  if (!connection || connection.status === "ready") return "";
  return connection.next_retry_at
    ? `Connection paused · Next retry: ${formatDateTime(connection.next_retry_at)}`
    : connection.status === "closed" ? "Connection closed" : "Reconnecting and authenticating";
}

function renderStatus(value, available) {
  if (!available || !value) return '<span class="status-pill">—</span>';
  return `<span class="status-pill ${statusPillTone(value, available)}">${escapeHtml(titleCase(value))}</span>`;
}

function statusPillTone(value, available) {
  if (!available || !value || value === "market_closed") return "";
  return value === "running" ? "success" : value === "paused" ? "busy" : "error";
}

function statusValueTone(value, available) {
  if (!available || !value || value === "market_closed") return "";
  return value === "running" ? "positive" : value === "paused" ? "" : "negative";
}

function shortModelType(value) {
  const names = {
    conv_lstm: "ConvLSTM",
    logistic_regression: "LogReg",
    logistic_regression_sklearn: "LogRegSK",
    transformer: "Trans",
    xgboost: "XGB",
    lstm: "LSTM",
    mamba: "Mamba",
    tcn: "TCN",
    cnn: "CNN",
    svc: "SVC",
  };
  if (value === null || value === undefined) return "-";
  const modelType = String(value);
  return Object.hasOwn(names, modelType) ? names[modelType] : modelType.slice(0, 8);
}

function formatProbability(value) {
  if (value === null || value === undefined || value === "") return "—";
  const number = Number(value);
  return Number.isFinite(number) ? `${(number * 100).toFixed(1)}%` : "—";
}

function formatPercent(value) {
  if (value === null || value === undefined || value === "") return "—";
  const number = Number(value);
  return Number.isFinite(number) ? `${(number * 100).toFixed(2)}%` : "—";
}

function formatProtectionPrice(value, entryPrice, side) {
  const formattedPrice = formatPrice(value);
  const price = Number(value);
  const entry = Number(entryPrice);
  const direction = side === "long" ? 1 : side === "short" ? -1 : null;
  if (
    formattedPrice === "—"
    || !Number.isFinite(entry)
    || entry <= 0
    || direction === null
  ) {
    return formattedPrice;
  }
  const returnPct = direction * (price / entry - 1) * 100;
  const sign = returnPct > 0 ? "+" : "";
  return `${formattedPrice} (${sign}${returnPct.toFixed(2)}%)`;
}

function formatDateTime(value) {
  if (!value) return "—";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "—" : date.toLocaleString();
}

function formatDuration(value) {
  if (value === null || value === undefined || value === "") return "—";
  const numericValue = Number(value);
  if (!Number.isFinite(numericValue) || numericValue < 0) return "—";
  let seconds = Math.ceil(numericValue);
  const days = Math.floor(seconds / 86_400);
  seconds %= 86_400;
  const hours = Math.floor(seconds / 3_600);
  seconds %= 3_600;
  const minutes = Math.floor(seconds / 60);
  seconds %= 60;
  const parts = [];
  if (days) parts.push(`${days}d`);
  if (hours || days) parts.push(`${hours}h`);
  if (minutes || hours || days) parts.push(`${minutes}m`);
  parts.push(`${seconds}s`);
  return parts.join(" ");
}

function titleCase(value) {
  if (!value) return "—";
  if (value === "market_closed") return "Market Closed";
  const text = String(value).replaceAll("_", " ");
  return text.charAt(0).toUpperCase() + text.slice(1);
}
