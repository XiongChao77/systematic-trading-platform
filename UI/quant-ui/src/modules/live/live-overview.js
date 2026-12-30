import { createChart, LineSeries } from "lightweight-charts";
import { formatMoney, pnlTone } from "../../shared/formatters.js";
import { loadLiveOverview, loadPortfolioAssets, releaseLiveViewer } from "./live-api.js";

const CRYPTO_VENUE_LABELS = new Map([
  ["binance", "Binance"],
  ["bitget", "Bitget"],
  ["bybit", "Bybit"],
]);
const DAY_MS = 86_400_000;
const GROWTH_FUTURE_DAYS = 2;
const money = new Intl.NumberFormat("en-US", {
  minimumFractionDigits: 2, maximumFractionDigits: 2, signDisplay: "negative",
});
const ratio = new Intl.NumberFormat("en-US", {
  style: "percent", minimumFractionDigits: 2, maximumFractionDigits: 2, signDisplay: "negative",
});
const feeRatio = new Intl.NumberFormat("en-US", {
  style: "percent", maximumFractionDigits: 5, signDisplay: "negative",
});
const count = new Intl.NumberFormat("en-US");
const inceptionDate = new Intl.DateTimeFormat("en-US", { dateStyle: "medium", timeZone: "UTC" });
const format = (value, formatter) => Number.isFinite(value) ? formatter.format(value) : "—";
const amount = value => format(value, money);
const percent = value => format(value, ratio);
const utcDate = value => new Date(value).toISOString().slice(0, 10);

function chartPoints(rows, field) {
  const points = [];
  for (const row of rows) {
    const previous = points.at(-1);
    if (previous && Date.parse(row.date) - Date.parse(previous.time) > DAY_MS) {
      points.push({ time: utcDate(Date.parse(previous.time) + DAY_MS) });
    }
    points.push({ time: row.date, value: row[field] });
  }
  return points;
}

export function mountOverview(container, context) {
  const controller = new AbortController();
  const viewerId = globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random()}`;
  const release = () => { releaseLiveViewer(viewerId).catch(() => {}); };
  let disposed = false;
  let loading = false;
  let liveLoading = false;
  let report;
  let liveItems = [];
  let liveMarkup = "";
  let growth;
  let growthLine;
  let drawdown;
  let drawdownLine;

  container.innerHTML = `
    <section class="module-page scroll-page live-page live-portfolio-page">
      <header class="page-header live-portfolio-header">
        <div>
          <h1>Live Portfolio Performance</h1>
          <p class="page-subtitle" data-role="portfolio-subtitle">Crypto exchanges</p>
        </div>
        <button type="button" class="back-button" data-action="strategies">Strategies →</button>
      </header>
      <div class="live-portfolio-top">
        <div class="live-portfolio-summary">
          <section class="panel live-portfolio-chart-panel">
            <h2>Performance Summary</h2>
            <p role="status" data-role="notice">Loading archived portfolio performance…</p>
            <dl class="live-portfolio-metrics" data-role="metrics"></dl>
          </section>
          <section class="panel live-portfolio-chart-panel">
            <h2>Live Assets</h2>
            <p role="status" data-role="live-status">Waiting for live data</p>
            <div data-role="live-metrics"></div>
          </section>
        </div>
        <div data-role="portfolio" hidden>
          <section class="panel live-portfolio-chart-panel">
            <div class="growth-header">
              <h2>Portfolio Growth</h2>
              <div class="growth-latest" data-role="growth-latest" hidden>
                <span data-role="growth-time"></span>
                <strong data-role="growth-equity"></strong>
              </div>
            </div>
            <p data-role="growth-status">Waiting for archived portfolio returns.</p>
            <div class="live-portfolio-chart" data-role="growth"></div>
          </section>
        </div>
      </div>
      <section class="live-portfolio-details" aria-label="Portfolio details">
        <p class="live-data-coverage" data-role="details-coverage" role="status">Waiting for archived trading statistics.</p>
        <div class="live-portfolio-breakdown">
          <section class="panel live-portfolio-chart-panel">
            <h2>Period Performance</h2>
            <p class="live-data-coverage">Returns and profit include open positions through the latest valuation. Missing equity records are shown as —.</p>
            <div class="live-portfolio-table-wrap">
              <table class="live-portfolio-table">
                <thead><tr><th scope="col">Period</th><th scope="col">Return</th>
                  <th scope="col">Profit</th><th scope="col">Trades</th><th scope="col">Win Rate</th></tr></thead>
                <tbody data-role="periods"></tbody>
              </table>
            </div>
          </section>
          <section class="panel live-portfolio-chart-panel">
            <h2>Trading Statistics</h2>
            <dl class="live-portfolio-metrics" data-role="trading"></dl>
            <p class="live-data-coverage">Trades count closing orders. Trade PnL and profit factor are gross, before fees.</p>
          </section>
          <section class="panel live-portfolio-chart-panel">
            <h2>Trading Costs</h2>
            <dl class="live-portfolio-metrics" data-role="costs"></dl>
            <p class="live-data-coverage">Fees / Gross PnL uses net realized trading PnL before fees, excluding funding.</p>
          </section>
          <section class="panel live-portfolio-chart-panel">
            <h2>Monthly Returns</h2>
            <table class="live-portfolio-table">
              <thead><tr><th scope="col">Month</th><th scope="col">Return</th></tr></thead>
              <tbody data-role="monthly-returns"></tbody>
            </table>
          </section>
        </div>
        <section class="panel live-portfolio-chart-panel" data-role="drawdown-panel" hidden>
          <h2>Drawdown</h2>
          <div class="live-portfolio-chart live-portfolio-drawdown" data-role="drawdown"></div>
        </section>
      </section>
    </section>`;
  const find = role => container.querySelector(`[data-role="${role}"]`);
  container.querySelector('[data-action="strategies"]').addEventListener("click", () => {
    context.navigate("live", { view: "strategies" });
  });

  function renderCards(role, cards) {
    find(role).innerHTML = cards.map(([label, key]) =>
      `<div class="panel"><dt data-role="${key}-label">${label}</dt><dd data-role="${key}">—</dd></div>`,
    ).join("");
  }

  renderCards("metrics", [
    ["Cumulative Return", "return"],
    ["Annualized Return", "annualized-return"],
    ["Sharpe Ratio", "sharpe"],
    ["Calmar Ratio", "calmar"],
    ["Max Drawdown", "max-drawdown"],
    ["Max Drawdown Duration", "drawdown-duration"],
  ]);
  const tradingCards = [
    ["Total Trades", "total_trades", count],
    ["Win Rate", "win_rate", ratio],
    ["Profit Factor (Gross)", "profit_factor", money],
    ["Average Trade PnL", "average_trade", money, true],
    ["Average Win", "average_win", money, true],
    ["Average Loss", "average_loss", money, true],
    ["Best Trade", "best_trade", money, true],
    ["Worst Trade", "worst_trade", money, true],
    ["Long Win Rate", "long_win_rate", ratio],
    ["Short Win Rate", "short_win_rate", ratio],
  ];
  const costCards = [
    ["Total Trading Fees", "trading_fees", money],
    ["Effective Fee Rate", "effective_fee_rate", feeRatio],
    ["Fees / Gross PnL", "fees_to_gross_pnl", ratio],
  ];
  renderCards("trading", tradingCards);
  renderCards("costs", costCards);

  function renderValue(element, value, formatter, tone = "") {
    element.textContent = format(value, formatter);
    element.className = Number.isFinite(value) ? tone : "portfolio-warning";
  }

  function renderRows(role, rows, columns) {
    const body = find(role);
    body.replaceChildren();
    for (const [label, ...values] of rows) {
      const row = body.insertRow();
      const heading = document.createElement("th");
      heading.scope = "row";
      heading.textContent = label;
      row.append(heading);
      columns.forEach(([formatter, signed], index) => {
        const cell = row.insertCell();
        const value = values[index];
        renderValue(cell, value, formatter, signed ? pnlTone(value) : "");
        if (role === "monthly-returns" && Number.isFinite(value) && value !== 0) {
          // Use a fixed scale so equal returns keep the same tint across reports.
          cell.style.setProperty("--return-tint", `${5 + 13 * Math.min(Math.abs(value) / 0.10, 1)}%`);
        }
      });
    }
  }

  function renderDetails(details) {
    find("details-coverage").textContent = details
      ? `Archived portfolio trades · ${details.coverage_start} to ${details.as_of.slice(0, 16).replace("T", " ")} UTC · USDT`
      : "Waiting for archived trading statistics.";
    renderRows("periods", details ? details.periods.map(row => [
      row.label, row.return, row.profit, row.trades, row.win_rate,
    ]) : ["Today", "This Week", "This Month", "This Year", "All Time"].map(label => [label]),
    [[ratio, true], [money, true], [count], [ratio]]);
    renderRows("monthly-returns", details ? details.monthly_returns.map(row => [
      row.month + (row.partial ? (row.month === details.period_date.slice(0, 7) ? " · MTD" : " · Partial") : ""),
      row.return,
    ]) : [["—"]], [[ratio, true]]);
    for (const [, key, formatter, signed] of tradingCards) {
      const value = details?.trading[key];
      renderValue(find(key), value, formatter, signed ? pnlTone(value) : "");
    }
    for (const [, key, formatter] of costCards) {
      renderValue(find(key), details?.costs[key], formatter, "portfolio-warning");
    }
  }
  renderDetails(null);

  function renderGrowth(details) {
    const data = chartPoints(details.growth_series, "return");
    const status = find("growth-status");
    status.classList.toggle("portfolio-warning", !data.length);
    status.textContent = data.length
      ? "Cumulative return includes unrealized PnL and adjusts for deposits and withdrawals."
      : "Waiting for archived portfolio returns.";
    if (data.length) {
      const lastDay = Date.parse(data.at(-1).time);
      for (let offset = 1; offset <= GROWTH_FUTURE_DAYS; offset += 1) {
        data.push({ time: utcDate(lastDay + offset * DAY_MS) });
      }
    }
    growthLine.setData(data);
    if (data.length) growth.timeScale().setVisibleLogicalRange({ from: 0, to: data.length - 1 });
  }

  function renderLive() {
    const venues = new Map();
    for (const item of liveItems) {
      const venue = item.venue.toLowerCase();
      if (!CRYPTO_VENUE_LABELS.has(venue) || !item.strategy_id || item.status === "stopped") continue;
      if (!venues.has(venue)) venues.set(venue, new Map());
      const accounts = venues.get(venue);
      const strategyId = item.strategy_id;
      if (!accounts.has(strategyId)) accounts.set(strategyId, { baselines: new Set(), snapshot: null });
      const account = accounts.get(strategyId);
      if (Number.isFinite(item.initial_balance)) account.baselines.add(item.initial_balance);
      const observed = Date.parse(item.account_updated_at);
      if (item.available && Number.isFinite(item.balance) && Number.isFinite(item.equity)
          && Number.isFinite(observed) && (!account.snapshot || observed > account.snapshot.observed)) {
        account.snapshot = { observed, equity: item.equity, balance: item.balance };
      }
    }

    let totalEquity = 0;
    let oldestObservation = Infinity;
    let incomplete = false;
    let markup = "";
    for (const [venue, label] of CRYPTO_VENUE_LABELS) {
      const accounts = venues.get(venue);
      if (!accounts) continue;
      const values = [...accounts.values()];
      const complete = values.every(account => account.snapshot);
      const balance = complete ? values.reduce((sum, account) => sum + account.snapshot.balance, 0) : null;
      const equity = complete ? values.reduce((sum, account) => sum + account.snapshot.equity, 0) : null;
      const initial = values.every(account => account.baselines.size === 1)
        ? values.reduce((sum, account) => sum + account.baselines.values().next().value, 0) : null;
      if (complete) {
        oldestObservation = Math.min(oldestObservation, ...values.map(account => account.snapshot.observed));
        totalEquity += equity;
      } else {
        totalEquity = NaN;
      }
      incomplete ||= !complete || initial === null;
      const pnl = complete ? equity - balance : null;
      markup += `<div class="live-portfolio-venue">
        ${venues.size > 1 ? `<h3>${label}</h3>` : ""}
        <dl class="live-portfolio-metrics">
          <div class="panel"><dt>Initial Balance</dt><dd class="${initial === null ? "portfolio-warning" : ""}">${amount(initial)}</dd></div>
          <div class="panel"><dt title="Sum of strategy balances, excluding unallocated funds and unrealized PnL">Total Balance</dt><dd class="${balance === null ? "portfolio-warning" : ""}">${amount(balance)}</dd></div>
          <div class="panel"><dt>Unrealized PnL</dt><dd class="${pnl === null ? "portfolio-warning" : pnlTone(pnl)}">${formatMoney(pnl, true)}</dd></div>
          <div class="panel"><dt>Allocated Equity</dt><dd class="${equity === null ? "portfolio-warning" : "portfolio-equity"}">${amount(equity)}</dd></div>
        </dl>
      </div>`;
    }
    const latest = find("growth-latest");
    latest.hidden = !Number.isFinite(totalEquity) || !Number.isFinite(oldestObservation);
    if (!latest.hidden) {
      const timestamp = new Date(oldestObservation).toISOString().slice(0, 19).replace("T", " ");
      find("growth-time").textContent = `Portfolio equity · ${timestamp} UTC`;
      find("growth-equity").textContent = `${amount(totalEquity)} USDT`;
    }
    if (markup !== liveMarkup) {
      find("live-metrics").innerHTML = markup;
      liveMarkup = markup;
    }
    find("live-status").textContent = !venues.size ? "Waiting for live crypto accounts."
      : incomplete ? "Some account data is unavailable." : "";
  }

  async function refreshLive() {
    if (liveLoading || disposed || document.hidden) return;
    liveLoading = true;
    try {
      const payload = await loadPortfolioAssets({ viewerId, signal: controller.signal });
      if (disposed) return;
      liveItems = payload.items;
    } catch {
      if (disposed) return;
      liveItems = [];
    } finally {
      liveLoading = false;
    }
    renderLive();
  }

  function render(payload) {
    const { metrics, growth_series: rows } = payload;
    report = payload;
    const startDate = inceptionDate.format(new Date(metrics?.return_start ?? payload.strategy_start));
    find("portfolio-subtitle").textContent = `Portfolio · USDT · Since ${startDate}`;
    renderValue(find("return"), metrics?.total_return, ratio, pnlTone(metrics?.total_return));
    renderValue(find("annualized-return"), metrics?.annualized_return, ratio, pnlTone(metrics?.annualized_return));
    find("annualized-return-label").title = metrics?.days < 365
      ? "Estimated annualized return based on the available valuation period." : "";
    renderValue(find("sharpe"), metrics?.sharpe_zero_risk_free, money);
    renderValue(find("calmar"), metrics?.calmar, money);
    renderValue(find("max-drawdown"), metrics?.daily_max_drawdown, ratio, "negative");
    const duration = metrics?.longest_drawdown;
    find("drawdown-duration").classList.toggle("portfolio-warning", !metrics || duration?.recovered === false);
    find("drawdown-duration").textContent = duration
      ? `${duration.days} days${duration.recovered ? "" : " (unrecovered)"}` : metrics ? "0 days" : "—";
    find("portfolio").hidden = false;
    find("drawdown-panel").hidden = false;
    renderDetails(payload);

    if (!growth) {
      const styles = getComputedStyle(find("growth"));
      const color = token => styles.getPropertyValue(token).trim();
      const options = { autoSize: true, localization: { locale: "en-US" } };
      growth = createChart(find("growth"), options);
      growthLine = growth.addSeries(LineSeries, {
        color: color("--portfolio-blue"), priceFormat: { type: "custom", formatter: percent, minMove: 0.0001 },
      });
      drawdown = createChart(find("drawdown"), options);
      drawdownLine = drawdown.addSeries(LineSeries, {
        color: color("--negative"), priceFormat: { type: "custom", formatter: percent },
      });
    }
    renderGrowth(payload);
    drawdownLine.setData(chartPoints(rows, "drawdown"));
    drawdown.timeScale().fitContent();
    renderLive();
  }

  async function refresh() {
    if (loading || disposed) return;
    loading = true;
    try {
      const payload = await loadLiveOverview({ signal: controller.signal });
      if (disposed) return;
      const { metrics } = payload;
      const stale = metrics && metrics.end < utcDate(Date.now() - DAY_MS);
      find("notice").classList.toggle("portfolio-warning", !payload.available || !metrics || stale);
      if (!payload.available || payload.basis !== "equity") {
        find("notice").textContent = "Waiting for the daily equity report.";
      } else {
        find("notice").textContent = metrics
          ? `Daily equity · ${metrics.start} to ${metrics.end} UTC · ${metrics.observations} observations${stale ? " · Update pending" : ""}`
          : "Waiting for archived portfolio valuations.";
        if (payload.updated_at !== report?.updated_at || payload.runner_id !== report?.runner_id) render(payload);
      }
    } catch {
      if (disposed) return;
      find("notice").classList.add("portfolio-warning");
      find("notice").textContent = report
        ? `Refresh failed. Showing the report from ${report.updated_at}.`
        : "The daily portfolio report is temporarily unavailable.";
    } finally {
      loading = false;
    }
  }

  const timer = setInterval(refresh, 60_000);
  const liveTimer = setInterval(refreshLive, 1_000);
  document.addEventListener("visibilitychange", refreshLive);
  window.addEventListener("pagehide", release);
  refreshLive();
  refresh();
  return () => {
    disposed = true;
    controller.abort();
    clearInterval(timer);
    clearInterval(liveTimer);
    document.removeEventListener("visibilitychange", refreshLive);
    window.removeEventListener("pagehide", release);
    release();
    growth?.remove();
    drawdown?.remove();
  };
}
