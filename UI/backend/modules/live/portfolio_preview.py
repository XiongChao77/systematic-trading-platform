"""Render a public preview from the Live page's settled portfolio report."""

from datetime import date
from hashlib import sha256
import json
import logging
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

from trade.recording.portfolio_details import latest_portfolio_report


PREVIEW_SIZE = (1200, 630)
METRICS = (
    ("Cumulative Return", "total_return", ".2%"),
    ("Sharpe Ratio", "sharpe_zero_risk_free", ".2f"),
    ("Max Drawdown", "daily_max_drawdown", ".2%"),
)
logger = logging.getLogger(__name__)


def _image_version(path):
    from PIL import Image

    with Image.open(path, formats=["PNG"]) as image:
        if image.size != PREVIEW_SIZE:
            raise ValueError("Invalid portfolio preview dimensions")
        version = image.info.get("Valuation")
        image.verify()
        return version


def _render_preview(path, start, end, dates, returns, values, version, return_start):
    from matplotlib import dates as mdates
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    surface, ink, muted, blue = "#f4f6fa", "#17213a", "#4d5c72", "#246ca0"
    figure = Figure(figsize=(12, 6.3), dpi=100, facecolor=surface)
    canvas = FigureCanvasAgg(figure)
    figure.text(.06, .89, "Quantitative Platform", fontsize=16, color=blue, weight="bold")
    figure.text(.06, .806, "Live Portfolio Performance", fontsize=32, color=ink, weight="bold")
    figure.text(.06, .745, f"Returns since {return_start}  ·  Daily equity from {start} to {end} UTC", fontsize=14, color=muted)

    for left, (label, _, spec), value in zip((.06, .375, .69), METRICS, values, strict=True):
        card = figure.add_axes((left, .54, .25, .155), facecolor="white")
        card.set_xticks([])
        card.set_yticks([])
        for spine in card.spines.values():
            spine.set_color("#dce3ec")
        card.text(.07, .68, label, fontsize=13, color=muted, transform=card.transAxes)
        display = format(value, spec) if value is not None else "—"
        card.text(.07, .19, display, fontsize=24, color=ink, weight="bold", transform=card.transAxes)

    figure.text(.06, .467, "Portfolio Growth", fontsize=17, color=ink, weight="bold")
    chart = figure.add_axes((.108, .115, .808, .304), facecolor=surface)
    chart.set_axisbelow(True)
    chart.grid(axis="y", color="#dce3ec")
    chart.axhline(0, color="#a6b3c4", linewidth=.9)
    chart.plot(dates, returns, color=blue, linewidth=2.5, marker="o" if len(dates) == 1 else None)
    chart.fill_between(dates, 0, returns, color=blue, alpha=.10)
    chart.yaxis.set_major_locator(MaxNLocator(nbins=5))
    chart.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    if len(dates) == 1:
        chart.set_xticks(dates)
    else:
        chart.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=6))
    chart.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    chart.tick_params(axis="both", labelsize=11, length=0, pad=8, colors=muted)
    for spine in chart.spines.values():
        spine.set_visible(False)

    canvas.print_png(path, metadata={"Software": "Quantitative Platform", "Valuation": version})


def refresh_preview(report_root, destination, ready):
    try:
        existing_version = _image_version(destination)
    except (OSError, SyntaxError, ValueError):
        existing_version = None
        ready.clear()
    else:
        ready.set()

    report_path = latest_portfolio_report(report_root)
    if report_path is None:
        return
    report = json.loads(report_path.read_text(encoding="utf-8"))
    metrics = report["metrics"]
    if report["basis"] != "equity" or metrics is None:
        return
    start, end = date.fromisoformat(metrics["start"]), date.fromisoformat(metrics["end"])
    dates = [date.fromisoformat(point["date"]) for point in report["growth_series"]]
    returns = [float(point["return"]) for point in report["growth_series"]]
    values = [None if metrics[key] is None else float(metrics[key]) for _, key, _ in METRICS]
    displayed_numbers = [value for value in values if value is not None]
    if (
        not dates or dates[0] != start or dates[-1] != end
        or any(left >= right for left, right in zip(dates, dates[1:]))
        or any(not isfinite(value) for value in returns + displayed_numbers)
        or returns[-1] != values[0]
    ):
        raise ValueError("Inconsistent settled portfolio data for the preview")

    # Only public chart points and the displayed metrics affect the image.
    public_data = [metrics["return_start"], metrics["start"], metrics["end"], values, list(zip(dates, returns))]
    version = sha256(json.dumps(public_data, default=str).encode("utf-8")).hexdigest()
    if version == existing_version:
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".png", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        _render_preview(temporary, start, end, dates, returns, values, version, metrics["return_start"])
        if _image_version(temporary) != version:
            raise ValueError("Invalid generated portfolio preview")
        temporary.replace(destination)
        ready.set()
    finally:
        temporary.unlink(missing_ok=True)


def maintain_preview(report_root, destination, ready, stop):
    while not stop.is_set():
        try:
            refresh_preview(report_root, destination, ready)
        except Exception:
            logger.exception("Portfolio preview refresh failed")
        stop.wait(60)
