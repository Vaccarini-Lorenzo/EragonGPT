from html import escape
import math
from pathlib import Path

WIDTH = 780
HEIGHT = 440
PAD_LEFT = 74
PAD_RIGHT = 32
PAD_TOP = 72
PAD_BOTTOM = 58


def _nice_bounds(values: list[float]) -> tuple[float, float, float]:
    lo = min(values)
    hi = max(values)
    span = max(hi - lo, 0.2)
    raw_step = span / 5.0
    mag = 10 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    step = (1.0 if norm <= 1.5 else 2.0 if norm <= 3.0 else 5.0 if norm <= 7.0 else 10.0) * mag
    y_min = math.floor((lo - span * 0.08) / step) * step
    y_max = math.ceil((hi + span * 0.08) / step) * step
    return max(0.0, y_min), y_max, step


def save_loss_svg(
    path: Path,
    title: str,
    subtitle: str,
    series: list[dict],
    reference_line: tuple[float, str] | None = None,
    x_label: str = "Training Step",
    y_label: str = "Cross-Entropy Loss",
    legend_headers: tuple[str, str] = ("Series", "Final Loss"),
) -> None:
    if not series or not any(s["points"] for s in series):
        raise ValueError("Cannot plot empty loss series.")

    all_x = [pt[0] for s in series for pt in s["points"]]
    all_y = [pt[1] for s in series for pt in s["points"]]
    if reference_line is not None:
        all_y.append(reference_line[0])

    x_min, x_max = min(all_x), max(all_x)
    if x_max == x_min:
        x_max = x_min + 1
    y_min, y_max, y_step = _nice_bounds(all_y)

    plot_w = WIDTH - PAD_LEFT - PAD_RIGHT
    plot_h = HEIGHT - PAD_TOP - PAD_BOTTOM
    sx = lambda x: PAD_LEFT + (x - x_min) / (x_max - x_min) * plot_w
    sy = lambda y: PAD_TOP + (y_max - y) / (y_max - y_min) * plot_h

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
        '<style>'
        'text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }'
        '.title { font-size: 17px; font-weight: 700; fill: #0f172a; }'
        '.subtitle { font-size: 12px; fill: #475569; }'
        '.axis-label { font-size: 12px; font-weight: 600; fill: #334155; }'
        '.tick { font-size: 11px; fill: #64748b; }'
        '.legend { font-size: 11.5px; fill: #1e293b; font-weight: 500; }'
        '.legend-hdr { font-size: 10.5px; fill: #64748b; font-weight: 700; text-transform: uppercase; letter-spacing: 0.4px; }'
        '.legend-val { font-size: 11.5px; fill: #0f172a; font-weight: 700; font-variant-numeric: tabular-nums; }'
        '.ref-label { font-size: 11px; fill: #64748b; font-style: italic; }'
        '</style>',
        f'<rect x="1" y="1" width="{WIDTH - 2}" height="{HEIGHT - 2}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        f'<text x="{PAD_LEFT}" y="30" class="title">{escape(title)}</text>',
        f'<text x="{PAD_LEFT}" y="49" class="subtitle">{escape(subtitle)}</text>',
    ]

    # Horizontal grid + Y ticks
    y_val = y_min
    while y_val <= y_max + y_step * 0.01:
        py = sy(y_val)
        parts.append(
            f'<line x1="{PAD_LEFT}" y1="{py:.1f}" x2="{WIDTH - PAD_RIGHT}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{PAD_LEFT - 10}" y="{py + 4:.1f}" text-anchor="end" class="tick">{y_val:.2f}</text>'
        )
        y_val += y_step

    # Vertical grid + X ticks (5 evenly spaced)
    for i in range(6):
        xv = x_min + (x_max - x_min) * i / 5.0
        px = sx(xv)
        parts.append(
            f'<line x1="{px:.1f}" y1="{PAD_TOP}" x2="{px:.1f}" y2="{HEIGHT - PAD_BOTTOM}" stroke="#f1f5f9" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{px:.1f}" y="{HEIGHT - PAD_BOTTOM + 18}" text-anchor="middle" class="tick">{int(round(xv)):,}</text>'
        )

    # Axes border
    parts.append(
        f'<line x1="{PAD_LEFT}" y1="{PAD_TOP}" x2="{PAD_LEFT}" y2="{HEIGHT - PAD_BOTTOM}" stroke="#94a3b8" stroke-width="1.2"/>'
    )
    parts.append(
        f'<line x1="{PAD_LEFT}" y1="{HEIGHT - PAD_BOTTOM}" x2="{WIDTH - PAD_RIGHT}" y2="{HEIGHT - PAD_BOTTOM}" stroke="#94a3b8" stroke-width="1.2"/>'
    )

    # Optional reference line (e.g. uniform random baseline ln(V))
    if reference_line is not None:
        ref_y, ref_text = reference_line
        ry = sy(ref_y)
        parts.append(
            f'<line x1="{PAD_LEFT}" y1="{ry:.1f}" x2="{WIDTH - PAD_RIGHT}" y2="{ry:.1f}" '
            'stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="5 4"/>'
        )
        parts.append(
            f'<text x="{PAD_LEFT + 80}" y="{ry - 6:.1f}" text-anchor="start" class="ref-label">{escape(ref_text)}</text>'
        )

    # Plot curves
    for s in series:
        pts = s["points"]
        color = s["color"]
        dash = ' stroke-dasharray="6 4"' if s.get("dashed") else ""
        coords = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.4" stroke-linejoin="round" '
            f'stroke-linecap="round"{dash} points="{coords}"/>'
        )
        end_x, end_y = pts[-1]
        parts.append(f'<circle cx="{sx(end_x):.1f}" cy="{sy(end_y):.1f}" r="3.6" fill="{color}"/>')

    # Legend rendered as a clean 2-column aligned mini-table (top right)
    left_hdr, right_hdr = legend_headers
    max_name_len = max(len(left_hdr), *(len(s["label"]) for s in series))
    val_col_w = max(58, len(right_hdr) * 7 + 16)
    leg_w = max(195, 44 + int(max_name_len * 6.5) + val_col_w + 14)
    row_h = 18
    hdr_h = 22
    leg_x = WIDTH - PAD_RIGHT - leg_w - 8
    leg_y = PAD_TOP + 8
    leg_h = hdr_h + row_h * len(series) + 10
    val_x = leg_x + leg_w - 12

    parts.append(
        f'<rect x="{leg_x}" y="{leg_y}" width="{leg_w}" height="{leg_h}" rx="6" '
        'fill="#ffffff" fill-opacity="0.95" stroke="#cbd5e1" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{leg_x + 36}" y="{leg_y + 15}" class="legend-hdr">{escape(left_hdr)}</text>'
    )
    parts.append(
        f'<text x="{val_x}" y="{leg_y + 15}" text-anchor="end" class="legend-hdr">{escape(right_hdr)}</text>'
    )
    parts.append(
        f'<line x1="{leg_x + 8}" y1="{leg_y + hdr_h}" x2="{leg_x + leg_w - 8}" y2="{leg_y + hdr_h}" '
        'stroke="#e2e8f0" stroke-width="1"/>'
    )
    for idx, s in enumerate(series):
        row_y = leg_y + hdr_h + 15 + idx * row_h
        dash = ' stroke-dasharray="5 3"' if s.get("dashed") else ""
        end_val = s["points"][-1][1]
        if idx % 2 == 1:
            parts.append(
                f'<rect x="{leg_x + 4}" y="{row_y - 12}" width="{leg_w - 8}" height="{row_h}" '
                'rx="3" fill="#f8fafc"/>'
            )
        parts.append(
            f'<line x1="{leg_x + 10}" y1="{row_y - 4}" x2="{leg_x + 28}" y2="{row_y - 4}" '
            f'stroke="{s["color"]}" stroke-width="2.4"{dash}/>'
        )
        parts.append(
            f'<text x="{leg_x + 36}" y="{row_y}" class="legend">{escape(s["label"])}</text>'
        )
        parts.append(
            f'<text x="{val_x}" y="{row_y}" text-anchor="end" class="legend-val">{end_val:.2f}</text>'
        )

    # Axis titles
    parts.append(
        f'<text x="{PAD_LEFT + plot_w / 2:.1f}" y="{HEIGHT - 14}" text-anchor="middle" class="axis-label">{escape(x_label)}</text>'
    )
    parts.append(
        f'<text x="20" y="{PAD_TOP + plot_h / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 20 {PAD_TOP + plot_h / 2:.1f})">{escape(y_label)}</text>'
    )

    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _format_params(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def save_params_bar_svg(
    path: Path,
    title: str,
    subtitle: str,
    items: list[dict],
) -> None:
    if not items:
        raise ValueError("Cannot plot empty parameter list.")

    max_label_len = max(len(item["label"]) for item in items)
    pad_left = max(215, 24 + max_label_len * 7)
    pad_right = 76
    pad_top = 74
    pad_bottom = 58
    plot_w = WIDTH - pad_left - pad_right
    plot_h = HEIGHT - pad_top - pad_bottom

    log_min = 3.0  # 1K
    max_val = max(item["params"] for item in items)
    log_max = max(7.4, math.log10(max_val) + 0.45)
    sx = lambda v: pad_left + (math.log10(v) - log_min) / (log_max - log_min) * plot_w

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
        '<style>'
        'text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }'
        '.title { font-size: 17px; font-weight: 700; fill: #0f172a; }'
        '.subtitle { font-size: 12px; fill: #475569; }'
        '.axis-label { font-size: 12px; font-weight: 600; fill: #334155; }'
        '.tick { font-size: 11px; fill: #64748b; }'
        '.bar-label { font-size: 12px; fill: #1e293b; font-weight: 500; }'
        '.val-label { font-size: 12px; fill: #0f172a; font-weight: 700; }'
        '</style>',
        f'<rect x="1" y="1" width="{WIDTH - 2}" height="{HEIGHT - 2}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        f'<text x="32" y="30" class="title">{escape(title)}</text>',
        f'<text x="32" y="49" class="subtitle">{escape(subtitle)}</text>',
    ]

    # Log-scale vertical grid lines (1K, 10K, 100K, 1M, 10M)
    for exp in range(3, int(math.floor(log_max)) + 1):
        val = 10 ** exp
        px = sx(val)
        tick_text = f"{10 ** (exp - 6)}M" if exp >= 6 else f"{10 ** (exp - 3)}K"
        parts.append(
            f'<line x1="{px:.1f}" y1="{pad_top}" x2="{px:.1f}" y2="{HEIGHT - pad_bottom}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{px:.1f}" y="{HEIGHT - pad_bottom + 18}" text-anchor="middle" class="tick">{tick_text}</text>'
        )

    # Axes
    parts.append(
        f'<line x1="{pad_left}" y1="{pad_top}" x2="{pad_left}" y2="{HEIGHT - pad_bottom}" stroke="#94a3b8" stroke-width="1.2"/>'
    )
    parts.append(
        f'<line x1="{pad_left}" y1="{HEIGHT - pad_bottom}" x2="{WIDTH - pad_right}" y2="{HEIGHT - pad_bottom}" stroke="#94a3b8" stroke-width="1.2"/>'
    )

    row_step = plot_h / len(items)
    bar_h = min(30.0, row_step * 0.56)
    for i, item in enumerate(items):
        cy = pad_top + row_step * (i + 0.5)
        bx = pad_left
        bw = max(4.0, sx(item["params"]) - bx)
        parts.append(
            f'<text x="{pad_left - 12}" y="{cy + 4:.1f}" text-anchor="end" class="bar-label">{escape(item["label"])}</text>'
        )
        parts.append(
            f'<rect x="{bx:.1f}" y="{cy - bar_h / 2:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" '
            f'rx="4" fill="{item["color"]}" fill-opacity="0.88"/>'
        )
        parts.append(
            f'<text x="{bx + bw + 8:.1f}" y="{cy + 4:.1f}" class="val-label">{_format_params(item["params"])}</text>'
        )

    parts.append(
        f'<text x="{pad_left + plot_w / 2:.1f}" y="{HEIGHT - 14}" text-anchor="middle" class="axis-label">Trainable Parameters (log scale)</text>'
    )
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
