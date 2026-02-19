import csv
import glob
import os
import re
import statistics
import sys

VALID_RANKS = (64, 128, 256, 384, 512)
DATASET_LABEL = "matmul"
DATASET_COLOR = "#3d6fb6"


def parse_first_valid_timing(text):
    pattern = r"Execution time with\s+(\d+)\s+ranks:\s+([0-9.]+)\s*s"
    for match in re.finditer(pattern, text):
        ranks = int(match.group(1))
        seconds = float(match.group(2))
        if ranks in VALID_RANKS:
            return ranks, seconds
    return None, None


def collect_times(out_dir):
    pattern = os.path.join(out_dir, "matmul.out.*")
    files = sorted(glob.glob(pattern))

    by_ranks = {}
    parsed_files = 0
    skipped_files = 0

    for path in files:
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()

        ranks, seconds = parse_first_valid_timing(text)
        if ranks is None or seconds is None:
            skipped_files += 1
            continue

        by_ranks.setdefault(ranks, []).append(seconds)
        parsed_files += 1

    stats = {
        "total_files": len(files),
        "parsed_files": parsed_files,
        "skipped_files": skipped_files,
    }
    return by_ranks, stats


def compute_speedup_points(by_ranks):
    base_ranks = 64
    if base_ranks not in by_ranks:
        return None

    avg_times = {r: statistics.mean(times) for r, times in by_ranks.items()}
    base_time = avg_times[base_ranks]

    points = []
    for ranks in sorted(avg_times.keys()):
        speedup = base_time / avg_times[ranks]
        points.append((ranks, speedup))
    return points


def svg_escape(text):
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def nice_ticks(y_max, count=8):
    if y_max <= 0:
        return [0.0]
    step = y_max / count
    return [step * i for i in range(count + 1)]


def write_svg(path, points, title):
    width = 800
    height = 500
    margin = 80

    if not points:
        empty_svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <style>
    .title {{ font: 20px sans-serif; fill: #1b1b1b; }}
    .info {{ font: 16px sans-serif; fill: #444; }}
  </style>
  <text x="{width/2}" y="40" class="title" text-anchor="middle">{svg_escape(title)}</text>
  <text x="{width/2}" y="{height/2}" class="info" text-anchor="middle">No valid speedup data (64-rank baseline missing).</text>
</svg>
"""
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(empty_svg)
        return

    x_min, x_max = 64, 512
    y_max = max(9, max(p[1] for p in points)) * 1.05
    y_min = 0.0

    def x_scale(val):
        return margin + (val - x_min) / (x_max - x_min) * (width - 2 * margin)

    def y_scale(val):
        return height - margin - (val - y_min) / (y_max - y_min) * (height - 2 * margin)

    ticks_y = nice_ticks(y_max, count=8)
    ticks_x = list(VALID_RANKS)

    grid_lines = []
    labels = []

    for val in ticks_y:
        y = y_scale(val)
        grid_lines.append(f'<line x1="{margin}" y1="{y:.1f}" x2="{width - margin}" y2="{y:.1f}" class="grid" />')
        labels.append(f'<text x="{margin - 10}" y="{y + 4:.1f}" text-anchor="end" class="tick">{val:.1f}</text>')

    for val in ticks_x:
        x = x_scale(val)
        grid_lines.append(f'<line x1="{x:.1f}" y1="{height - margin}" x2="{x:.1f}" y2="{margin}" class="grid" />')
        labels.append(f'<text x="{x:.1f}" y="{height - margin + 20}" text-anchor="middle" class="tick">{val}</text>')

    ideal_points = f"{x_scale(64):.1f},{y_scale(1):.1f} {x_scale(512):.1f},{y_scale(8):.1f}"
    polyline = " ".join(f"{x_scale(r):.1f},{y_scale(s):.1f}" for r, s in points)

    data_elements = [
        f'<polyline points="{polyline}" fill="none" stroke="{DATASET_COLOR}" stroke-width="3" />'
    ]
    for ranks, speedup in points:
        data_elements.append(
            f'<circle cx="{x_scale(ranks):.1f}" cy="{y_scale(speedup):.1f}" r="5" fill="{DATASET_COLOR}" stroke="white" stroke-width="2" />'
        )
        data_elements.append(
            f'<text x="{x_scale(ranks):.1f}" y="{y_scale(speedup)-10:.1f}" text-anchor="middle" font-size="10" fill="{DATASET_COLOR}">{speedup:.2f}x</text>'
        )

    leg_x = margin + 20
    leg_y = margin + 20
    legend_elements = [
        f'<line x1="{leg_x}" y1="{leg_y}" x2="{leg_x+30}" y2="{leg_y}" class="ideal" />',
        f'<text x="{leg_x+40}" y="{leg_y+4}" class="legend">Ideal</text>',
    ]
    leg_y += 20
    legend_elements.extend(
        [
            f'<line x1="{leg_x}" y1="{leg_y}" x2="{leg_x+30}" y2="{leg_y}" stroke="{DATASET_COLOR}" stroke-width="3" />',
            f'<text x="{leg_x+40}" y="{leg_y+4}" class="legend">{DATASET_LABEL}</text>',
        ]
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <style>
    .title {{ font: 20px sans-serif; fill: #1b1b1b; }}
    .label {{ font: 16px sans-serif; fill: #1b1b1b; }}
    .tick {{ font: 12px sans-serif; fill: #666; }}
    .grid {{ stroke: #e0e0e0; stroke-width: 1; stroke-dasharray: 4 4; }}
    .axis {{ stroke: #111; stroke-width: 2; }}
    .ideal {{ fill: none; stroke: #999; stroke-width: 2; stroke-dasharray: 5 5; }}
    .legend {{ font: 14px sans-serif; fill: #333; }}
  </style>

  <text x="{width/2}" y="30" class="title" text-anchor="middle">{svg_escape(title)}</text>

  <line x1="{margin}" y1="{height - margin}" x2="{width - margin}" y2="{height - margin}" class="axis" />
  <line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height - margin}" class="axis" />

  {''.join(grid_lines)}
  {''.join(labels)}

  <polyline points="{ideal_points}" class="ideal" />
  {''.join(data_elements)}
  {''.join(legend_elements)}

  <text x="{width / 2}" y="{height - 20}" class="label" text-anchor="middle">Total Processes (MPI Ranks)</text>
  <text x="20" y="{height / 2}" class="label" text-anchor="middle" transform="rotate(-90 20,{height / 2})">Speedup (Relative to 64 Ranks)</text>
</svg>
"""
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(svg)


def write_csv(path, points):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ranks", "ideal", "matmul"])
        for ranks, speedup in points:
            writer.writerow([ranks, f"{ranks / 64.0:.2f}", f"{speedup:.6f}"])


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(script_dir, "out")
    if len(sys.argv) > 1:
        out_dir = sys.argv[1]

    print(f"Reading from {out_dir}")
    by_ranks, parse_stats = collect_times(out_dir)

    points = compute_speedup_points(by_ranks)
    if points is None:
        print("Warning: Baseline (64 ranks) missing for matmul")
        points = []

    csv_path = os.path.join(script_dir, "speedup_combined.csv")
    svg_path = os.path.join(script_dir, "speedup_combined.svg")
    write_csv(csv_path, points)
    write_svg(svg_path, points, "MPI Matrix Multiplication Speedup")

    print(f"Matched files: {parse_stats['total_files']}")
    print(f"Parsed files: {parse_stats['parsed_files']}")
    print(f"Skipped files: {parse_stats['skipped_files']}")

    included = [f"{rank}:{len(by_ranks[rank])}" for rank in sorted(by_ranks.keys()) if rank in VALID_RANKS]
    print(f"Ranks included: {', '.join(included) if included else 'none'}")

    print(f"Generated {csv_path}")
    print(f"Generated {svg_path}")


if __name__ == "__main__":
    main()
