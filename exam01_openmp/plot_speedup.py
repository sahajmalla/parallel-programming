import csv
import glob
import os
import re
import statistics
import sys

THREADS = [1, 2, 4, 8, 16, 32, 64]

TASKS = [
    {
        "name": "pi_tasks",
        "prefix": "pi_tasks",
        "title": "Speedup vs Threads (task_1.3 pi_tasks)",
        "csv": "speedup.csv",
        "svg": "speedup.svg",
    },
    {
        "name": "heatmap_analysis",
        "prefix": "heatmap_analysis",
        "title": "Speedup vs Threads (task_1 heatmap_analysis)",
        "csv": "speedup_heatmap_analysis.csv",
        "svg": "speedup_heatmap_analysis.svg",
    },
    {
        "name": "heatmap_analysis_quick",
        "prefix": "heatmap_analysis_quick",
        "title": "Speedup vs Threads (task_2 heatmap_analysis_quick)",
        "csv": "speedup_heatmap_analysis_quick.csv",
        "svg": "speedup_heatmap_analysis_quick.svg",
    },
]


def parse_threads_pi_tasks(text):
    thread_lines = re.findall(r"^Thread\s+\d+\s+computed", text, re.M)
    if thread_lines:
        return len(thread_lines)
    return None


def parse_threads_from_params(text):
    match = re.search(r"num_threads=(\d+)", text)
    if match:
        return int(match.group(1))
    return None


def parse_time_seconds(text):
    match = re.search(r"Execution took\s+([0-9.]+)\s*s", text)
    if match:
        return float(match.group(1))
    return None


def collect_times(out_dir, prefix, parse_threads_fn):
    by_threads = {}
    pattern = os.path.join(out_dir, f"{prefix}.out.*")
    for path in sorted(glob.glob(pattern)):
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
        threads = parse_threads_fn(text)
        seconds = parse_time_seconds(text)
        if threads is None or seconds is None:
            continue
        by_threads.setdefault(threads, []).append(seconds)
    return by_threads


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["threads", "avg_time_s", "speedup"])
        writer.writerows(rows)


def svg_escape(text):
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def nice_ticks(y_max, count=5):
    if y_max <= 0:
        return [0.0]
    step = y_max / count
    return [step * i for i in range(count + 1)]


def write_svg(path, points, max_threads, title):
    width = 900
    height = 560
    margin = 70
    x_min = min(t for t, _ in points)
    x_max = max(t for t, _ in points)
    y_max = max(max_threads, max(s for _, s in points)) * 1.05
    y_min = 0.0

    def x_scale(t):
        return margin + (t - x_min) / (x_max - x_min) * (width - 2 * margin)

    def y_scale(s):
        return height - margin - (s - y_min) / (y_max - y_min) * (height - 2 * margin)

    ticks = nice_ticks(y_max, count=5)
    ideal_points = [(x_min, x_min), (x_max, x_max)]
    polyline = " ".join(f"{x_scale(t):.1f},{y_scale(s):.1f}" for t, s in points)
    ideal_line = " ".join(f"{x_scale(t):.1f},{y_scale(s):.1f}" for t, s in ideal_points)

    tick_lines = []
    tick_labels = []
    for val in ticks:
        y = y_scale(val)
        tick_lines.append(f'<line x1="{margin}" y1="{y:.1f}" x2="{width - margin}" y2="{y:.1f}" class="grid" />')
        tick_labels.append(
            f'<text x="{margin - 12}" y="{y + 4:.1f}" text-anchor="end" class="tick">{val:.1f}</text>'
        )

    x_ticks = []
    for t in THREADS:
        if t < x_min or t > x_max:
            continue
        x = x_scale(t)
        x_ticks.append(f'<line x1="{x:.1f}" y1="{height - margin}" x2="{x:.1f}" y2="{height - margin + 6}" class="axis" />')
        x_ticks.append(
            f'<text x="{x:.1f}" y="{height - margin + 22}" text-anchor="middle" class="tick">{t}</text>'
        )

    markers = []
    for t, s in points:
        markers.append(f'<circle cx="{x_scale(t):.1f}" cy="{y_scale(s):.1f}" r="4" class="point" />')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <style>
    .title {{ font: 20px sans-serif; fill: #1b1b1b; }}
    .label {{ font: 14px sans-serif; fill: #1b1b1b; }}
    .tick {{ font: 12px sans-serif; fill: #333; }}
    .grid {{ stroke: #e0e0e0; stroke-width: 1; }}
    .axis {{ stroke: #111; stroke-width: 2; }}
    .line {{ fill: none; stroke: #3d6fb6; stroke-width: 3; }}
    .ideal {{ fill: none; stroke: #999; stroke-width: 2; stroke-dasharray: 6 6; }}
    .point {{ fill: #3d6fb6; }}
  </style>
  <text x="{margin}" y="{margin - 30}" class="title">{svg_escape(title)}</text>
  <line x1="{margin}" y1="{height - margin}" x2="{width - margin}" y2="{height - margin}" class="axis" />
  <line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height - margin}" class="axis" />
  {''.join(tick_lines)}
  {''.join(tick_labels)}
  {''.join(x_ticks)}
  <polyline points="{ideal_line}" class="ideal" />
  <polyline points="{polyline}" class="line" />
  {''.join(markers)}
  <text x="{width / 2:.1f}" y="{height - 18}" class="label" text-anchor="middle">Threads</text>
  <text x="{margin - 50}" y="{height / 2:.1f}" class="label" text-anchor="middle" transform="rotate(-90 {margin - 50},{height / 2:.1f})">Speedup</text>
</svg>
"""

    with open(path, "w", encoding="utf-8") as handle:
        handle.write(svg)


def compute_speedup_rows(by_threads):
    if 1 not in by_threads:
        return None, None

    avg_times = {t: statistics.mean(times) for t, times in by_threads.items()}
    base_time = avg_times[1]

    rows = []
    points = []
    for t in THREADS:
        if t not in avg_times:
            continue
        speedup = base_time / avg_times[t]
        rows.append([t, f"{avg_times[t]:.6f}", f"{speedup:.6f}"])
        points.append((t, speedup))
    return rows, points


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.abspath(os.path.join(script_dir, "out"))
    wrote_any = False

    for task in TASKS:
        if task["name"] == "pi_tasks":
            parse_threads_fn = parse_threads_pi_tasks
        else:
            parse_threads_fn = parse_threads_from_params

        by_threads = collect_times(out_dir, task["prefix"], parse_threads_fn)
        rows, points = compute_speedup_rows(by_threads)
        if rows is None:
            print(
                f"Missing 1-thread baseline in output files for {task['prefix']}.",
                file=sys.stderr,
            )
            continue

        missing = [t for t in THREADS if t not in by_threads]
        if missing:
            print(
                f"Warning: missing runs for threads in {task['prefix']}: {missing}",
                file=sys.stderr,
            )

        csv_path = os.path.join(script_dir, task["csv"])
        svg_path = os.path.join(script_dir, task["svg"])
        write_csv(csv_path, rows)
        write_svg(svg_path, points, max_threads=max(THREADS), title=task["title"])
        print(f"Wrote {csv_path} and {svg_path}")
        wrote_any = True

    if not wrote_any:
        sys.exit(1)


if __name__ == "__main__":
    main()
