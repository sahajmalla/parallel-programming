import csv
import glob
import os
import re
import statistics
import sys
import math

NODES_CONFIG = {
    1: 64,
    2: 128,
    4: 256,
    6: 384,
    8: 512
}

RANKS_TO_NODES = {v: k for k, v in NODES_CONFIG.items()}

DATASETS = [
    {"label": "matmul", "prefix": "matmul", "color": "#3d6fb6"}, # Blue
    {"label": "matmul_2", "prefix": "matmul_2", "color": "#d95f02"}, # Orange
]

def parse_ranks_from_text(text):
    match = re.search(r"Execution time with\s+(\d+)\s+ranks", text)
    if match:
        return int(match.group(1))
    return None

def parse_time_seconds(text):
    match = re.search(r"Execution time with\s+\d+\s+ranks:\s+([0-9.]+)\s*s", text)
    if match:
        return float(match.group(1))
    return None

def collect_times(out_dir, prefix):
    by_ranks = {}
    if prefix == "matmul":
        pattern = os.path.join(out_dir, "matmul.out.*")
    else:
        pattern = os.path.join(out_dir, f"{prefix}.out.*")
        
    for path in sorted(glob.glob(pattern)):
        basename = os.path.basename(path)
        if prefix == "matmul" and "matmul_2" in basename:
            continue
            
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
            
        ranks = parse_ranks_from_text(text)
        seconds = parse_time_seconds(text)
        
        if ranks is None or seconds is None:
            continue
            
        if ranks in RANKS_TO_NODES:
            by_ranks.setdefault(ranks, []).append(seconds)
            
    return by_ranks

def compute_speedup_points(by_ranks):
    base_ranks = 64
    if base_ranks not in by_ranks:
        return None
        
    avg_times = {r: statistics.mean(times) for r, times in by_ranks.items()}
    base_time = avg_times[base_ranks]
    
    points = []
    for r in sorted(avg_times.keys()):
        speedup = base_time / avg_times[r]
        points.append((r, speedup))
        
    return points

def svg_escape(text):
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )

def nice_ticks(y_max, count=5):
    if y_max <= 0: return [0.0]
    step = y_max / count
    return [step * i for i in range(count + 1)]

def write_combined_svg(path, all_points, title):
    width = 800
    height = 500
    margin = 80
    
    all_x = []
    all_y = []
    for points in all_points:
        if points:
            all_x.extend(p[0] for p in points)
            all_y.extend(p[1] for p in points)
            
    if not all_x:
        print(f"No data to plot")
        return

    x_min, x_max = 64, 512
    y_max = max(9, max(all_y)) * 1.05
    y_min = 0.0

    def x_scale(val):
        return margin + (val - x_min) / (x_max - x_min) * (width - 2 * margin)

    def y_scale(val):
        return height - margin - (val - y_min) / (y_max - y_min) * (height - 2 * margin)

    ticks_y = nice_ticks(y_max, count=8)
    ticks_x = [64, 128, 256, 384, 512]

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
    
    data_elements = []
    legend_elements = []
    
    leg_x = margin + 20
    leg_y = margin + 20
    
    legend_elements.append(f'<line x1="{leg_x}" y1="{leg_y}" x2="{leg_x+30}" y2="{leg_y}" class="ideal" />')
    legend_elements.append(f'<text x="{leg_x+40}" y="{leg_y+4}" class="legend">Ideal</text>')
    leg_y += 20
    
    for idx, dataset in enumerate(DATASETS):
        points = all_points[idx]
        if not points: continue
        
        color = dataset["color"]
        polyline = " ".join(f"{x_scale(n):.1f},{y_scale(s):.1f}" for n, s in points)
        
        data_elements.append(f'<polyline points="{polyline}" fill="none" stroke="{color}" stroke-width="3" />')
        
        for n, s in points:
            data_elements.append(f'<circle cx="{x_scale(n):.1f}" cy="{y_scale(s):.1f}" r="5" fill="{color}" stroke="white" stroke-width="2" />')
            if dataset["prefix"] == "matmul_2": # shift label down
                off = 15
            else:
                off = -10
            data_elements.append(f'<text x="{x_scale(n):.1f}" y="{y_scale(s)+off:.1f}" text-anchor="middle" font-size="10" fill="{color}">{s:.2f}x</text>')

        legend_elements.append(f'<line x1="{leg_x}" y1="{leg_y}" x2="{leg_x+30}" y2="{leg_y}" stroke="{color}" stroke-width="3" />')
        legend_elements.append(f'<text x="{leg_x+40}" y="{leg_y+4}" class="legend">{dataset["label"]}</text>')
        leg_y += 20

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
  
  <text x="{width/2}" y="{30}" class="title" text-anchor="middle">{svg_escape(title)}</text>
  
  <line x1="{margin}" y1="{height - margin}" x2="{width - margin}" y2="{height - margin}" class="axis" />
  <line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height - margin}" class="axis" />
  
  {''.join(grid_lines)}
  {''.join(labels)}
  
  <polyline points="{ideal_points}" class="ideal" />
  {''.join(data_elements)}
  {''.join(legend_elements)}
  
  <text x="{width / 2}" y="{height - 20}" class="label" text-anchor="middle">Total Processes (MPI Ranks)</text>
  <text x="{20}" y="{height / 2}" class="label" text-anchor="middle" transform="rotate(-90 {20},{height / 2})">Speedup (Relative to 64 Ranks)</text>
</svg>
"""
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(svg)

def write_combined_csv(path, all_points):
    data_map = {} # ranks -> [speedup1, speedup2]
    
    for i, points in enumerate(all_points):
        for n, s in points:
            if n not in data_map:
                data_map[n] = [None] * len(DATASETS)
            data_map[n][i] = s
            
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        headers = ["ranks", "ideal"] + [d["prefix"] for d in DATASETS]
        writer.writerow(headers)
        
        for n in sorted(data_map.keys()):
            # Ideal relative to 64
            ideal = n / 64.0
            row = [n, f"{ideal:.2f}"]
            for val in data_map[n]:
                row.append(f"{val:.6f}" if val is not None else "")
            writer.writerow(row)

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(script_dir, "out")
    if len(sys.argv) > 1:
        out_dir = sys.argv[1]

    print(f"Reading from {out_dir}")
    
    all_points = []
    
    for dataset in DATASETS:
        by_ranks = collect_times(out_dir, dataset["prefix"])
        points = compute_speedup_points(by_ranks)
        if points is None:
            print(f"Warning: Baseline (64 ranks) missing for {dataset['prefix']}")
            all_points.append([])
        else:
            all_points.append(points)
            
    csv_path = os.path.join(script_dir, "speedup_combined.csv")
    svg_path = os.path.join(script_dir, "speedup_combined.svg")
    
    write_combined_csv(csv_path, all_points)
    write_combined_svg(svg_path, all_points, "MPI Matrix Multiplication Speedup")
    
    print(f"Generated {csv_path}")
    print(f"Generated {svg_path}")

if __name__ == "__main__":
    main()
