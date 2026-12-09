#!/usr/bin/env python3
"""
按 CORTO-Planner (RA-L 2026) 论文 Sec. V-A 与 medium_obstacles.json Schema
批量生成 Sparse (0.1), Medium (0.2), Dense (0.4 obs/m^2) 各 10 张地图。
"""

import argparse
import csv
import json
import math
import os
import random

MAP_SIZE = [30.0, 15.0, 3.0]
RESOLUTION = 0.1
AREA = MAP_SIZE[0] * MAP_SIZE[1]  # 450 m^2

# 论文 Sec. V-A 三种密度 (obs/m^2) -> 对应 45 / 90 / 180 个障碍物
DENSITIES = {
    "sparse": 0.1,
    "medium": 0.2,
    "dense": 0.4,
}

# 障碍物比例与参数分布（对齐 medium_obstacles.json 实测统计）
CIRCLE_RATIO = 0.20  # 20% circle, 80% cylinder
CYL_RADIUS_RANGE = (0.15, 0.50)
CYL_HEIGHT = 3.0
CIR_R1_RANGE = (0.55, 0.90)
CIR_R2_RANGE = (0.50, 0.80)
CIR_Z_RANGE = (1.0, 2.0)
CIR_THETA_RANGE = (-0.6, 0.6)
CIR_THICK = 0.2

# 起点与终点（世界中心坐标系: x in [-15, 15], y in [-7.5, 7.5], z in [0, 3]）
# 默认与 planner.launch 中的起终点保持一致，也可改为随机起终点
DEFAULT_START_WORLD = [-14.0, -6.5, 0.5]   # 对应 launch: (1.0, 1.0, 0.5)
DEFAULT_GOAL_WORLD = [6.8, 5.2, 0.5]       # 对应 launch: (21.8, 12.7, 0.5)

START_GOAL_CLEARANCE = 1.8  # 起终点周围最小安全净空 (m)
MIN_OBS_GAP = 0.35          # 障碍物之间的最小水平间距 (m)


def dist_2d(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def is_valid_xy(x, y, r, start, goal, placed, min_gap):
    if dist_2d((x, y), start) < r + START_GOAL_CLEARANCE:
        return False
    if dist_2d((x, y), goal) < r + START_GOAL_CLEARANCE:
        return False
    for px, py, pr in placed:
        if dist_2d((x, y), (px, py)) < r + pr + min_gap:
            return False
    return True


def generate_single_map(density, seed, random_endpoints=False):
    rng = random.Random(seed)
    half_x, half_y = MAP_SIZE[0] / 2.0, MAP_SIZE[1] / 2.0

    if random_endpoints:
        start = [
            round(rng.uniform(-13.0, -10.5), 2),
            round(rng.uniform(-5.5, 5.5), 2),
            round(rng.uniform(0.8, 1.5), 2),
        ]
        goal = [
            round(rng.uniform(10.5, 13.0), 2),
            round(rng.uniform(-5.5, 5.5), 2),
            round(rng.uniform(0.8, 1.5), 2),
        ]
    else:
        start = list(DEFAULT_START_WORLD)
        goal = list(DEFAULT_GOAL_WORLD)

    total_obs = int(round(AREA * density))
    n_circles = int(round(total_obs * CIRCLE_RATIO))
    n_cylinders = total_obs - n_circles

    obstacles = []
    placed = []  # (x, y, effective_radius)

    # 1. 生成圆环障碍物 (circle)
    for _ in range(n_circles):
        r1 = rng.uniform(*CIR_R1_RANGE)
        r2 = rng.uniform(*CIR_R2_RANGE)
        eff_r = max(r1, r2)
        for attempt in range(500):
            x = rng.uniform(-(half_x - 1.8), half_x - 1.8)
            y = rng.uniform(-(half_y - 1.6), half_y - 1.6)
            gap = MIN_OBS_GAP if attempt < 300 else 0.05
            if is_valid_xy(x, y, eff_r, start, goal, placed, gap):
                obstacles.append({
                    "type": "circle",
                    "x": x,
                    "y": y,
                    "z": rng.uniform(*CIR_Z_RANGE),
                    "radius1": r1,
                    "radius2": r2,
                    "theta": rng.uniform(*CIR_THETA_RANGE),
                    "thick": CIR_THICK,
                })
                placed.append((x, y, eff_r))
                break

    # 2. 生成圆柱障碍物 (cylinder)
    for _ in range(n_cylinders):
        r = rng.uniform(*CYL_RADIUS_RANGE)
        for attempt in range(500):
            x = rng.uniform(-(half_x - 0.8), half_x - 0.8)
            y = rng.uniform(-(half_y - 0.6), half_y - 0.6)
            gap = MIN_OBS_GAP if attempt < 300 else 0.05
            if is_valid_xy(x, y, r, start, goal, placed, gap):
                obstacles.append({
                    "type": "cylinder",
                    "x": x,
                    "y": y,
                    "z": 0.0,
                    "radius": r,
                    "height": CYL_HEIGHT,
                })
                placed.append((x, y, r))
                break

    return {
        "resolution": RESOLUTION,
        "map_size": MAP_SIZE,
        "start": start,
        "goal": goal,
        "obstacles": obstacles,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate CORTO-Planner benchmark maps.")
    parser.add_argument(
        "--out-dir",
        default=os.path.expanduser("~/corto_ws/src/planner/maps"),
        help="输出地图目录 (默认: ~/corto_ws/src/planner/maps)",
    )
    parser.add_argument("--num-maps", type=int, default=10, help="每种密度生成的地图数量 (默认: 10)")
    parser.add_argument("--base-seed", type=int, default=42, help="基础随机种子，保证可复现")
    parser.add_argument(
        "--random-endpoints",
        action="store_true",
        help="是否像 medium_obstacles.json 那样在左右两侧随机采样起终点",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    manifest_path = os.path.join(args.out_dir, "maps_manifest.csv")

    half_x, half_y = MAP_SIZE[0] / 2.0, MAP_SIZE[1] / 2.0
    rows = []

    for d_idx, (name, density) in enumerate(DENSITIES.items()):
        for i in range(args.num_maps):
            seed = args.base_seed + d_idx * 1000 + i
            data = generate_single_map(density, seed, args.random_endpoints)
            fname = f"{name}_{i}.json"
            fpath = os.path.join(args.out_dir, fname)
            with open(fpath, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)

            # 换算为 planner.launch 所需的 map-corner 坐标 (代码内会加 map_origin = (-15, -7.5, -0.01))
            sx, sy, sz = data["start"][0] + half_x, data["start"][1] + half_y, data["start"][2]
            gx, gy, gz = data["goal"][0] + half_x, data["goal"][1] + half_y, data["goal"][2]

            n_cyl = sum(1 for o in data["obstacles"] if o["type"] == "cylinder")
            n_cir = sum(1 for o in data["obstacles"] if o["type"] == "circle")
            rows.append([
                name, i, fpath, len(data["obstacles"]), n_cyl, n_cir,
                round(sx, 3), round(sy, 3), round(sz, 3),
                round(gx, 3), round(gy, 3), round(gz, 3),
            ])

        print(f"[OK] Generated {args.num_maps} maps for '{name}' (density={density} obs/m^2)")

    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "scenario", "index", "map_file", "total_obs", "n_cylinder", "n_circle",
            "start_pos_x", "start_pos_y", "start_pos_z",
            "goal_pos_x", "goal_pos_y", "goal_pos_z",
        ])
        writer.writerows(rows)

    print(f"[OK] Saved manifest to: {manifest_path}")


if __name__ == "__main__":
    main()
