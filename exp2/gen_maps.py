import json, math, os, random

MAP_SIZE = [30.0, 15.0, 3.0]
RES = 0.1
# planner.launch 使用地图左下角坐标系，代码会自动加上 (-15, -7.5, -0.01)
# 因此 start=(1.0, 1.0, 0.5) 对应世界坐标 (-14.0, -6.5, 0.5)
# goal=(28.0, 13.5, 0.5) 对应世界坐标 (13.0, 6.0, 0.5)
START_W = (-14.0, -6.5, 0.5)
GOAL_W  = (13.0, 6.0, 0.5)
SAFE_R  = 2.0  # 起点/终点 2m 内不放障碍物

# 面积 30*15=450 m^2：0.1->45, 0.2->90, 0.4->180（按原 json 80%圆柱 + 20%圆环）
DENSITIES = {
    "sparse": 45,
    "medium": 90,
    "dense":  180,
}

out_dir = os.path.expanduser("~/corto_ws/exp2/maps")

for name, total_n in DENSITIES.items():
    n_cir = int(round(total_n * 0.2))
    n_cyl = total_n - n_cir
    for seed in range(10):
        rng = random.Random(hash((name, seed)) & 0xffffffff)
        obstacles = []

        def valid_xy(x, y):
            d1 = math.hypot(x - START_W[0], y - START_W[1])
            d2 = math.hypot(x - GOAL_W[0], y - GOAL_W[1])
            return d1 > SAFE_R and d2 > SAFE_R

        # 生成圆环
        while len(obstacles) < n_cir:
            x = rng.uniform(-13.5, 13.5)
            y = rng.uniform(-6.5, 6.5)
            if not valid_xy(x, y):
                continue
            obstacles.append({
                "type": "circle",
                "x": x, "y": y, "z": rng.uniform(1.0, 2.0),
                "radius1": rng.uniform(0.55, 0.85),
                "radius2": rng.uniform(0.55, 0.85),
                "theta": rng.uniform(-0.6, 0.6),
                "thick": 0.2,
            })

        # 生成圆柱
        while len(obstacles) < total_n:
            x = rng.uniform(-13.5, 13.5)
            y = rng.uniform(-6.5, 6.5)
            if not valid_xy(x, y):
                continue
            obstacles.append({
                "type": "cylinder",
                "x": x, "y": y, "z": 0.0,
                "radius": rng.uniform(0.15, 0.48),
                "height": 3.0,
            })

        data = {
            "resolution": RES,
            "map_size": MAP_SIZE,
            "start": list(START_W),
            "goal": list(GOAL_W),
            "obstacles": obstacles,
        }
        path = os.path.join(out_dir, f"{name}_{seed}.json")
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
print("Generated 30 maps in", out_dir)
