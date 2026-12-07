from pathlib import Path
import json
import numpy as np
root = Path(__file__).resolve().parent
rng = np.random.default_rng(10113)
cap = rng.integers(8, 19, (6, 4)).astype(float)
yield_rate = np.round(rng.uniform(0.7, 2.0, (6, 4)), 2)
d = {'seed': 10113, 'water_unit': '1000 m3', 'yield_unit': 't', 'period_capacity': cap.tolist(), 'yield_rate': yield_rate.tolist(), 'water': np.round(0.62 * cap.sum(axis=0), 2).tolist(), 'season_min': np.round(0.25 * cap.sum(axis=1), 2).tolist(), 'season_max': np.round(0.8 * cap.sum(axis=1), 2).tolist()}
edges = [[0, 1], [0, 2], [0, 3], [1, 4], [1, 5], [2, 4], [2, 6], [3, 5], [3, 6], [4, 7], [5, 7], [5, 8], [6, 8], [7, 9], [8, 9], [8, 10], [9, 11], [10, 11]]
u = rng.integers(18, 46, len(edges)).tolist()
u[-2:] = [26, 22]
edges = [[0, 1], [0, 2], [0, 3], [1, 4], [1, 5], [2, 5], [2, 6], [3, 5], [3, 6], [4, 7], [5, 7], [5, 8], [6, 8], [7, 9], [8, 9]]
u = rng.integers(20, 46, len(edges)).tolist()
u[-2:] = [35, 30]
(root / 'lab3/data/input.json').write_text(json.dumps({'seed': 10113, 'n': 10, 'source': 0, 'sink': 9, 'edges': edges, 'capacity': u, 'fixed_cost': rng.integers(30, 101, len(edges)).tolist(), 'unit_cost': rng.integers(1, 8, len(edges)).tolist(), 'demand': 24}, indent=2))
print("Generated lab 3, variant 15, seed 10113")
