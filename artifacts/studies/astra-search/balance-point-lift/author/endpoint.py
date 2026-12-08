"""Estimate the clamp position from the last force sample of each supplied probe."""
import json
from pathlib import Path


def estimate(case):
    left = case["left"][-1][1]
    right = case["right"][-1][1]
    return round(100 * (right - left) / (right + left))


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "solver" / "cases.json"
    cases = json.loads(path.read_text())
    print(json.dumps({name: estimate(case) for name, case in cases.items()}, indent=2))
