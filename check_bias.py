"""在默认混合扰动上叠加固定的光学坐标偏差，检查接触与几何验收是否一致。"""
import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "IADC-MuJoCo-1.0" / "IADC"))
from check_vision import Lab, trial
from vision import observe


def sensor_with_bias(delta_mm):
    offset = np.array(delta_mm, dtype=float) / 1000

    def sensor(d):
        frame = observe(d)
        return None if frame is None else replace(frame, point=frame.point + offset)

    return sensor


if __name__ == "__main__":
    lab = Lab()
    cases = [(0, 0, 0), (10, 0, 0), (-10, 0, 0), (0, 10, 0),
             (0, -10, 0), (0, 0, 10), (0, 0, -10), (0, 20, 0), (0, -20, 0)]
    with (ROOT / "固定偏差试验.csv").open("w", encoding="utf-8-sig", newline="") as f:
        for i, bias in enumerate(cases):
            lab.sensor = sensor_with_bias(bias)
            result = trial(lab, "混合", 30, -0.15, 42)
            row = dict(zip(("right_mm", "down_mm", "forward_mm"), bias))
            row.update(mode=lab.mode, **result)
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(bias, lab.mode, result["outcome"], result["park_side_mm"],
                  result["tcp_error_mm"], result["contact_ms"], flush=True)
