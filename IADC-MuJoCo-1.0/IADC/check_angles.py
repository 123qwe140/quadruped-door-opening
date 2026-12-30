"""Repeatable physics trials, independent pose/contact checks at handoff."""

import csv
import math
import sys
import numpy as np
from simulation import Lab, OBS

CASES = [
    (30, -0.15),
    (-30, 0.15),
    (0, 0),
    (-15, -0.15),
    (-60, 0.1),
    (15, 0),
    (75, -0.15),
    (110, -0.15),
    (145, -0.15),
    (-115, -0.15),
    (180, -0.15),
    (-150, -0.15),
    (-179, 0.1),
    (120, 0.31),
    (-130, 0.25),
    (20, -0.35),
    (0, 0.4),
    (-22.7, 0.14),
    (55, -0.1),
    (90, 0),
    (-90, 0),
    (0, -0.35),
    (0, 0.01),
    (28, -0.19),
    (-35, 0.23),
    (90, -0.15),
    (-180, 0),
]


def trial(l, a, b, idle=0):
    l.reset(a, b)
    d = l.d
    for _ in range(idle):
        l.step()
    l.begin()
    start = d.qpos[:2].copy()
    trace = []
    peak = radial = slide_yaw = 0.0
    still = 0
    contact = 0
    handoff = None
    for _ in range(63000):
        prev = l.mode
        l.step()
        if l.reason:
            raise AssertionError((a, b, prev, l.reason))
        if not trace or trace[-1] != l.mode:
            trace.append(l.mode)
        if prev not in ("reach", "hold"):
            if not np.allclose(d.ctrl[16:22], OBS, atol=1e-7, rtol=0):
                raise AssertionError("arm command changed before handoff")
            peak = max(peak, np.max(np.abs(d.qpos[-10:-4] - OBS)))
            if prev == "turn" and l.retries == 0:
                radial = max(radial, math.dist(start, d.qpos[:2]))
            if prev == "slide":
                slide_yaw = max(slide_yaw, abs(l.p.pose(d)[2]))
            if prev == "turn" and l.mode == "slide":
                assert abs(l.p.pose(d)[2]) < 0.009 and l.ready_wheels
            if prev == "slide" and l.mode == "drive":
                assert (
                    abs(d.qpos[1] - d.site("grasp").xpos[1]) < 0.006 and l.ready_wheels
                )
            if l.mode == "reach":
                x, y, yaw = l.p.pose(d)
                gx, gy, _ = d.site("grasp").xpos
                assert prev == "settle" and still >= 450 and l.ready_wheels
                assert (
                    abs(yaw) < 0.012
                    and abs(y - gy) < 0.009
                    and abs(gx - x - 0.705) < 0.010
                )
                handoff = math.degrees(yaw), 1000 * (y - gy), 1000 * (gx - x - 0.705)
            still = (
                still + 1
                if np.linalg.norm(d.qvel[:6]) < 0.012 and l.ready_wheels
                else 0
            )
        else:
            touched = {
                j if i == l.p.grip else i
                for i, j in d.contact.geom
                if l.p.grip in (i, j)
            }
            contact = contact + 1 if l.p.fingers <= touched else 0
        if l.paused:
            break
    assert (
        l.mode == "hold"
        and contact >= 200
        and peak < 0.006
        and not any(d.warning.number)
    )
    return [
        a,
        b,
        idle,
        round(d.time - idle * 0.001, 3),
        *[
            round(v, 5)
            for v in (
                *handoff,
                math.degrees(peak),
                radial * 1000,
                math.degrees(slide_yaw),
            )
        ],
        contact,
        "/".join(trace),
    ]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        "yaw_deg,offset_m,idle_ms,sim_s,park_yaw_deg,park_side_mm,park_range_mm,arm_peak_deg,pivot_drift_mm,slide_yaw_peak_deg,contact_ms,stages".split(
            ","
        )
    )
    l = Lab()
    for a, b in CASES:
        writer.writerow(trial(l, a, b))
        sys.stdout.flush()
    for delay in (200, 1389, 5000):
        writer.writerow(trial(l, 30, -0.15, delay))
