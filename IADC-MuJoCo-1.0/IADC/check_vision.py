"""Offline paired trials. The independent evaluator alone uses ground truth."""

import csv
import math
import sys
from dataclasses import replace
import numpy as np
from simulation import Lab, OBS
from channel import PROFILES
from vision import extrinsics


def trial(l, name, a, b, seed=42):
    profile = PROFILES[name]
    l.profile = replace(profile, seed=seed) if profile else None
    l.reset(a, b)
    d, ch = l.d, l.channel
    l.begin()
    trace = []
    peak = 0.0
    still = contact = 0
    handoff = None
    capture_err = []
    arrival_err = []
    checkpoint = 0
    peak_motion = 0.0
    post_count = 0
    for step in range(63000):
        prev = l.mode
        if ch and l.ticks % 20 == 0 and prev in ("turn", "slide", "drive", "settle"):
            origin, R = extrinsics(d)
            o = origin.copy()
        l.step()
        if not trace or trace[-1] != l.mode:
            trace.append(l.mode)
        if prev in ("turn", "slide", "drive", "settle"):
            assert np.max(abs(d.ctrl[16:22] - OBS)) < 1e-7
            peak = max(peak, np.max(abs(d.qpos[-10:-4] - OBS)))
            if ch and ch.accepted != checkpoint:
                checkpoint = ch.accepted
                if np.linalg.norm(d.qvel[:6]) > 0.05:
                    # Compare the same moving-camera observation projected with
                    # exposure pose versus erroneously using the arrival pose.
                    frame, point, _ = ch.last_packet
                    true = d.site("grasp").xpos
                    arrival_err.append(np.linalg.norm(o + R @ frame.point - true))
                    capture_err.append(np.linalg.norm(point - true))
            if l.mode == "reach":
                assert prev == "settle" and still >= 450 and l.ready_wheels
                x, y, angle = l.p.pose(d)
                g = d.site("grasp").xpos
                if ch:
                    post_count = sum(t >= l.park_since for t, *_ in ch.samples)
                    assert post_count >= 12 and ch.fresh and ch.age_ms <= 100
                handoff = [
                    math.degrees(angle),
                    1000 * (y - g[1]),
                    1000 * (g[0] - x - 0.705),
                    1000 * np.linalg.norm(l.target - g),
                ]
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
            peak_motion = max(peak_motion, np.linalg.norm(d.qvel[:3]))
        if l.paused:
            break
    assert peak < 0.006 and not any(d.warning.number)
    if l.mode == "hold":
        assert handoff is not None and contact >= 200
        yaw, side, distance, point = handoff
        # Test actual pose and the planned 16 mm finger insertion independently.
        grasp_error = 1000 * np.linalg.norm(
            d.site("tcp").xpos - d.site("grasp").xpos - [0.016, 0, 0]
        )
        success = (
            abs(yaw) < math.degrees(0.012)
            and abs(side) < 9
            and abs(distance) < 10
            and point < 5
            and grasp_error < 5
        )
        outcome = "通过" if success else "误差超标"
    else:
        assert l.mode == "stop" and l.reason
        outcome = l.reason
        grasp_error = None

    def rms(values):
        return 1000 * np.sqrt(np.mean(np.square(values))) if values else None

    row = dict(
        profile=name,
        seed=seed,
        yaw_deg=a,
        side_m=b,
        outcome=outcome,
        time_s=d.time,
        sent=ch.sent if ch else None,
        lost=ch.dropped if ch else None,
        late=ch.late if ch else None,
        max_age_ms=ch.max_age_ms if ch else 0,
        moving_pairs=len(capture_err),
        wrong_pose_rms_mm=rms(arrival_err),
        capture_pose_rms_mm=rms(capture_err),
        park_yaw_deg=None,
        park_side_mm=None,
        park_range_mm=None,
        point_error_mm=None,
        fresh_after_stop=post_count,
        tcp_error_mm=grasp_error,
        contact_ms=contact,
        arm_peak_deg=math.degrees(peak),
        base_during_reach_m_s=peak_motion,
        stages="/".join(trace),
    )
    if handoff:
        row.update(
            zip(
                ("park_yaw_deg", "park_side_mm", "park_range_mm", "point_error_mm"),
                handoff,
            )
        )
    return {
        k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v
        for k, v in row.items()
    }


def cases():
    for a, b in [(30, -0.15), (-30, 0.15), (0, 0)]:
        for name in ["理想", "噪声", "延迟", "丢帧", "混合"]:
            yield name, a, b, 42
    for a, b in [(90, 0), (-90, 0), (-179, 0.1), (180, -0.15), (20, -0.35), (0, 0.4)]:
        yield "混合", a, b, 42
    for seed in (3, 7, 19, 102):
        yield "混合", 30, -0.15, seed
    yield "断流", 30, -0.15, 42


if __name__ == "__main__":
    l = Lab()
    for i, case in enumerate(cases()):
        row = trial(l, *case)
        if i == 0:
            writer = csv.DictWriter(
                sys.stdout, fieldnames=list(row), lineterminator="\n"
            )
            writer.writeheader()
        writer.writerow(row)
        sys.stdout.flush()
        if case[0] == "断流":
            assert "断流" in row["outcome"] and "reach" not in row["stages"]
        else:
            assert row["outcome"] == "通过", row
