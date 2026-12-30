"""Single wrist-camera 'Folded-Arm Patrol Front View -> Unfold to Scan & Grasp' scheme.

Strict ZERO-CHEAT conditions (identical to T3_full_nocheat & mono_v2_eval.py):
- Only 1 physical camera (wrist RGB)
- Real wheel-median + IMU odometry from boot local (0, 0, HEIGHT), yaw=0 (unknown wall yaw o.yaw)
- Arm joint encoder bias (+-0.35 deg) + noise (0.05 deg) -- including while arm is folded in patrol!
- Hand-eye calibration error (+-2 mm, +-0.8 deg) + camera pixel noise (sigma=3) + gain (+-5%)
- Zero mj_contactForce / contact geom ID cheats

Workflow:
1. Patrol & Navigation (arm folded compactly at Q_PATROL, J6=-90 deg -> 120.7 deg landscape front view):
   - No corridor arm swinging! Sees all 3 corridor doors + walls + floor obstacles in 1 wide frame.
   - Estimates true corridor wall normal psi_wall from multi-door corridor context & rejects ajar doors (15/35 deg).
   - Navigates & docks in front of target door with arm stowed in Q_PATROL.
2. Arrive -> Unfold Arm (Q_PATROL -> p.ready, 1.2 s) -> Active-Parallax Self-Cal & Visual-Servo Grasp & Push:
   - Unfolds to portrait wrist manipulation view, runs locate_selfcal + visual servo + compliant push.
3. Post-passage -> Re-fold arm back to Q_PATROL patrol pose.
"""
import collections
import concurrent.futures
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares

from fixture import scene
from free_eye import Eye, PITCH, HX, HY, LANE, START, config, smooth, drive
from passage import END, HEIGHT, SWEEP_END, TOTAL, reference, RETRACT, mix
from door_run import plan
from detector import perceive, F
from image_features import masks, upright
from camera_fixture import capture
import door_reference as ref

from no_cheat_eval import (
    RealOdom,
    PhysicalMonitor,
    wrap_angle,
    euler_zyx_to_mat,
)
from mono_v2_eval import (
    DoorFrame,
    extract_door_obs,
    solve_hinge_given_psi,
    fit_door_frame_multiview,
    locate_selfcal,
)

# Compact folded forward-looking patrol pose: rel_pos=[0.24, -0.08, 0.51], pitch=-6 deg, 120.7 deg HFOV landscape
Q_PATROL = np.radians([0.0, 15.0, -20.0, 0.0, 16.0, -90.0])


def extract_panel_from_cc(mask, stats_k, O, T, cx_img, cy_img):
    """Extract door vertical edge rays (eL, eR) and top/bottom foreshortening yaw psi from a landscape/portrait mask CC."""
    H_img, W_img = mask.shape
    x0, y0, w0, h0, area = stats_k
    if area < 2000 or w0 < 32 or h0 < 60:
        return None
    if x0 <= 2 or x0 + w0 >= W_img - 2:
        return None

    # Interior rows (middle 25%..75% of panel height)
    ys = np.arange(max(y0 + int(0.22 * h0), 5), min(y0 + int(0.78 * h0), H_img - 5), 4)
    l_cols, r_cols, l_rows = [], [], []
    for j in ys:
        xs = np.where(mask[j] > 0)[0]
        if xs.size < 28:
            continue
        l_cols.append(int(xs[0]))
        r_cols.append(int(xs[-1]))
        l_rows.append(int(j))
    if len(l_cols) < 5:
        return None

    l_mid = float(np.median(l_cols))
    r_mid = float(np.median(r_cols))
    j_mid = float(np.median(l_rows))
    if l_mid < 2 or r_mid > W_img - 3 or r_mid - l_mid < 30:
        return None

    def ray_at(u, v):
        return T.T @ np.array([(u - cx_img) / F, (v - cy_img) / F, 1.0])

    rL_mid = ray_at(l_mid, j_mid)
    rR_mid = ray_at(r_mid, j_mid)
    if np.hypot(rL_mid[0], rL_mid[1]) < 0.2 or np.hypot(rR_mid[0], rR_mid[1]) < 0.2:
        return None
    eL = rL_mid[:2] / np.hypot(rL_mid[0], rL_mid[1])
    eR = rR_mid[:2] / np.hypot(rR_mid[0], rR_mid[1])

    xs_span = np.arange(x0 + max(4, int(0.10 * w0)), x0 + w0 - max(4, int(0.10 * w0)), 2)
    top_y, bot_y, valid_x = [], [], []
    for c in xs_span:
        col = np.where(mask[:, c] > 0)[0]
        if col.size < 35:
            continue
        top_y.append(int(col[0]))
        bot_y.append(int(col[-1]))
        valid_x.append(int(c))

    psi_obs = None
    psi_weight = 0.0
    if len(valid_x) >= 10:
        vx = np.array(valid_x, float)
        ty = np.array(top_y, float)
        by = np.array(bot_y, float)

        def fit_check(xv, yv):
            a, b = np.polyfit(xv, yv, 1)
            res = np.abs(yv - (a * xv + b))
            inl = res < max(2.0, np.percentile(res, 75))
            if inl.sum() >= 7:
                a, b = np.polyfit(xv[inl], yv[inl], 1)
                res = np.abs(yv - (a * xv + b))
            return a, b, float(np.percentile(res, 85))

        at, bt, rt = fit_check(vx, ty)
        ab, bb, rb = fit_check(vx, by)
        top_ok = (np.min(ty) > 4) and (rt < 3.0)
        bot_ok = (np.max(by) < H_img - 5) and (rb < 3.0)

        if top_ok and bot_ok:
            rLt = ray_at(l_mid, at * l_mid + bt)
            rLb = ray_at(l_mid, ab * l_mid + bb)
            rRt = ray_at(r_mid, at * r_mid + bt)
            rRb = ray_at(r_mid, ab * r_mid + bb)
            span_L = rLt[2] / np.hypot(rLt[0], rLt[1]) - rLb[2] / np.hypot(rLb[0], rLb[1])
            span_R = rRt[2] / np.hypot(rRt[0], rRt[1]) - rRb[2] / np.hypot(rRb[0], rRb[1])
            if span_L > 0.05 and span_R > 0.05:
                ratio = span_L / span_R
                vec_LR = ratio * eR - eL
                if np.linalg.norm(vec_LR) > 0.05:
                    d_L = 0.90 / np.linalg.norm(vec_LR)
                    P_L = O[:2] + d_L * eL
                    P_R = O[:2] + (d_L * ratio) * eR
                    dy_vec = P_L - P_R
                    psi_obs = math.atan2(-dy_vec[0], dy_vec[1])
                    psi_weight = float((r_mid - l_mid) ** 2)
        elif top_ok:
            rLt = ray_at(l_mid, at * l_mid + bt)
            rRt = ray_at(r_mid, at * r_mid + bt)
            if rLt[2] > 0.05 and rRt[2] > 0.05:
                dy_vec = rLt[:2] / rLt[2] - rRt[:2] / rRt[2]
                psi_obs = math.atan2(-dy_vec[0], dy_vec[1])
                psi_weight = 0.5 * float((r_mid - l_mid) ** 2)

    return dict(
        O=O[:2].copy(),
        eL=eL,
        eR=eR,
        width_px=float(r_mid - l_mid),
        bbox=(int(x0), int(y0), int(w0), int(h0)),
        psi=psi_obs,
        psi_w=psi_weight,
    )


def analyze_patrol_frame(raw, O, T, hit):
    """Analyze wide 120-deg landscape patrol frame: target panel + neighboring corridor doors for wall normal & ajar check."""
    prob, pt, (hx, hy, hw, hh), D = hit
    _, door = masks(raw)
    H_img, W_img = door.shape
    cx, cy = int(hx + hw * 0.5), int(hy + hh * 0.5)

    n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(door, 8)
    panels = []
    target_idx = None
    best_dist = 1e9
    for k in range(1, n_cc):
        x0, y0, w0, h0, area = stats[k]
        if area < 2000 or w0 < 32 or h0 < 60:
            continue
        p_obs = extract_panel_from_cc((lab == k).astype(np.uint8), stats[k], O, T, 600.0, 360.0)
        if p_obs is None:
            continue
        idx = len(panels)
        panels.append(p_obs)
        if x0 - 15 <= cx <= x0 + w0 + 15 and y0 - 15 <= cy <= y0 + h0 + 15:
            target_idx = idx
            best_dist = 0.0
        else:
            d_cc = abs((x0 + w0 * 0.5) - cx)
            if d_cc < best_dist:
                best_dist = d_cc
                target_idx = idx

    if target_idx is None:
        return None
    target_obs = panels[target_idx]
    target_obs["pt"] = pt[:2].copy()
    neighbors = [p for i, p in enumerate(panels) if i != target_idx]

    # Estimate corridor wall normal & wall plane from ALL neighboring closed panels!
    wall_psi = None
    ajar_evidence = None
    if neighbors:
        n_psis = [(p["psi"], p["psi_w"]) for p in neighbors if p["psi"] is not None and p["psi_w"] > 0]
        if n_psis:
            ws = np.array([z[1] for z in n_psis])
            ps = np.array([z[0] for z in n_psis])
            wall_psi = float(np.sum(ws * ps) / np.sum(ws))

        # Even stronger: if >=2 neighbors exist, their 3D hinge line directly defines corridor wall orientation!
        if wall_psi is not None:
            t_wall = np.array([-math.sin(wall_psi), math.cos(wall_psi)])
            n_wall = np.array([math.cos(wall_psi), math.sin(wall_psi)])
            n_centers = []
            for nb in neighbors:
                M = np.column_stack([nb["eL"], -nb["eR"]])
                if abs(np.linalg.det(M)) > 0.04:
                    dL, dR = np.linalg.solve(M, 0.90 * t_wall)
                    if 0.3 < dL < 7.0 and 0.3 < dR < 7.0:
                        PL = nb["O"] + dL * nb["eL"]
                        PR = nb["O"] + dR * nb["eR"]
                        n_centers.append(0.5 * (PL + PR))
            if len(n_centers) >= 2:
                # Line connecting two neighboring doors lies EXACTLY along the corridor wall!
                v_line = n_centers[0] - n_centers[1]
                if np.linalg.norm(v_line) > 0.8:
                    # Orient along +Y_wall (same side as t_wall)
                    if np.dot(v_line, t_wall) < 0:
                        v_line = -v_line
                    wall_psi = math.atan2(-v_line[0], v_line[1])
                    t_wall = np.array([-math.sin(wall_psi), math.cos(wall_psi)])
                    n_wall = np.array([math.cos(wall_psi), math.sin(wall_psi)])

            # Now test target door against the corridor wall plane!
            if n_centers:
                wall_x = float(np.median([np.dot(c, n_wall) for c in n_centers]))
                # Compare target panel's angle vs wall_psi AND target panel's apparent width at wall_x!
                psi_diff_deg = abs(math.degrees(wrap_angle(target_obs["psi"] - wall_psi))) if target_obs["psi"] is not None else 0.0
                # Intersect target left & right rays with the wall plane (X_wall):
                denom_L = float(np.dot(target_obs["eL"], n_wall))
                denom_R = float(np.dot(target_obs["eR"], n_wall))
                proj_width = None
                if denom_L > 0.2 and denom_R > 0.2:
                    dist_wall = wall_x - float(np.dot(target_obs["O"], n_wall))
                    if dist_wall > 0.4:
                        pL_w = target_obs["O"] + (dist_wall / denom_L) * target_obs["eL"]
                        pR_w = target_obs["O"] + (dist_wall / denom_R) * target_obs["eR"]
                        proj_width = float(np.linalg.norm(pL_w - pR_w))
                # Also check target panel latch recess using target's own psi
                recess_R = 0.0
                if target_obs["psi"] is not None:
                    t_tgt = np.array([-math.sin(target_obs["psi"]), math.cos(target_obs["psi"])])
                    Mt = np.column_stack([target_obs["eL"], -target_obs["eR"]])
                    if abs(np.linalg.det(Mt)) > 0.04:
                        dLt, dRt = np.linalg.solve(Mt, 0.90 * t_tgt)
                        if 0.3 < dLt < 7.0 and 0.3 < dRt < 7.0:
                            PR_t = target_obs["O"] + dRt * target_obs["eR"]
                            recess_R = float(np.dot(PR_t, n_wall) - wall_x)
                ajar_evidence = dict(
                    wall_psi_deg=round(math.degrees(wall_psi), 2),
                    psi_diff_deg=round(psi_diff_deg, 2),
                    proj_width=None if proj_width is None else round(proj_width, 3),
                    recess_R=round(recess_R, 3),
                    n_neighbors=len(n_centers),
                )

    return target_obs, wall_psi, ajar_evidence


class PatrolFoldEye(Eye):
    """Single wrist RGB camera operating in 2 modes:
    - mode='patrol': arm folded at Q_PATROL (120.7 deg landscape front view)
    - mode='manip':  arm unfolded to p.ready / active-parallax (93 deg portrait wrist view)
    """

    def __init__(self, r, log, odom, rng, calib_noise=True):
        super().__init__(r, "normal", log)
        self.odom = odom
        self.rng = rng
        self.calib_noise = calib_noise
        if calib_noise:
            self.arm_bias = np.radians(rng.uniform(-0.35, 0.35, size=6))
            self.arm_noise = math.radians(0.05)
            self.he_pos = rng.uniform(-0.002, 0.002, size=3)
            er = np.radians(rng.uniform(-0.8, 0.8, size=3))
            self.he_rot = euler_zyx_to_mat(er[0], er[1], er[2])
            self.img_noise = 3.0
            self.img_gain = float(rng.uniform(0.95, 1.05))
        else:
            self.arm_bias = np.zeros(6)
            self.arm_noise = 0.0
            self.he_pos = np.zeros(3)
            self.he_rot = np.eye(3)
            self.img_noise = 0.0
            self.img_gain = 1.0

        self.door_obs = []
        self.wall_psis = []
        self.ajar_checks = []
        self.near_panel_x = []
        self.near_panel_y = []
        self.R_cal = np.eye(3)
        self.frame0 = DoorFrame()

    def _cam_pose(self):
        r = self.r
        m, d = r.m, r.d
        a = self.fk
        a.qpos[:3] = self.odom.pos
        a.qpos[3:7] = self.odom.quat
        arm_q = d.qpos[self.adr] + self.arm_bias
        if self.arm_noise > 0:
            arm_q = arm_q + self.rng.normal(0.0, self.arm_noise, size=6)
        a.qpos[self.adr] = arm_q
        mj.mj_kinematics(m, a)
        mj.mj_camlight(m, a)
        R = a.cam_xmat[self.name].reshape(3, 3).copy()
        O = a.cam_xpos[self.name].copy()
        if self.calib_noise:
            O = O + R @ self.he_pos
            R = R @ self.he_rot
        return O, R

    def read_noisy_arm_q(self):
        q = self.r.d.qpos[self.adr] + self.arm_bias
        if self.arm_noise > 0:
            q = q + self.rng.normal(0.0, self.arm_noise, size=6)
        return q

    def read_patrol(self):
        """Capture full 720x1200 landscape front view while arm is folded at Q_PATROL."""
        O, R = self._cam_pose()
        T = np.stack([R[:, 0], -R[:, 1], -R[:, 2]])  # Landscape upright camera axes
        raw = capture(self.r.source, self.r.d).copy()
        if self.img_noise > 0:
            noisy = raw.astype(np.float32) * self.img_gain + self.rng.normal(0.0, self.img_noise, raw.shape)
            raw = np.clip(noisy, 0, 255).astype(np.uint8)
        self.n += 1
        found = []
        for label, prob, (x, y, w, h), depth, mask in perceive(raw):
            if label != 0 or not 0.1 < depth < 6.0:
                continue
            vec = np.array([(x + 0.42 * w - 600.0) / F, (y + 0.5 * h - 360.0) / F, 1.0])
            pt = O + depth * (T.T @ vec)
            if 0.65 < pt[2] < 1.45:
                found.append((prob, pt, (x, y, w, h), depth))
        return raw, O, T, R, sorted(found, key=lambda z: -z[0])

    def frame(self, stage):
        """Portrait 720x960 wrist manipulation view (after arm unfolds to p.ready)."""
        O, R = self._cam_pose()
        T = np.stack([R[:, 1], R[:, 0], -R[:, 2]])
        raw = capture(self.r.source, self.r.d)[:, 120:1080].copy()
        if self.img_noise > 0:
            noisy = raw.astype(np.float32) * self.img_gain + self.rng.normal(0.0, self.img_noise, raw.shape)
            raw = np.clip(noisy, 0, 255).astype(np.uint8)
        self.n += 1
        return raw, O, T, R

    def patrol_detect(self):
        """Fixed folded-arm patrol scan: NO arm swinging! Uses 120-deg front view (+ tiny chassis glance only if missed)."""
        r = self.r
        points = []
        self.door_obs = []
        self.wall_psis = []
        self.ajar_checks = []

        # Settle briefly in Q_PATROL and grab 3 patrol frames (simulating patrol observation, zero arm motion)
        for k in range(3):
            for _ in range(120):
                r.d.ctrl[r.p.arm] = Q_PATROL
                drive(r, 0.0, 0.0)
            raw, O, T, R, hits = self.read_patrol()
            if hits:
                points.append(hits[0][1])
                res = analyze_patrol_frame(raw, O, T, hits[0])
                if res is not None:
                    obs, w_psi, ajar = res
                    # If multi-door wall_psi is available, prefer it over noisy single-panel psi!
                    if w_psi is not None:
                        self.wall_psis.append(w_psi)
                    self.door_obs.append(obs)
                    if ajar is not None:
                        self.ajar_checks.append(ajar)

        # Fallback: if target door wasn't seen straight ahead, turn chassis slightly (+-14 deg) keeping arm folded!
        if len(points) < 2:
            for turn_dir in (0.35, -0.35):
                for _ in range(700):
                    r.d.ctrl[r.p.arm] = Q_PATROL
                    drive(r, 0.0, turn_dir)
                raw, O, T, R, hits = self.read_patrol()
                if hits:
                    points.append(hits[0][1])
                    res = analyze_patrol_frame(raw, O, T, hits[0])
                    if res is not None:
                        obs, w_psi, ajar = res
                        if w_psi is not None:
                            self.wall_psis.append(w_psi)
                        self.door_obs.append(obs)
                        if ajar is not None:
                            self.ajar_checks.append(ajar)

        self.log["patrol_points"] = len(points)
        if len(points) < 2:
            raise ValueError("no reliable YOLO lever")

        # Multi-door ajar-door safety check right from the patrol front view!
        # Note: target door is recessed ~5.4cm behind static distractor panels in hall.py,
        # so closed target doors have recess_R ~ 0.0..0.38m and |psi_diff| < 10 deg,
        # whereas ajar doors (>=15 deg) exceed recess_R > 0.43m or |psi_diff| > 11.5 deg (or combined).
        if self.ajar_checks:
            med_diff = float(np.median([a["psi_diff_deg"] for a in self.ajar_checks]))
            med_recess = float(np.median([a["recess_R"] for a in self.ajar_checks]))
            widths = [a["proj_width"] for a in self.ajar_checks if a["proj_width"] is not None]
            med_w = float(np.median(widths)) if widths else 0.90
            self.log["patrol_ajar"] = dict(psi_diff_deg=round(med_diff, 2), recess_R=round(med_recess, 3), proj_width=round(med_w, 3))
            if med_diff > 11.5 or med_recess > 0.43 or (med_diff > 7.5 and med_recess > 0.38) or med_w < 0.78:
                raise ValueError("门已处于开启或虚掩状态，已停止")

        xyz = np.median(points, axis=0)
        fit = fit_door_frame_multiview(self.door_obs)
        if fit is not None:
            self.frame0.set_pose(*fit)
        elif self.wall_psis:
            psi_w = float(np.median(self.wall_psis))
            self.frame0.set_pose(xyz[0] + 0.06, xyz[1] + 0.726, psi_w)
        else:
            self.frame0.set_pose(xyz[0] + 0.06, xyz[1] + 0.726, 0.0)
        self.log["psi_patrol_deg"] = round(math.degrees(self.frame0.psi), 2)
        self.frozen = False

    def steer_patrol(self, ms):
        """Update DoorFrame while navigating with arm folded at Q_PATROL."""
        raw, O, T, R, hits = self.read_patrol()
        ok = []
        for q in hits:
            _, ly, _ = self.frame0.local(q[1][0], q[1][1], 0.0)
            if abs(ly - (HY - 0.70)) < 0.45:
                ok.append(q)
        self.history.append(bool(ok))
        if len(self.history) >= 5 and not any(self.history[-5:]):
            raise ValueError("visual target lost")

        lx, ly, _ = self.frame0.local(self.odom.x, self.odom.y, self.odom.yaw)
        dx_rem = START - lx
        if ok and not self.frozen:
            res = analyze_patrol_frame(raw, O, T, ok[0])
            if res is not None:
                obs, w_psi, ajar = res
                self.door_obs.append(obs)
                fit = fit_door_frame_multiview(self.door_obs)
                if fit is not None:
                    self.frame0.set_pose(*fit)
            if dx_rem < 0.22:
                self.frozen = True
        return self.frame0

    def unfold_to_ready(self):
        """Smoothly unfold arm from Q_PATROL -> p.ready while stationary at the door."""
        r = self.r
        q0 = Q_PATROL.copy()
        q1 = r.p.ready.copy()
        for i in range(1200):
            w = smooth(i / 1100.0)
            r.d.ctrl[r.p.arm] = q0 + (q1 - q0) * w
            drive(r, 0.0, 0.0)

    def near(self):
        r = self.r
        raw, O, T, R, hits = self.read("loss")
        good = []
        for q in hits:
            _, ly, _ = self.frame0.local(q[1][0], q[1][1], 0.0)
            if abs(ly - (HY - 0.70)) < 0.24:
                good.append(q)
        pic = upright(raw)
        gold, _ = masks(pic)
        if good:
            x, y, w, h = good[0][2]
            gold[y : y + h, x : x + w] = 0
        pic[gold > 0] = 0
        raw_masked = cv2.rotate(pic, cv2.ROTATE_90_COUNTERCLOCKWISE)

        O_loc, R_loc = self.frame0.cam_to_local(O, R)
        v = r.vision
        v.read(raw_masked, O_loc, R_loc, 93.0, r.p.count <= 1000)
        if r.p.count <= 1000 and good:
            obs = extract_door_obs(raw_masked, O, T, good[0])
            if obs is not None:
                h_est = solve_hinge_given_psi(obs, self.frame0.psi)
                if h_est is not None:
                    hx_l, hy_l, _ = self.frame0.local(h_est[0], h_est[1], self.frame0.psi)
                    self.near_panel_x.append(float(hx_l))
                    self.near_panel_y.append(float(hy_l))
                    if np.linalg.norm(h_est - [self.frame0.dx, self.frame0.dy]) < 0.14:
                        self.log["panel_votes"] = self.log.get("panel_votes", 0) + 1
        r.next_shot += 125

    def confirm_v2(self):
        v = self.r.vision
        if v.kind in ("bar", "knob"):
            v.err = "此类型未启用下压动作"
        elif len(v.samples) < 9 or not v.types or v.types.count("lever") / len(v.types) < 0.90:
            v.err = "缺少稳定的下压式把手观测"
        elif np.linalg.norm(v.samples[0][0] - v.samples[-1][0]) < 0.35:
            v.err = "观测基线不足"
        else:
            ans = locate_selfcal(v.samples)
            if ans is None:
                v.err = "自标定求解失败"
            else:
                target, rms, angle, R_cal, cal_deg = ans
                v.position, v.rms, v.angle = target, rms, angle
                self.R_cal = R_cal
                self.log["cal_deg"] = [round(float(x), 2) for x in cal_deg]

                votes = self.log.get("panel_votes", 0)
                mean_p = float(np.mean(v.doors)) if v.doors else 0.0
                geom_closed = False
                if len(self.near_panel_x) >= 4:
                    px_med = float(np.median(self.near_panel_x))
                    py_med = float(np.median(self.near_panel_y))
                    standoff_x = px_med - float(target[0])
                    span_y = py_med - float(target[1])
                    self.log["closure_geom"] = [round(standoff_x, 3), round(span_y, 3), len(self.near_panel_x)]
                    geom_closed = (-0.055 < standoff_x < 0.135 and 0.60 < span_y < 0.80 and votes >= 4)
                if mean_p > 0.85 or geom_closed:
                    v.state = "closed"
                elif mean_p < 0.10 and not geom_closed:
                    v.state = "open"
                else:
                    v.state = "unknown"

                if v.state != "closed":
                    v.err = "门未确认闭合"
                elif rms > 2.2 or abs(angle) > 7.0:
                    v.err = "重投影误差或姿态异常"
                else:
                    part = locate_selfcal(v.samples[::2])
                    if part is None or np.linalg.norm(part[0] - target) > 0.018:
                        v.err = "多视角结果不一致"
        v.locked = not bool(v.err)
        return v.locked

    def correct(self):
        r = self.r
        raw, O, T, R = self.frame("servo_loss")
        if np.std(raw) < 4:
            raise ValueError("servo image missing")
        pic = upright(raw)
        gold, _ = masks(pic)
        pos = r.vision.position

        O_loc, R_loc = self.frame0.cam_to_local(O, R)
        T_loc = np.stack([R_loc[:, 1], R_loc[:, 0], -R_loc[:, 2]])
        T_cal = self.R_cal @ T_loc
        end = pos + np.array([0.0, 0.048, 0.0])

        def project(pt):
            u, v, z = T_cal @ (pt - O_loc)
            rr = 0.009
            dz = z * z - rr * rr
            return np.array([360 + F * (u * z - rr * np.sqrt(dz + u * u)) / dz, 480 + F * v / z])

        if (T_cal @ (end - O_loc))[2] < 0.14 or abs(T_cal[2, 2]) > 0.38 or abs(T_cal[2, 1]) > 0.24:
            return
        q = project(end)
        if not (24 < q[0] < 675 and 25 < q[1] < 925):
            return
        n, _, rects, _ = cv2.connectedComponentsWithStats(gold, 8)
        for x, y, w, h, size in rects[1:].tolist():
            if abs(x - q[0]) > 28 or w < 55 or y > q[1] + 24 or y + h < q[1] - 24:
                continue
            a = x + round(0.009 * F / (T_cal @ (end - O_loc))[2])
            if a + 6 >= 720:
                continue
            cols = gold[y : y + h, a + 2 : a + 6] > 0
            if not cols.any(axis=0).all():
                continue
            center = y + np.median((cols.argmax(0) + h - cols[::-1].argmax(0)) * 0.5)
            e = np.array([x, center]) - q
            J = np.column_stack([(project(end + delta) - q) * 10000 for delta in np.eye(3)[1:] * 0.0001])
            if np.linalg.cond(J) > 6 or np.max(abs(e)) > 30:
                continue
            step = np.linalg.solve(J, e)
            step = np.sign(step) * np.maximum(abs(step) - 0.0005, 0.0)
            shift = np.clip(0.66 * step, -0.0035, 0.0035)
            pos[1:] += shift
            self.log["servo"].append([r.p.count, *e.round(2).tolist(), *(shift * 1000).round(3).tolist()])
            return


def route_to_patrol(r, eye, lane):
    """Docking controller keeping arm locked in Q_PATROL throughout navigation."""
    odom = eye.odom
    u = b = 0.0
    backing = False
    for ms in range(42000):
        r.d.ctrl[r.p.arm] = Q_PATROL
        if ms % 500 == 0:
            eye.steer_patrol(ms)
        if ms % 10 == 0:
            x, y, yaw = eye.frame0.local(odom.x, odom.y, odom.yaw)
            dx = START - x
            dy = lane - y
            if not backing and dx < 0.14 and (abs(dy) > 0.025 or abs(yaw) > 0.12):
                backing = True
            if backing and dx > 0.42:
                backing = False
            if backing:
                v = -0.22
                target = max(-0.25, min(0.25, -dy * 1.2))
                er = wrap_angle(yaw - target)
                diff = max(-0.40, min(0.40, er * 6.0))
            else:
                target = max(-0.44, min(0.44, math.atan2(dy * 1.75, max(dx, 0.24))))
                if dx < 0.16:
                    target *= max(0.0, dx / 0.16)
                er = wrap_angle(yaw - target)
                v = min(0.43, max(-0.12, 2.9 * dx)) * max(0.0, 1.0 - abs(er) * 5.2)
                diff = max(-0.54, min(0.54, er * (14.0 if abs(dx) < 0.12 else 7.5)))
            u = max(u - 0.006, min(u + 0.006, v))
            b = max(b - 0.024, min(b + 0.024, diff))
            if not backing and abs(dx) < 0.008 and abs(dy) < 0.012 and abs(yaw) < 0.012:
                break
        drive(r, u, b)
    x, y, yaw = eye.frame0.local(odom.x, odom.y, odom.yaw)
    return ms, np.round([START - x, lane - y, yaw], 4)


def run_patrol_fold(args):
    seed, open_deg, case = args
    o = config(seed, case)
    rng = np.random.default_rng(90000 + seed)
    log = {"seed": seed, "slot": o.slot, "far": bool(seed % 2), "open_deg": open_deg, "case": case}

    try:
        r = scene(o)
        d, p, m = r.d, r.p, r.m

        # Start robot in folded patrol pose Q_PATROL (as if arriving from corridor patrol)
        arm_adr = m.jnt_qposadr[m.actuator_trnid[p.arm, 0]]
        d.qpos[arm_adr] = Q_PATROL
        d.ctrl[p.arm] = Q_PATROL
        if open_deg > 0.0:
            d.eq_active[p.lock] = False
            d.qpos[-2] = math.radians(open_deg)
        mj.mj_forward(m, d)

        odom = RealOdom(m, d, p, rng, know_wall_yaw=False)
        phys = PhysicalMonitor(r, o)

        orig_drive = p.drive
        in_passage_flag = [False]

        def hooked_drive(mm, dd, v, diff):
            if open_deg > 0.0:
                dd.qpos[-2] = math.radians(open_deg)
                dd.qvel[-2] = 0.0
            orig_drive(mm, dd, v, diff)
            odom.step(dd)
            if not in_passage_flag[0]:
                phys.observe_step(mm, dd, in_passage=False)

        p.drive = hooked_drive

        def odom_pose(dd):
            if p.layout is None:
                return odom.x, odom.y, odom.yaw
            return p.layout.local(odom.x, odom.y, odom.yaw)

        def odom_shoulder_target(dd, point):
            arm2 = odom.pos + odom.R @ np.array([0.085, 0.0, 0.243])
            return odom.R.T @ (point - arm2)

        p.pose = odom_pose
        p.shoulder_target = odom_shoulder_target
        p.monitor = lambda mm, dd: phys.observe_step(mm, dd, in_passage=True)

        eye = PatrolFoldEye(r, log, odom, rng, calib_noise=True)

        orig_p_cmd = p.command
        push_yield = [0.0]
        anchor_base = [None]

        def v2_p_command(mm, dd, t, sample=None):
            if t < 3.45:
                orig_p_cmd(mm, dd, t, sample)
                if 1.05 < t < 3.35:
                    u = (t - 1.05) / 2.30
                    env = math.sin(math.pi * u) ** 2
                    q = p.ready.copy()
                    q[0] += 0.16 * math.sin(2.0 * math.pi * u) * env
                    q[1] -= 0.17 * env
                    q[2] += 0.15 * env
                    q[4] -= 0.13 * env
                    dd.ctrl[p.arm] = np.clip(q, p.lower, p.upper)
                return

            if t >= 10.7 and r.vision.locked and r.vision.position is not None:
                if anchor_base[0] is None:
                    nominal_xy = np.array([HX - 0.06, HY - 0.70])
                    d_loc_xy = r.vision.position[:2] - nominal_xy
                    d_odom_xy = eye.frame0.R[:2, :2] @ d_loc_xy
                    anchor_base[0] = (eye.frame0.dx, eye.frame0.dy, eye.frame0.psi, d_loc_xy.copy(), d_odom_xy.copy())
                dx0, dy0, psi0, _, d_odom_xy = anchor_base[0]
                w_tr = smooth((t - 10.7) / 1.5)
                eye.frame0.set_pose(dx0 + w_tr * d_odom_xy[0], dy0 + w_tr * d_odom_xy[1], psi0)

            # Conservative joint-lag compliance (only yields against high resistance >0.018 rad, max 8mm so door never lags!)
            if 11.5 < t < 22.08 and sample is not None and sample[2] is not None:
                q_meas = eye.read_noisy_arm_q()
                lag = float(np.linalg.norm(dd.ctrl[p.arm[:3]] - q_meas[:3]))
                if lag > 0.018:
                    push_yield[0] = min(0.008, push_yield[0] + 0.0003)
                else:
                    push_yield[0] = max(0.0, push_yield[0] - 0.0002)
                x, speed, pt, gap, st = sample
                a = math.radians(ref.push_angle_deg(t))
                pt = pt.copy() - push_yield[0] * np.array([math.cos(a), math.sin(a), 0.0])
                sample = (x, speed, pt, gap, st)

            orig_p_cmd(mm, dd, t, sample)

        p.command = v2_p_command

        def v2_control(t):
            nominal = np.array([HX - 0.06, HY - 0.70, 1.02])
            w_tr = smooth((t - 10.7) / 1.5) if t >= 10.7 else 0.0
            if t < 11.35:
                r.adapt = 2.0
                x, speed, pt, gap, st = plan(t)
                if pt is not None and t >= 10.7:
                    pt[2] += (1.195 - 1.105) * smooth((t - 10.7) / 0.65) * (1 - smooth((t - 22.08) / 0.52))
                gap += (r.adapt - 8.0) * (smooth((t - 6.4) / 0.5) - smooth((t - 9.95) / 0.25))
                if pt is not None:
                    if not r.vision.locked:
                        raise ValueError("拒绝使用未经确认的目标")
                    wz = 1.0 - smooth((t - 10.7) / 0.65)
                    delta = r.vision.position - nominal
                    pt = pt + np.array([delta[0] * (1.0 - w_tr), delta[1] * (1.0 - w_tr), delta[2] * wz])
                return x, speed, pt, gap, st
            x, speed, pt, gap, st = plan(t)
            if pt is not None:
                pt[2] += 0.09 * (1.0 - smooth((t - 22.08) / 0.52))
                delta = r.vision.position - nominal
                pt[:2] += delta[:2] * (1.0 - w_tr)
            return x, speed, pt, gap, st

        def clean_tick():
            if p.count == r.next_shot and r.next_shot <= 3500:
                r.sense()
            if p.count == 3500:
                if not eye.confirm_v2():
                    p.failure = r.vision.err + "，已停止"
                    return
                r.lock_time = p.count
            t = p.count * 0.001
            sample = r.command(t) if p.count % 5 == 0 else None
            p.step(m, d, sample)
            r.grip = r.press = r.avg_g = r.avg_p = 0.0

        r.tick = clean_tick

        with mj.Renderer(m, height=720, width=1200, max_geom=2500) as r.source:
            # Phase 1: Folded-arm 120-deg patrol detection & navigation (ZERO corridor arm swinging!)
            eye.patrol_detect()
            nav, delta = route_to_patrol(r, eye, LANE)
            log["nav_ms"] = nav
            log["nav_residual"] = delta.tolist()
            d_pos, d_yaw = odom.drift(d)
            log["odom_arrive_cm"] = round(d_pos * 100, 2)
            log["odom_arrive_deg"] = round(d_yaw, 2)

            true_psi_now = wrap_angle(odom.yaw - math.atan2(float(d.body("base_link").xmat[3]), float(d.body("base_link").xmat[0])))
            log["psi_err_deg"] = round(math.degrees(wrap_angle(eye.frame0.psi - true_psi_now)), 2)

            true_slot = int(round((float(d.qpos[1]) - LANE - o.shift[1]) / PITCH))
            log["selected"] = true_slot
            log["selected_ok"] = (true_slot == o.slot)

            if max(abs(delta[:2])) > 0.025 or abs(delta[2]) > 0.03:
                log["status"] = "alignment"
                return log

            # Phase 2: Arrived at door -> Unfold arm from Q_PATROL -> p.ready!
            eye.unfold_to_ready()

            p.layout = eye.frame0
            r.sense = eye.near
            r.command = v2_control
            r.wait = 0
            in_passage_flag[0] = True

            r.advance(3501)
            v = r.vision
            log.update(
                kind=v.kind,
                door=v.state,
                obs=len(v.samples),
                locked=bool(v.locked),
                rms=None if v.rms is None else round(float(v.rms), 3),
                servo=[],
            )
            if not v.locked:
                log["status"] = p.failure or "unconfirmed"
                return log

            truth = d.site("grasp").xpos.copy()

            def true_grasp_err_mm():
                pt_odom = eye.frame0.world(*v.position)
                R_true = d.body("base_link").xmat.reshape(3, 3)
                rel_true = R_true.T @ (truth - d.body("base_link").xpos)
                rel_est = odom.R.T @ (pt_odom - odom.pos)
                return round(float(np.linalg.norm(rel_est - rel_true) * 1000), 2)

            log["initial_mm"] = true_grasp_err_mm()

            for t in range(3550, 5651, 100):
                r.advance(t - p.count)
                if p.failure:
                    log["status"] = p.failure
                    return log
                eye.correct()

            log["after_mm"] = true_grasp_err_mm()
            log["servo_n"] = len(log["servo"])
            if len(log["servo"]) < 3:
                log["status"] = "lost tip during reach"
                return log

            for t in [6300, 7500, 7700, 7900, 8100, 14500, 18800, 22200, 28000]:
                r.advance(t - p.count)
                if p.done:
                    break

            # Phase 3: Re-fold back to Q_PATROL after successful passage (ready to resume patrol!)
            if p.success and not p.failure:
                in_passage_flag[0] = False
                q0 = p.ready.copy()
                for i in range(1200):
                    w = smooth(i / 1100.0)
                    d.ctrl[p.arm] = q0 + (Q_PATROL - q0) * w
                    drive(r, 0.0, 0.0)

            end_pos, end_yaw = odom.drift(d)
            log["sim_time_s"] = round(float(d.time), 2)
            log["odom_end_cm"] = round(end_pos * 100, 2)
            log["odom_end_deg"] = round(end_yaw, 2)
            log["unlocked"] = bool(phys.unlocked)
            log["peak_deg"] = round(float(phys.door_peak), 2)
            log["down_deg"] = round(float(phys.handle_peak), 2)
            log["relocked"] = bool(d.eq_active[p.lock])
            log["cleared_tail"] = bool(phys.cleared_tail)
            log["structural_collision"] = bool(phys.structural_collision)
            log["collision_detail"] = phys.collision_detail
            log["max_force_N"] = round(float(phys.max_force_N), 1)
            log["passed"] = bool(p.success and true_slot == o.slot)
            log["status"] = "ok" if log["passed"] else (p.failure or "incomplete")
            return log
    except Exception as e:
        log["status"] = str(e)
        log["trace"] = traceback.format_exc().splitlines()[-3:]
        return log


def summarize(rows):
    n = len(rows)
    passed = sum(1 for r in rows if r.get("status") == "ok")
    sel = sum(1 for r in rows if r.get("selected_ok"))
    locked = sum(1 for r in rows if r.get("locked"))
    unlocked = sum(1 for r in rows if r.get("unlocked"))
    cleared = sum(1 for r in rows if r.get("cleared_tail"))
    coll = sum(1 for r in rows if r.get("structural_collision") or str(r.get("status", "")).startswith("contact "))
    reasons = collections.Counter(r.get("status") for r in rows if r.get("status") != "ok")

    def stats(k):
        vals = [abs(r[k]) for r in rows if r.get(k) is not None]
        return [round(float(np.mean(vals)), 2), round(float(np.median(vals)), 2), round(float(np.max(vals)), 2)] if vals else None

    return dict(
        n=n, passed=passed, selected_ok=sel, locked=locked, unlocked=unlocked,
        cleared_tail=cleared, collisions=coll,
        psi_err_deg=stats("psi_err_deg"), initial_mm=stats("initial_mm"), after_mm=stats("after_mm"),
        max_force_N=stats("max_force_N"), sim_time_s=stats("sim_time_s"),
        odom_arrive_cm=stats("odom_arrive_cm"), reasons=dict(reasons.most_common(10)),
    )


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    out_dir = Path(os.getenv("RESULTS_DIR", "monoY/patrol_fold_60"))
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    # 1. Paired 30 dev scenes (12000-12029) + 30 unseen held-out scenes (12050-12079)
    for tag, seeds in [("dev30", list(range(12000, 12030))), ("heldout30", list(range(12050, 12080)))]:
        ts = time.time()
        tasks = [(s, 0.0, "normal") for s in seeds]
        with concurrent.futures.ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(run_patrol_fold, tasks))
        (out_dir / f"{tag}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        s = summarize(rows)
        s["elapsed_s"] = round(time.time() - ts, 1)
        print(f"[PATROL_FOLD {tag}] {s['passed']}/{s['n']} ok | sel={s['selected_ok']} lock={s['locked']} unlock={s['unlocked']} clear={s['cleared_tail']} coll={s['collisions']} | psi_deg={s['psi_err_deg']} | err_mm={s['after_mm']} | maxF={s['max_force_N']} | time={s['sim_time_s']}s | {s['elapsed_s']}s", flush=True)
        if s["reasons"]:
            print("  failures:", s["reasons"], flush=True)
            for r in rows:
                if r["status"] != "ok":
                    print(f"    seed={r['seed']} far={int(r['far'])} status={r['status']} psi_err={r.get('psi_err_deg')} after={r.get('after_mm')} peak={r.get('peak_deg')} maxF={r.get('max_force_N')} ajar={r.get('patrol_ajar')}", flush=True)

    # 2. Negative controls: ajar doors (15 deg, 35 deg) + absent lever
    neg_tasks = [
        (12000, 15.0, "normal"),
        (12001, 15.0, "normal"),
        (12000, 35.0, "normal"),
        (12001, 35.0, "normal"),
        (12000, 0.0, "absent"),
    ]
    neg_rows = [run_patrol_fold(a) for a in neg_tasks]
    (out_dir / "negatives.json").write_text(json.dumps(neg_rows, ensure_ascii=False, indent=2))
    print("=== NEGATIVE CONTROLS ===", flush=True)
    for r in neg_rows:
        print(f"  seed={r['seed']} open={r['open_deg']} case={r['case']}: status={r['status']} ajar={r.get('patrol_ajar')}", flush=True)
    print(f"TOTAL ELAPSED: {round(time.time() - t0, 1)}s", flush=True)
