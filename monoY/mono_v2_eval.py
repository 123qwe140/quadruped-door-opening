"""Strengthened single wrist-RGB camera pipeline (mono_v2) under FULL no-cheat constraints.

Zero simulator cheats:
- Real wheel-median + IMU odometry starting at boot local frame (0, 0, HEIGHT), yaw=0 (unknown wall yaw o.yaw!)
- Arm joint encoder bias (+-0.35 deg) + noise (0.05 deg)
- Hand-eye calibration error (+-2 mm, +-0.8 deg)
- Camera pixel noise (sigma=3) + brightness jitter (+-5%)
- Zero mj_contactForce / contact geom ID feedback; zero simulator door-angle/lock feedback

Single-camera algorithmic upgrades (all pure wrist RGB + noisy proprioception):
1. SE(2) DoorFrame(dx, dy, psi): single-frame foreshortening/top-edge + multi-view (P_L, P_R) bearing fusion
2. Reverse-and-realign docking controller in rotated DoorFrame
3. Active-parallax wrist arc during approach + online self-calibrating bundle adjustment [x,y,z,ang,drx,dry,drz]
4. Online self-calibrated close-range visual servo + robust approach-and-near door-state voting
5. Pure-proprioceptive joint-lag compliant push admittance (no simulator force cheat)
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
from passage import END, HEIGHT, SWEEP_END, TOTAL, reference, aim, mix, RETRACT
from vision_door import CameraDoor
from door_run import plan
from detector import perceive, F
from image_features import masks, upright
from wrist_vision import infer as wrist_infer
import door_reference as ref

from no_cheat_eval import (
    RealOdom,
    PhysicalMonitor,
    TIERS,
    wrap_angle,
    euler_zyx_to_mat,
)


class DoorFrame:
    """Full SE(2) door frame (dx, dy, psi) in the robot's local odometry coordinates."""

    def __init__(self, dx=HX, dy=HY, psi=0.0):
        self.set_pose(dx, dy, psi)

    def set_pose(self, dx, dy, psi):
        self.dx = float(dx)
        self.dy = float(dy)
        self.psi = float(psi)
        self.c = math.cos(self.psi)
        self.s = math.sin(self.psi)
        self.R = np.array([[self.c, -self.s, 0.0], [self.s, self.c, 0.0], [0.0, 0.0, 1.0]])
        self.offset = np.array([
            self.dx - self.c * HX + self.s * HY,
            self.dy - self.s * HX - self.c * HY,
            0.0,
        ])

    def local(self, x, y, yaw):
        rx, ry = x - self.dx, y - self.dy
        lx = HX + rx * self.c + ry * self.s
        ly = HY - rx * self.s + ry * self.c
        return lx, ly, wrap_angle(yaw - self.psi)

    def world(self, lx, ly, lz):
        rx, ry = lx - HX, ly - HY
        wx = self.dx + rx * self.c - ry * self.s
        wy = self.dy + rx * self.s + ry * self.c
        return np.array([wx, wy, lz])

    def cam_to_local(self, O, R):
        return self.R.T @ (O - self.offset), self.R.T @ R


def extract_door_obs(raw, O, T, hit):
    """Extract door panel vertical edge rays (eL, eR) and single-frame yaw cue from RGB."""
    prob, pt, (hx, hy, hw, hh), D = hit
    pic = upright(raw)
    _, door = masks(pic)
    H_img, W_img = door.shape
    cx, cy = int(hx + hw * 0.5), int(hy + hh * 0.5)

    n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(door, 8)
    best_cc = None
    best_dist = 1e9
    for k in range(1, n_cc):
        x0, y0, w0, h0, area = stats[k]
        if area < 2000 or w0 < 36 or h0 < 70:
            continue
        if x0 - 15 <= cx <= x0 + w0 + 15 and y0 - 15 <= cy <= y0 + h0 + 15:
            best_cc = k
            break
        d_cc = abs((x0 + w0 * 0.5) - cx)
        if d_cc < best_dist:
            best_dist = d_cc
            best_cc = k
    if best_cc is None:
        return None

    mask = (lab == best_cc).astype(np.uint8)
    x0, y0, w0, h0, _ = stats[best_cc]
    if x0 <= 2 or x0 + w0 >= W_img - 2:
        return None

    l_cols, r_cols, l_rows = [], [], []
    for rise in [0.21, 0.33, -0.18, -0.32, 0.43, 0.05, -0.05]:
        j = int(hy + 0.5 * hh - rise * F / max(D, 0.3))
        if not (5 < j < H_img - 5):
            continue
        xs = np.where(mask[j] > 0)[0]
        if xs.size < 36:
            continue
        l_cols.append(int(xs[0]))
        r_cols.append(int(xs[-1]))
        l_rows.append(int(j))
    if len(l_cols) < 3:
        return None

    l_mid = float(np.median(l_cols))
    r_mid = float(np.median(r_cols))
    j_mid = float(np.median(l_rows))
    if l_mid < 2 or r_mid > W_img - 3 or r_mid - l_mid < 36:
        return None

    def ray_at(u, v):
        return T.T @ np.array([(u - 360.0) / F, (v - 480.0) / F, 1.0])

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
        if col.size < 40:
            continue
        top_y.append(int(col[0]))
        bot_y.append(int(col[-1]))
        valid_x.append(int(c))

    psi_obs = None
    psi_weight = 0.0
    if len(valid_x) >= 12:
        vx = np.array(valid_x, float)
        ty = np.array(top_y, float)
        by = np.array(bot_y, float)

        def fit_check(xv, yv):
            a, b = np.polyfit(xv, yv, 1)
            res = np.abs(yv - (a * xv + b))
            inl = res < max(2.0, np.percentile(res, 75))
            if inl.sum() >= 8:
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

    return dict(O=O[:2].copy(), eL=eL, eR=eR, width_px=float(r_mid - l_mid), pt=pt[:2].copy(), psi=psi_obs, psi_w=psi_weight)


def solve_hinge_given_psi(obs, psi):
    """Exact 2x2 solution for door hinge position from (eL, eR) at arbitrary wall yaw psi."""
    t_door = np.array([-math.sin(psi), math.cos(psi)])
    M = np.column_stack([obs["eL"], -obs["eR"]])
    if abs(np.linalg.det(M)) < 0.04:
        return None
    dL, dR = np.linalg.solve(M, 0.90 * t_door)
    if not (0.25 < dL < 6.0 and 0.25 < dR < 6.0):
        return None
    P_L = obs["O"] + dL * obs["eL"]
    hinge = P_L + 0.020 * np.array([math.cos(psi), math.sin(psi)])
    expected_hinge = obs["pt"] + 0.06 * np.array([math.cos(psi), math.sin(psi)]) + 0.726 * t_door
    if np.linalg.norm(hinge - expected_hinge) > 0.35:
        return None
    return hinge


def fit_door_frame_multiview(obs_list):
    """Fuse multi-view (P_L, P_R) edge rays + single-frame yaw cues into SE(2) (dx, dy, psi)."""
    if not obs_list:
        return None
    # Prefer recent closer observations to avoid mixing 20s-old drifted odom origins with fresh ones
    close_obs = [o for o in obs_list if o["width_px"] >= 105.0]
    use_obs = close_obs[-6:] if len(close_obs) >= 3 else obs_list[-6:]

    psi_cands = [(o["psi"], o["psi_w"]) for o in use_obs if o["psi"] is not None and o["psi_w"] > 0]
    if not psi_cands:
        psi_cands = [(o["psi"], o["psi_w"]) for o in obs_list if o["psi"] is not None and o["psi_w"] > 0]
    if psi_cands:
        # Reject single-frame foreshortening outliers (>4.5 deg from unweighted median)
        raw_ps = np.array([z[0] for z in psi_cands])
        med0 = float(np.median(raw_ps))
        inliers = [z for z in psi_cands if abs(wrap_angle(z[0] - med0)) < math.radians(4.5)]
        if inliers:
            psi_cands = inliers
        psi_cands.sort(key=lambda z: z[0])
        ws = np.array([z[1] for z in psi_cands])
        ps = np.array([z[0] for z in psi_cands])
        cdf = np.cumsum(ws) / np.sum(ws)
        psi_prior = float(ps[np.searchsorted(cdf, 0.5)])
        prior_sigma = 0.025 if len(psi_cands) >= 3 else 0.05
    else:
        psi_prior = 0.0
        prior_sigma = 0.20

    hinges = [solve_hinge_given_psi(o, psi_prior) for o in use_obs]
    hinges = [h for h in hinges if h is not None]
    if not hinges:
        hinges = [solve_hinge_given_psi(o, psi_prior) for o in obs_list]
        hinges = [h for h in hinges if h is not None]
    if not hinges:
        return None
    h0 = np.median(hinges, axis=0)
    P_L0 = h0 - 0.020 * np.array([math.cos(psi_prior), math.sin(psi_prior)])

    Os = np.stack([o["O"] for o in use_obs])
    baseline = float(np.max(np.linalg.norm(Os - Os[0], axis=1)))
    if len(use_obs) >= 4 and baseline >= 0.35:
        eLs = np.stack([o["eL"] for o in use_obs])
        eRs = np.stack([o["eR"] for o in use_obs])
        w_obs = np.array([min(2.5, o["width_px"] / 120.0) for o in use_obs])

        def res_fn(v):
            xL, yL, psi = v
            P_L = np.array([xL, yL])
            P_R = P_L - 0.90 * np.array([-math.sin(psi), math.cos(psi)])
            dL = P_L - Os
            dR = P_R - Os
            nL = np.maximum(np.linalg.norm(dL, axis=1), 0.1)
            nR = np.maximum(np.linalg.norm(dR, axis=1), 0.1)
            angL = (dL[:, 0] * eLs[:, 1] - dL[:, 1] * eLs[:, 0]) / nL
            angR = (dR[:, 0] * eRs[:, 1] - dR[:, 1] * eRs[:, 0]) / nR
            p_res = np.array([wrap_angle(psi - psi_prior) / prior_sigma * 0.020])
            return np.concatenate([w_obs * angL, w_obs * angR, p_res])

        sol = least_squares(res_fn, np.array([P_L0[0], P_L0[1], psi_prior]), loss="soft_l1", f_scale=0.012, max_nfev=60)
        if sol.success and np.isfinite(sol.x).all():
            psi_est = wrap_angle(float(sol.x[2]))
            recent_h = [solve_hinge_given_psi(o, psi_est) for o in use_obs[-3:]]
            recent_h = [h for h in recent_h if h is not None]
            if recent_h:
                h_est = np.median(recent_h, axis=0)
            else:
                h_est = sol.x[:2] + 0.020 * np.array([math.cos(psi_est), math.sin(psi_est)])
            return float(h_est[0]), float(h_est[1]), psi_est

    return float(h0[0]), float(h0[1]), psi_prior


def locate_selfcal(samples):
    """Online self-calibrating bundle adjustment: solves [x, y, z, angle, drx, dry, drz]."""
    origins = np.stack([s[0] for s in samples])
    rows = np.stack([s[1] for s in samples])
    focal = np.array([s[2] for s in samples])
    obs = np.stack([s[3] for s in samples])
    radius = 0.009

    dirs = np.stack([(obs[:, 0] + obs[:, 2] / 2 - 360) / focal, (obs[:, 1] - 480) / focal, np.ones(len(samples))], axis=1)
    rays = np.einsum("nji,nj->ni", rows, dirs)
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    q = np.eye(3)[None] - rays[:, :, None] * rays[:, None, :]
    p0 = np.linalg.solve(q.sum(0), np.einsum("nij,nj->i", q, origins))

    def residual(v):
        px, py, pz, ang, rx, ry, rz = v
        R_err = euler_zyx_to_mat(rx, ry, rz)
        rows_c = np.einsum("ij,njk->nik", R_err, rows)
        U, V, Z = np.einsum("nij,nj->ni", rows_c, np.array([px, py, pz]) - origins).T
        z2 = np.maximum(Z * Z - radius ** 2, 1e-6)
        u0 = 360 + focal * (U * Z - radius * np.sqrt(z2 + U * U)) / z2
        center = 480 + focal * V / Z
        axis = rows_c @ np.array([0.0, -np.cos(ang), np.sin(ang)])
        denom = axis[:, 0] * Z - U * axis[:, 2]
        denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
        slope = (axis[:, 1] * Z - V * axis[:, 2]) / denom
        v2 = center + (obs[:, 0] + obs[:, 5] - (360 + focal * U / Z)) * slope
        prior = np.array([rx, ry, rz]) / 0.052
        return np.concatenate([np.stack([u0 - obs[:, 0], center - obs[:, 1], v2 - obs[:, 4]], axis=1).ravel(), prior])

    sol = least_squares(residual, np.r_[p0, 0.0, 0.0, 0.0, 0.0], loss="soft_l1", f_scale=0.8, max_nfev=90)
    if not sol.success or not np.isfinite(sol.x).all():
        return None
    res_px = residual(sol.x)[:-3]
    rms = float(np.sqrt(np.mean(res_px ** 2)))
    ang = float(sol.x[3])
    axis = np.array([0.0, -math.cos(ang), math.sin(ang)])
    target = sol.x[:3] + 0.048 * axis
    R_err = euler_zyx_to_mat(float(sol.x[4]), float(sol.x[5]), float(sol.x[6]))
    rows_c = np.einsum("ij,njk->nik", R_err, rows)
    zs = np.einsum("nij,nj->ni", rows_c, sol.x[:3] - origins)[:, 2]
    if np.min(zs) < 0.10 or not np.isfinite(target).all():
        return None
    return target, rms, float(np.rad2deg(ang)), R_err, np.degrees(sol.x[4:7])


class MonoV2Eye(Eye):
    """Strengthened single wrist-RGB estimator under strict no-cheat conditions."""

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
        self.near_panel_x = []
        self.near_panel_y = []
        self.approach_door_probs = []
        self.R_cal = np.eye(3)
        self.frame0 = DoorFrame()

    def frame(self, stage):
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
        T = np.stack([R[:, 1], R[:, 0], -R[:, 2]])

        from camera_fixture import capture
        raw = capture(r.source, d)[:, 120:1080].copy()
        if self.img_noise > 0:
            noisy = raw.astype(np.float32) * self.img_gain + self.rng.normal(0.0, self.img_noise, raw.shape)
            raw = np.clip(noisy, 0, 255).astype(np.uint8)
        self.n += 1
        return raw, O, T, R

    def read_noisy_arm_q(self):
        q = self.r.d.qpos[self.adr] + self.arm_bias
        if self.arm_noise > 0:
            q = q + self.rng.normal(0.0, self.arm_noise, size=6)
        return q

    def scan(self):
        r = self.r
        a = 0.0
        points = []
        self.door_obs = []
        for angle in [0.58, -0.58, 0.20, -0.20, 0.0]:
            for i in range(1330):
                r.d.ctrl[r.p.arm[0]] = a + (angle - a) * smooth(i / 1140)
                drive(r, 0.0, 0.0)
            a = angle
            raw, O, T, R, hits = self.read("blind")
            if hits:
                points.append(hits[0][1])
                obs = extract_door_obs(raw, O, T, hits[0])
                if obs is not None:
                    self.door_obs.append(obs)
        self.log["scan"] = [p.round(4).tolist() for p in points]
        if len(points) < 2:
            raise ValueError("no reliable YOLO lever")
        xyz = np.median(points, axis=0)
        if sum(np.linalg.norm(q - xyz) < 0.35 for q in points) < 2:
            raise ValueError("depth disagreement")

        fit = fit_door_frame_multiview(self.door_obs)
        if fit is not None:
            self.frame0.set_pose(*fit)
        else:
            self.frame0.set_pose(xyz[0] + 0.06, xyz[1] + 0.726, 0.0)
        self.log["psi_scan_deg"] = round(math.degrees(self.frame0.psi), 2)
        self.frozen = False

    def steer(self, ms):
        raw, O, T, R, hits = self.read("lost_enroute")
        ok = []
        for q in hits:
            _, ly, _ = self.frame0.local(q[1][0], q[1][1], 0.0)
            if abs(ly - (HY - 0.70)) < 0.45:
                ok.append(q)
        self.history.append(bool(ok))
        if len(self.history) >= 5 and not any(self.history[-5:]):
            raise ValueError("visual target lost")

        lx, ly, lyaw = self.frame0.local(self.odom.x, self.odom.y, self.odom.yaw)
        dx_rem = START - lx

        if ok:
            if not self.frozen:
                obs = extract_door_obs(raw, O, T, ok[0])
                if obs is not None:
                    self.door_obs.append(obs)
                    fit = fit_door_frame_multiview(self.door_obs)
                    if fit is not None:
                        self.frame0.set_pose(*fit)
                if dx_rem < 0.22:
                    self.frozen = True
        return self.frame0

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
        # Arm stays at nominal ready pose for t <= 1.0 s so wrist32.onnx door-state classifier is 100% in-domain!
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

                # Same-frame 3D geometric door-closure verification:
                # Compare triangulated handle X/Y against fresh close-range door panel edges (t<=1.0s),
                # which is immune to 5-10cm arrival offset yet strictly rejects open/ajar doors!
                votes = self.log.get("panel_votes", 0)
                mean_p = float(np.mean(v.doors)) if v.doors else 0.0
                geom_closed = False
                if len(self.near_panel_x) >= 4:
                    px_med = float(np.median(self.near_panel_x))
                    py_med = float(np.median(self.near_panel_y))
                    # For a closed door, hinge plane X is ~0.06m behind grip X (within +-0.08m uncalibrated panel offset)
                    # and ~0.70m left of grip Y; an open door (>=15 deg) swings grip inward by >15-20cm!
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


def route_to_v2(r, eye, lane):
    """Docking controller in rotated DoorFrame with reverse-and-realign recovery."""
    odom = eye.odom
    u = b = 0.0
    backing = False
    for ms in range(42000):
        if ms % 500 == 0:
            eye.steer(ms)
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


def run_v2(args):
    seed, calib_noise, know_wall_yaw = args
    o = config(seed, "normal")
    rng = np.random.default_rng(90000 + seed)
    log = {"seed": seed, "slot": o.slot, "far": bool(seed % 2)}

    try:
        r = scene(o)
        d, p, m = r.d, r.p, r.m
        odom = RealOdom(m, d, p, rng, know_wall_yaw=know_wall_yaw, init_yaw_err_deg=1.5 if know_wall_yaw else 0.0)
        phys = PhysicalMonitor(r, o)

        orig_drive = p.drive
        in_passage_flag = [False]

        def hooked_drive(mm, dd, v, diff):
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

        eye = MonoV2Eye(r, log, odom, rng, calib_noise=calib_noise)

        orig_p_cmd = p.command
        push_yield = [0.0]
        anchor_base = [None]

        def v2_p_command(mm, dd, t, sample=None):
            if t < 3.45:
                orig_p_cmd(mm, dd, t, sample)
                # Keep arm stationary at ready until t=1.05s for clean in-domain door-state classification,
                # then execute active-parallax wrist arc during t=1.05..3.35s for online hand-eye self-calibration!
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

            # Smoothly transfer the 4mm self-calibrated XY door-frame offset into DoorFrame itself (t=10.7..12.2s)
            # so BOTH chassis and arm stay centered on the true door with zero reach overflow!
            if t >= 10.7 and r.vision.locked and r.vision.position is not None:
                if anchor_base[0] is None:
                    nominal_xy = np.array([HX - 0.06, HY - 0.70])
                    d_loc_xy = r.vision.position[:2] - nominal_xy
                    d_odom_xy = eye.frame0.R[:2, :2] @ d_loc_xy
                    anchor_base[0] = (eye.frame0.dx, eye.frame0.dy, eye.frame0.psi, d_loc_xy.copy(), d_odom_xy.copy())
                dx0, dy0, psi0, _, d_odom_xy = anchor_base[0]
                w_tr = smooth((t - 10.7) / 1.5)
                eye.frame0.set_pose(dx0 + w_tr * d_odom_xy[0], dy0 + w_tr * d_odom_xy[1], psi0)

            if 11.5 < t < 22.08 and sample is not None and sample[2] is not None:
                q_meas = eye.read_noisy_arm_q()
                lag = float(np.linalg.norm(dd.ctrl[p.arm[:3]] - q_meas[:3]))
                if lag > 0.010:
                    push_yield[0] = min(0.022, push_yield[0] + 0.0005)
                else:
                    push_yield[0] = max(0.0, push_yield[0] - 0.00015)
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
                # Hold realistic compliant grip aperture (do not let avg_g=0 wind adapt down to -1.8mm)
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
            eye.scan()
            nav, delta = route_to_v2(r, eye, LANE)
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

            end_pos, end_yaw = odom.drift(d)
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


if __name__ == "__main__":
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    first = int(sys.argv[3]) if len(sys.argv) > 3 else 12000
    out_dir = Path(os.getenv("RESULTS_DIR", "monoY/mono_v2_30"))
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(first, first + n_seeds))

    t0 = time.time()
    tasks = [(s, True, False) for s in seeds]
    if workers <= 1:
        rows = [run_v2(a) for a in tasks]
    else:
        with concurrent.futures.ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(run_v2, tasks))

    (out_dir / "mono_v2_full_nocheat.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))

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

    summary = dict(
        n=len(rows), passed=passed, selected_ok=sel, locked=locked, unlocked=unlocked,
        cleared_tail=cleared, collisions=coll,
        psi_err_deg=stats("psi_err_deg"), initial_mm=stats("initial_mm"), after_mm=stats("after_mm"),
        max_force_N=stats("max_force_N"), odom_arrive_cm=stats("odom_arrive_cm"),
        reasons=dict(reasons.most_common(10)), elapsed_s=round(time.time() - t0, 1),
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[mono_v2 FULL NO-CHEAT] {passed}/{len(rows)} ok | sel={sel} lock={locked} unlock={unlocked} clear={cleared} coll={coll} | psi_deg={summary['psi_err_deg']} | init_mm={summary['initial_mm']} -> after_mm={summary['after_mm']} | maxF={summary['max_force_N']} | {summary['elapsed_s']}s", flush=True)
    if reasons:
        print("  failures:", dict(reasons), flush=True)
        for r in rows:
            if r["status"] != "ok":
                print(f"    seed={r['seed']} far={int(r['far'])} status={r['status']} psi_err={r.get('psi_err_deg')} init={r.get('initial_mm')} after={r.get('after_mm')} rms={r.get('rms')} down={r.get('down_deg')} peak={r.get('peak_deg')} maxF={r.get('max_force_N')} nav_res={r.get('nav_residual')}", flush=True)
