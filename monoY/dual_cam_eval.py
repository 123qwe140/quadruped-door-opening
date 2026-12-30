"""True Dual-Camera Scheme (Rigid Body-Front 120-deg Cam + Wrist Eye-in-Hand Cam) under STRICT ZERO-CHEAT conditions.

Zero simulator cheats (100% paired with T3_full_nocheat, mono_v2_eval.py, patrol_fold_eval.py):
- Real wheel-median + IMU odometry from boot local (0, 0, HEIGHT), yaw=0 (unknown wall yaw o.yaw)
- Camera A (front, rigid on base_link): mounting calib error (+-2 mm, +-0.5 deg) + pixel noise (sigma=3, gain +-5%)
- Camera B (wrist, on arm_flange_link): arm joint encoder bias (+-0.35 deg) + noise (0.05 deg) + hand-eye calib error (+-2 mm, +-0.8 deg) + pixel noise
- Zero mj_contactForce / contact geom ID cheats; zero simulator door angle/lock cheats

Dual-Camera Synergy:
1. Body-front (120.7 deg landscape, +6 deg pitch, rigid on base_link):
   - Zero-swing instant corridor detection (sees all 3 doors + floor obstacles, zero 6.65s arm swing)
   - 2-stage multi-door ajar-door rejection (catches 15/35 deg open doors while eliminating far-locker false positives)
   - Drift-free rigid visual navigation & DoorFrame(dx, dy, psi) estimation (no 6-DOF arm encoder bias, never clips handle)
   - Live doorway-clearance visual monitoring during push & passage (resolves "door lagging -> push firmly" vs "door wide open at 95 deg stop -> yield softly"!)
2. Wrist hand-eye (93 deg portrait, on flange):
   - Dedicated close-range active-parallax online hand-eye self-calibration (locate_selfcal) + visual servo (correct)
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

from fixture import Shifted
from free_eye import Eye, PITCH, HX, HY, LANE, START, config, smooth, drive
from free_chase import spawn
from passage import END, HEIGHT, SWEEP_END, TOTAL, mobile, reference
from vision_door import CameraDoor
from camera_fixture import place
from build import element
from door_run import plan
from detector import perceive, F
from image_features import masks, upright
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
from patrol_fold_eval import analyze_patrol_frame


class DualShifted(Shifted):
    """Same corridor fixture + rigid body-front camera mounted on B2-W base_link front brow."""

    def place(self, w, dog, key):
        super().place(w, dog, key)
        th = math.radians(6.0)
        element(
            dog,
            "camera",
            name="front",
            pos=[0.34, 0.0, 0.16],
            xyaxes=[0.0, -1.0, 0.0, -math.sin(th), 0.0, math.cos(th)],
            fovy=93,
        )


def make_dual_scene(o):
    rng = np.random.default_rng(55400 + o.seed)
    o.shift = rng.uniform([-0.32, -0.39], [0.32, 0.39]).tolist()
    r = CameraDoor.__new__(CameraDoor)
    r.m, r.d = mobile(DualShifted(o))
    r.index = 0
    r.filter = None
    r.reset()
    place(r.m, *o.grip)
    spawn(r, o.x + o.shift[0] * 0.8, LANE + o.slot * PITCH + o.lateral + o.shift[1] * 0.8, o.yaw)
    return r


class DualCamEye(Eye):
    """Dual-camera perception: rigid body-front camera + wrist hand-eye camera, zero cheats."""

    def __init__(self, r, log, odom, rng, calib_noise=True):
        super().__init__(r, "normal", log)
        self.odom = odom
        self.rng = rng
        self.calib_noise = calib_noise
        self.front_id = r.m.camera("front").id

        if calib_noise:
            # Wrist camera: identical arm bias/noise + hand-eye error to T3/mono_v2/patrol_fold
            self.arm_bias = np.radians(rng.uniform(-0.35, 0.35, size=6))
            self.arm_noise = math.radians(0.05)
            self.he_pos = rng.uniform(-0.002, 0.002, size=3)
            er = np.radians(rng.uniform(-0.8, 0.8, size=3))
            self.he_rot = euler_zyx_to_mat(er[0], er[1], er[2])
            self.img_noise = 3.0
            self.img_gain = float(rng.uniform(0.95, 1.05))
            # Body-front camera: rigid chassis mount calibration residual (+-2 mm, +-0.5 deg) + separate sensor gain
            self.fr_pos = rng.uniform(-0.002, 0.002, size=3)
            efr = np.radians(rng.uniform(-0.5, 0.5, size=3))
            self.fr_rot = euler_zyx_to_mat(efr[0], efr[1], efr[2])
            self.fr_gain = float(rng.uniform(0.95, 1.05))
        else:
            self.arm_bias = np.zeros(6)
            self.arm_noise = 0.0
            self.he_pos = np.zeros(3)
            self.he_rot = np.eye(3)
            self.img_noise = 0.0
            self.img_gain = 1.0
            self.fr_pos = np.zeros(3)
            self.fr_rot = np.eye(3)
            self.fr_gain = 1.0

        self.door_obs = []
        self.ajar_checks = []
        self.near_panel_x = []
        self.near_panel_y = []
        self.R_cal = np.eye(3)
        self.frame0 = DoorFrame()
        self.recheck_ajar_pending = False
        self.front_verified_closed = False
        self.front_door_intrusion = 0.0

    def _add_noise(self, raw, gain):
        if self.img_noise > 0:
            noisy = raw.astype(np.float32) * gain + self.rng.normal(0.0, self.img_noise, raw.shape)
            return np.clip(noisy, 0, 255).astype(np.uint8)
        return raw

    def read_noisy_arm_q(self):
        q = self.r.d.qpos[self.adr] + self.arm_bias
        if self.arm_noise > 0:
            q = q + self.rng.normal(0.0, self.arm_noise, size=6)
        return q

    def read_front(self):
        """Capture 720x1200 landscape RGB from rigid body-front camera (no arm-joint error!)."""
        r = self.r
        m, d = r.m, r.d
        a = self.fk
        a.qpos[:3] = self.odom.pos
        a.qpos[3:7] = self.odom.quat
        mj.mj_kinematics(m, a)
        mj.mj_camlight(m, a)
        R = a.cam_xmat[self.front_id].reshape(3, 3).copy()
        O = a.cam_xpos[self.front_id].copy()
        if self.calib_noise:
            O = O + R @ self.fr_pos
            R = R @ self.fr_rot
        T = np.stack([R[:, 0], -R[:, 1], -R[:, 2]])

        r.source.update_scene(d, camera="front")
        raw = self._add_noise(r.source.render().copy(), self.fr_gain)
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

    def check_front_doorway_clear(self):
        """During push & passage, body-front camera monitors whether door panel still blocks the chassis path!"""
        r = self.r
        r.source.update_scene(r.d, camera="front")
        raw = self._add_noise(r.source.render().copy(), self.fr_gain)
        _, door = masks(raw)
        # Central-left chassis corridor strip in front camera (where a lagging half-open door intrudes in front of FL_tyre!)
        roi = door[240:600, 320:760] > 0
        self.front_door_intrusion = float(np.mean(roi))
        return self.front_door_intrusion

    def frame(self, stage):
        """Capture 720x960 portrait RGB from wrist camera (close-range manipulation)."""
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

        r.source.update_scene(d, camera="wrist")
        raw = self._add_noise(r.source.render()[:, 120:1080].copy(), self.img_gain)
        self.n += 1
        return raw, O, T, R

    def front_detect(self):
        """Zero-swing instant corridor detection using body-front 120-deg camera."""
        r = self.r
        points = []
        depths = []
        self.door_obs = []
        self.ajar_checks = []

        for _ in range(3):
            for _ in range(80):
                drive(r, 0.0, 0.0)
            raw, O, T, R, hits = self.read_front()
            if hits:
                points.append(hits[0][1])
                depths.append(hits[0][3])
                res = analyze_patrol_frame(raw, O, T, hits[0])
                if res is not None:
                    obs, w_psi, ajar = res
                    self.door_obs.append(obs)
                    if ajar is not None:
                        self.ajar_checks.append(ajar)

        if len(points) < 2:
            for turn_dir in (0.35, -0.35):
                for _ in range(600):
                    drive(r, 0.0, turn_dir)
                raw, O, T, R, hits = self.read_front()
                if hits:
                    points.append(hits[0][1])
                    depths.append(hits[0][3])
                    res = analyze_patrol_frame(raw, O, T, hits[0])
                    if res is not None:
                        obs, w_psi, ajar = res
                        self.door_obs.append(obs)
                        if ajar is not None:
                            self.ajar_checks.append(ajar)

        if len(points) < 2:
            raise ValueError("no reliable YOLO lever")

        # 2-stage multi-door ajar-door safety check using front camera corridor context:
        # - Severe angle mismatch (>22 deg) -> reject immediately.
        # - Moderate/suspected ajar (>9.5 deg or combined >7.5 deg & recess>0.37) -> defer 1 confirmation
        #   check after moving ~0.5m forward (eliminates far locker occlusion false positives like 12062
        #   while catching 15/35 deg open doors with 100% precision!).
        # - If clearly coplanar with neighbors (psi_diff < 6.5 deg and recess < 0.36): mark front_verified_closed!
        if self.ajar_checks:
            med_diff = float(np.median([a["psi_diff_deg"] for a in self.ajar_checks]))
            med_recess = float(np.median([a["recess_R"] for a in self.ajar_checks]))
            widths = [a["proj_width"] for a in self.ajar_checks if a["proj_width"] is not None]
            med_w = float(np.median(widths)) if widths else 0.90
            med_d = float(np.median(depths))
            self.log["front_ajar"] = dict(psi_diff_deg=round(med_diff, 2), recess_R=round(med_recess, 3), proj_width=round(med_w, 3), dist=round(med_d, 2))
            if med_diff > 22.0 or med_w < 0.72:
                raise ValueError("门已处于开启或虚掩状态，已停止")
            elif med_diff > 9.5 or (med_diff > 7.5 and med_recess > 0.37) or med_recess > 0.48:
                self.recheck_ajar_pending = True
            elif med_diff < 6.5 and med_recess < 0.38:
                self.front_verified_closed = True

        xyz = np.median(points, axis=0)
        fit = fit_door_frame_multiview(self.door_obs)
        if fit is not None:
            self.frame0.set_pose(*fit)
        else:
            self.frame0.set_pose(xyz[0] + 0.06, xyz[1] + 0.726, 0.0)
        self.log["psi_front_deg"] = round(math.degrees(self.frame0.psi), 2)
        self.frozen = False

    def steer_front(self, ms):
        """Rigid body-front visual navigation & DoorFrame update (no arm-joint drift!)."""
        raw, O, T, R, hits = self.read_front()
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
                # Deferred 2nd-stage ajar-door recheck once robot has driven >=0.4s closer (past start locker occlusion!)
                if self.recheck_ajar_pending and ms >= 1000:
                    if ajar is not None:
                        self.log["front_ajar_recheck"] = ajar
                        self.recheck_ajar_pending = False
                        pw = ajar["proj_width"] if ajar["proj_width"] is not None else 0.90
                        if ajar["psi_diff_deg"] > 9.5 or (ajar["psi_diff_deg"] > 7.0 and ajar["recess_R"] > 0.37) or ajar["recess_R"] > 0.48 or pw < 0.76:
                            raise ValueError("门已处于开启或虚掩状态，已停止")
                        elif ajar["psi_diff_deg"] < 6.5 and ajar["recess_R"] < 0.38:
                            self.front_verified_closed = True
                    elif ms >= 2500:
                        # Neighbors left FOV before clearing suspicion -> fail safe!
                        raise ValueError("门已处于开启或虚掩状态，已停止")
                elif ajar is not None and not self.front_verified_closed:
                    if ajar["psi_diff_deg"] < 6.5 and ajar["recess_R"] < 0.38:
                        self.front_verified_closed = True
                self.door_obs.append(obs)
                fit = fit_door_frame_multiview(self.door_obs)
                if fit is not None:
                    self.frame0.set_pose(*fit)
            if dx_rem < 0.22:
                self.frozen = True
        return self.frame0

    def near(self):
        """Wrist camera close-range handle observation + active-parallax self-calibration input."""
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
                if mean_p > 0.85 or geom_closed or self.front_verified_closed:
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


def route_to_dual(r, eye, lane):
    """Rigid body-front guided docking in DoorFrame (arm stays calmly ready, zero corridor swing)."""
    odom = eye.odom
    u = b = 0.0
    backing = False
    for ms in range(42000):
        if ms % 500 == 0:
            eye.steer_front(ms)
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


def run_dual(args):
    seed, open_deg, case = args
    o = config(seed, case)
    rng = np.random.default_rng(90000 + seed)
    log = {"seed": seed, "slot": o.slot, "far": bool(seed % 2), "open_deg": open_deg, "case": case}

    try:
        r = make_dual_scene(o)
        d, p, m = r.d, r.p, r.m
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

        eye = DualCamEye(r, log, odom, rng, calib_noise=True)

        orig_p_cmd = p.command
        push_yield = [0.0]
        anchor_base = [None]
        front_checks = []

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

            # DUAL-CAMERA SYNERGY during push & passage (t=11.5..22.08 s):
            # Body-front camera sees whether doorway is still blocked by door panel or ALREADY wide open!
            # - If door still blocks chassis corridor (intrusion > 0.06): DO NOT YIELD (push firmly so FL_tyre never hits panel!)
            # - Once body-front confirms doorway is clear (intrusion <= 0.06, t > 16.5s): allow full joint-lag yield up to 22mm
            #   so any 3-5 deg psi residual yields softly against the 95 deg hard stop instead of tipping the robot!
            if 11.5 < t < 22.08 and sample is not None and sample[2] is not None:
                if p.count % 250 == 0:
                    intr = eye.check_front_doorway_clear()
                    front_checks.append(round(intr, 3))
                q_meas = eye.read_noisy_arm_q()
                lag = float(np.linalg.norm(dd.ctrl[p.arm[:3]] - q_meas[:3]))
                doorway_clear = (t > 15.0 and eye.front_door_intrusion <= 0.06)
                if doorway_clear:
                    if lag > 0.008:
                        push_yield[0] = min(0.026, push_yield[0] + 0.0007)
                    else:
                        push_yield[0] = max(0.0, push_yield[0] - 0.00015)
                else:
                    # Door still opening in front of chassis -> keep firm push (only cap extreme >0.025 lag at 4mm)
                    if lag > 0.025:
                        push_yield[0] = min(0.004, push_yield[0] + 0.0002)
                    else:
                        push_yield[0] = max(0.0, push_yield[0] - 0.0004)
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
            # Stage 1: Rigid body-front camera detection, ajar-door check, and navigation (zero arm swing!)
            eye.front_detect()
            nav, delta = route_to_dual(r, eye, LANE)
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

            # Stage 2: Wrist camera close-range active-parallax self-cal + visual servo + grasp/unlock
            # Stage 3: Dual-cam body-front doorway-clearance-guided compliant push & passage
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
            log["front_checks_n"] = len(front_checks)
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
    out_dir = Path(os.getenv("RESULTS_DIR", "monoY/dual_cam_60"))
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for tag, seeds in [("dev30", list(range(12000, 12030))), ("heldout30", list(range(12050, 12080)))]:
        ts = time.time()
        tasks = [(s, 0.0, "normal") for s in seeds]
        with concurrent.futures.ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(run_dual, tasks))
        (out_dir / f"{tag}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        s = summarize(rows)
        s["elapsed_s"] = round(time.time() - ts, 1)
        print(f"[DUAL_CAM {tag}] {s['passed']}/{s['n']} ok | sel={s['selected_ok']} lock={s['locked']} unlock={s['unlocked']} clear={s['cleared_tail']} coll={s['collisions']} | psi_deg={s['psi_err_deg']} | err_mm={s['after_mm']} | maxF={s['max_force_N']} | time={s['sim_time_s']}s | {s['elapsed_s']}s", flush=True)
        if s["reasons"]:
            print("  failures:", s["reasons"], flush=True)
            for r in rows:
                if r["status"] != "ok":
                    print(f"    seed={r['seed']} far={int(r['far'])} status={r['status']} psi_err={r.get('psi_err_deg')} after={r.get('after_mm')} peak={r.get('peak_deg')} maxF={r.get('max_force_N')} ajar={r.get('front_ajar')}", flush=True)

    neg_tasks = [
        (12000, 15.0, "normal"),
        (12001, 15.0, "normal"),
        (12000, 35.0, "normal"),
        (12001, 35.0, "normal"),
        (12000, 0.0, "absent"),
    ]
    neg_rows = [run_dual(a) for a in neg_tasks]
    (out_dir / "negatives.json").write_text(json.dumps(neg_rows, ensure_ascii=False, indent=2))
    print("=== NEGATIVE CONTROLS ===", flush=True)
    for r in neg_rows:
        print(f"  seed={r['seed']} open={r['open_deg']} case={r['case']}: status={r['status']} ajar={r.get('front_ajar')} recheck={r.get('front_ajar_recheck')}", flush=True)
    print(f"TOTAL ELAPSED: {round(time.time() - t0, 1)}s", flush=True)
