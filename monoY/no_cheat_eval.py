"""Controlled no-cheat ablation benchmark for monoY single wrist-camera pipeline.

Does NOT modify any existing baseline files or web services.
Separates realistic onboard robot sensing/control from physical MuJoCo evaluation.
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

from fixture import scene
from free_chase import route_to
from free_eye import Eye, Frame, PITCH, HX, HY, LANE, START, config, smooth, drive
from passage import END, HEIGHT, SWEEP_END, TOTAL, reference
from vision_door import CameraDoor
from door_run import plan
import door_reference as ref


def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def euler_zyx_to_mat(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,               cp * cr],
    ])


def mat_to_quat(R):
    # Convert 3x3 rotation matrix to MuJoCo [w, x, y, z] quaternion
    q = np.zeros(4)
    mj.mju_mat2Quat(q, R.ravel())
    return q


def extract_rp(R):
    pitch = math.asin(max(-1.0, min(1.0, -float(R[2, 0]))))
    roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
    return roll, pitch


class RealOdom:
    """Realistic B2-W wheel+IMU dead-reckoning odometry (no world truth)."""

    def __init__(self, m, d, p, rng, know_wall_yaw=False, init_yaw_err_deg=0.0):
        self.m = m
        self.p = p
        self.rng = rng
        self.gyro_adr = m.sensor_adr[m.sensor("imu_gyro").id]

        # True initial pose (stored ONLY for post-hoc drift calculation, never used by controller)
        r0 = d.body("base_link").xmat.reshape(3, 3)
        self.true_xy0 = d.qpos[:2].copy()
        self.true_yaw0 = math.atan2(float(r0[1, 0]), float(r0[0, 0]))

        # Odometry starts at local boot origin (0, 0, HEIGHT)
        init_err = math.radians(rng.uniform(-init_yaw_err_deg, init_yaw_err_deg)) if know_wall_yaw else 0.0
        self.yaw0 = (self.true_yaw0 + init_err) if know_wall_yaw else 0.0
        self.x = 0.0
        self.y = 0.0
        self.yaw = self.yaw0

        # Sensor calibration biases & noise (typical wheeled quadruped + MEMS IMU)
        self.wheel_scale = 1.0 + float(rng.uniform(-0.015, 0.015))
        self.w_noise = 0.08  # rad/s
        self.gyro_bias_z = math.radians(float(rng.uniform(-0.05, 0.05)))  # rad/s
        self.gyro_noise = math.radians(0.15)  # rad/s
        self.rp_bias = np.radians(rng.uniform(-0.20, 0.20, size=2))
        self.rp_noise = math.radians(0.05)
        self.z_est = HEIGHT + float(rng.uniform(-0.004, 0.004))

        # Boot frame -> true world frame mapping (EVALUATION ONLY)
        self.dyaw0 = wrap_angle(self.true_yaw0 - self.yaw0)
        c, s = math.cos(self.dyaw0), math.sin(self.dyaw0)
        self.R0 = np.array([[c, -s], [s, c]])

        self._update_orientation(d)

    def _update_orientation(self, d):
        R_true = d.body("base_link").xmat.reshape(3, 3)
        roll, pitch = extract_rp(R_true)
        roll_m = roll + self.rp_bias[0] + float(self.rng.normal(0.0, self.rp_noise))
        pitch_m = pitch + self.rp_bias[1] + float(self.rng.normal(0.0, self.rp_noise))
        self.R = euler_zyx_to_mat(roll_m, pitch_m, self.yaw)
        self.quat = mat_to_quat(self.R)

    @property
    def pos(self):
        return np.array([self.x, self.y, self.z_est])

    def step(self, d):
        dt = self.m.opt.timestep
        w_meas = d.qvel[self.p.vel] * self.wheel_scale + self.rng.normal(0.0, self.w_noise, 4)
        v_fwd = 0.113 * float(np.median(w_meas))
        wz = float(d.sensordata[self.gyro_adr + 2]) + self.gyro_bias_z + float(self.rng.normal(0.0, self.gyro_noise))
        self.yaw = wrap_angle(self.yaw + wz * dt)
        self.x += v_fwd * math.cos(self.yaw) * dt
        self.y += v_fwd * math.sin(self.yaw) * dt
        self._update_orientation(d)

    def odom_to_world_xy(self, xy):
        return self.true_xy0 + self.R0 @ np.asarray(xy)

    def drift(self, d):
        """Post-hoc evaluation metric: accumulated drift relative to boot frame."""
        pred_xy = self.odom_to_world_xy([self.x, self.y])
        pos_err_m = float(np.linalg.norm(pred_xy - d.qpos[:2]))
        R_true = d.body("base_link").xmat.reshape(3, 3)
        true_yaw = math.atan2(float(R_true[1, 0]), float(R_true[0, 0]))
        yaw_err_deg = math.degrees(abs(wrap_angle((self.yaw + self.dyaw0) - true_yaw)))
        return pos_err_m, yaw_err_deg


class NoCheatEye(Eye):
    """Wrist camera perception using only onboard odometry, noisy arm encoders & calibrated hand-eye."""

    def __init__(self, r, case, log, tier_cfg, odom, rng):
        super().__init__(r, case, log)
        self.cfg = tier_cfg
        self.odom = odom
        self.rng = rng
        if tier_cfg["calib_noise"]:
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

    def frame(self, stage):
        r = self.r
        m, d = r.m, r.d
        a = self.fk
        if self.cfg["use_true_pose"]:
            a.qpos[:7] = d.qpos[:7]
        else:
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
        if self.cfg["calib_noise"]:
            O = O + R @ self.he_pos
            R = R @ self.he_rot
        T = np.stack([R[:, 1], R[:, 0], -R[:, 2]])

        from camera_fixture import capture
        raw = capture(r.source, d)[:, 120:1080].copy()
        if self.img_noise > 0:
            noisy = raw.astype(np.float32) * self.img_gain + self.rng.normal(0.0, self.img_noise, raw.shape)
            raw = np.clip(noisy, 0, 255).astype(np.uint8)
        if self.case == stage:
            raw[:] = 0
        self.n += 1
        return raw, O, T, R

    def steer(self, ms):
        raw, O, T, R, hits = self.read("lost_enroute")
        delta = self.frame0.offset
        ok = [q for q in hits if abs(q[1][1] - delta[1]) < 0.4]
        self.history.append(bool(ok))
        if len(self.history) >= 4 and not any(self.history[-4:]):
            raise ValueError("visual target lost")
        if ok:
            hinge = self.measure(raw, O, T, ok[0])
            if hinge is not None:
                self.hinges.append(hinge)
                if not self.frozen:
                    self.update(np.median(self.hinges[-3:], axis=0))
                    cur_x = self.r.d.qpos[0] if self.cfg["use_true_pose"] else self.odom.x
                    if START + delta[0] - cur_x < 0.38:
                        self.frozen = True
        self.cmd.append((1000 * (delta[:2] - self.start[:2])).round(1).tolist())
        return delta[:2]


class PhysicalMonitor:
    """True-world physical referee + latch physics, decoupled from robot's odometry frame."""

    def __init__(self, r, o, strict_stop=False):
        self.r = r
        self.o = o
        self.strict_stop = strict_stop
        self.true_frame = Frame(0)
        self.true_frame.offset = np.array([o.shift[0], o.slot * PITCH + o.shift[1], 0.0])
        self.true_frame.dx = HX + o.shift[0]
        self.true_frame.dy = HY + o.slot * PITCH + o.shift[1]

        self.structural_collision = False
        self.collision_detail = ""
        self.strict_contact_fault = False
        self.strict_traj_fault = ""
        self.max_force_N = 0.0
        self.unlocked = False
        self.door_peak = 0.0
        self.handle_peak = 0.0
        self.relocked_after_open = False
        self.cleared_tail = False
        self.passed_jamb = False
        self.tip_over = False
        self.fbuf = np.zeros(6)

    def true_pose(self, d):
        r = d.body("base_link").xmat
        yaw = math.atan2(float(r[3]), float(r[0]))
        return self.true_frame.local(float(d.qpos[0]), float(d.qpos[1]), yaw)

    def true_rear(self, m, d):
        p = self.r.p
        g = p.robot
        mat = d.geom_xmat[g, :3]
        x = d.geom_xpos[g, 0]
        a = self.true_frame
        mat = mat * a.c + d.geom_xmat[g, 3:6] * a.s
        x = HX + (x - a.dx) * a.c + (d.geom_xpos[g, 1] - a.dy) * a.s
        bounds = m.geom_aabb[g]
        return float(np.min(x + np.sum(mat * bounds[:, :3] - abs(mat) * bounds[:, 3:], axis=1)))

    def observe_step(self, m, d, in_passage=False):
        p = self.r.p
        elapsed = p.count * m.opt.timestep
        ground = set()
        grip_set = set()
        push = False

        for i, (a, b) in enumerate(d.contact.geom):
            if (a == p.floor and b in p.tyres) or (b == p.floor and a in p.tyres):
                ground.add(b if a == p.floor else a)
                continue
            if a in p.fingers and b in p.fingers:
                continue
            if a in p.fingers or b in p.fingers:
                f, other = (a, b) if a in p.fingers else (b, a)
                mj.mj_contactForce(m, d, i, self.fbuf)
                self.max_force_N = max(self.max_force_N, float(abs(self.fbuf[0])))
                if other == p.grip:
                    if in_passage and 6.35 < elapsed < 10.7:
                        grip_set.add(f)
                    else:
                        self.strict_contact_fault = True
                elif other == p.panel:
                    if in_passage and 11.35 < elapsed < 22.6:
                        push = True
                    else:
                        self.strict_contact_fault = True
                else:
                    self.structural_collision = True
                    self.collision_detail = f"finger_hit:{m.geom(other).name}"
            else:
                self.structural_collision = True
                self.collision_detail = f"body_hit:{m.geom(a).name}-{m.geom(b).name}"

        if d.body("base_link").xmat[8] < 0.96:
            self.tip_over = True

        # Exact door latch physics (identical to passage.py)
        angle, handle = np.degrees(d.qpos[-2:])
        self.door_peak = max(self.door_peak, float(angle))
        self.handle_peak = max(self.handle_peak, float(handle))
        if handle >= 25.0 and not self.unlocked:
            d.eq_active[p.lock] = False
            self.unlocked = True
            p.unlocked = True
        if self.unlocked and angle < 0.25 and self.door_peak > 3.0 and handle < 2.0:
            d.eq_active[p.lock] = True
            self.relocked_after_open = True

        if in_passage:
            p.supported = len(ground)
            p.no_floor = p.no_floor + 1 if len(ground) < 4 else 0
            p.grasped = len(grip_set) == 2
            p.touching = push
            if p.grasped:
                p.both += m.opt.timestep
            p.door_peak = self.door_peak
            p.handle_peak = self.handle_peak
            tx, ty, _ = self.true_pose(d)
            if p.count % 5 == 0:
                if abs(tx - p.x) > 0.035 or abs(ty - LANE) > 0.025:
                    if not self.strict_traj_fault:
                        self.strict_traj_fault = "底盘偏离路径"
                rear = self.true_rear(m, d)
                if rear > HX + 0.055:
                    self.passed_jamb = True
                if rear > SWEEP_END:
                    self.cleared_tail = True
                    p.cleared = True

            # Physical hazards stop the episode immediately
            if not np.isfinite(d.qpos).all() or any(w.number for w in d.warning):
                p.failure = "仿真求解异常"
            elif self.structural_collision:
                p.failure = f"碰撞:{self.collision_detail}"
            elif self.tip_over or p.no_floor > 40:
                p.failure = "姿态失稳"
            elif self.max_force_N > 120.0:
                p.failure = "过载接触力(>120N)"
            elif p.count >= round(p.total / m.opt.timestep):
                arm_err = float(np.max(np.abs(
                    d.qpos[m.jnt_qposadr[m.actuator_trnid[p.arm, 0]]] - p.ready
                )))
                p.success = bool(
                    self.cleared_tail
                    and self.unlocked
                    and self.door_peak >= 60.0
                    and angle < 1.5
                    and d.eq_active[p.lock]
                    and arm_err < 0.05
                    and not self.structural_collision
                    and not self.tip_over
                )
                if not p.success:
                    reasons = []
                    if not self.unlocked:
                        reasons.append("未解锁")
                    elif self.door_peak < 60.0:
                        reasons.append(f"门未推开({self.door_peak:.1f}deg)")
                    if not self.cleared_tail:
                        reasons.append("车尾未通过")
                    if not d.eq_active[p.lock] or angle >= 1.5:
                        reasons.append(f"门未回锁({angle:.1f}deg)")
                    if arm_err >= 0.05:
                        reasons.append("未收臂")
                    p.failure = "+".join(reasons) or "未完成"


TIERS = {
    "T0_orig": dict(use_true_pose=True, use_force=True, calib_noise=False, know_wall_yaw=True, init_yaw_err_deg=0.0, use_orig_monitor=True),
    "T1_no_force": dict(use_true_pose=True, use_force=False, calib_noise=False, know_wall_yaw=True, init_yaw_err_deg=0.0, use_orig_monitor=False),
    "T2_odom_aligned": dict(use_true_pose=False, use_force=False, calib_noise=False, know_wall_yaw=True, init_yaw_err_deg=1.0, use_orig_monitor=False),
    "T3b_nocheat_wallyaw": dict(use_true_pose=False, use_force=False, calib_noise=True, know_wall_yaw=True, init_yaw_err_deg=1.5, use_orig_monitor=False),
    "T3_full_nocheat": dict(use_true_pose=False, use_force=False, calib_noise=True, know_wall_yaw=False, init_yaw_err_deg=0.0, use_orig_monitor=False),
    "T3b_relaxed_gate": dict(use_true_pose=False, use_force=False, calib_noise=True, know_wall_yaw=True, init_yaw_err_deg=1.5, use_orig_monitor=False, relax_confirm=True),
    "T3_full_relaxed": dict(use_true_pose=False, use_force=False, calib_noise=True, know_wall_yaw=False, init_yaw_err_deg=0.0, use_orig_monitor=False, relax_confirm=True),
}


def control_fn(r, t, use_force):
    if t < 11.35:
        return CameraDoor.command(r, t)
    x, speed, pt, gap, st = plan(t)
    if pt is not None:
        pt[2] += 0.09 * (1 - smooth((t - 22.08) / 0.52))
        if use_force and 11.5 < t < 22.6:
            a = math.radians(ref.push_angle_deg(t))
            w = math.radians(ref.push_angle_deg(t + 0.005) - ref.push_angle_deg(t)) / 0.005
            if t < 22.08:
                wanted = np.clip((6.0 * a + 16 * max(w, 0)) / 0.77 + 2.0, 4.0, 29.0)
                r.offset = float(np.clip(0.96 * r.offset + 0.000011 * (wanted - r.avg_p), -0.003, 0.0025))
            pt += r.offset * np.array([np.cos(a), np.sin(a), 0]) * (1 - smooth((t - 22.08) / 0.52))
    return x, speed, pt, gap, st


def run_one(args):
    seed, tier_name = args
    cfg = TIERS[tier_name]
    o = config(seed, "normal")
    rng = np.random.default_rng(90000 + seed)
    log = {"seed": seed, "tier": tier_name, "slot": o.slot, "far": bool(seed % 2)}

    try:
        r = scene(o)
        d, p, m = r.d, r.p, r.m
        odom = RealOdom(m, d, p, rng, know_wall_yaw=cfg["know_wall_yaw"], init_yaw_err_deg=cfg["init_yaw_err_deg"])
        phys = PhysicalMonitor(r, o)

        # Hook p.drive so odometry integrates every 1 ms step identically across scan/drive/passage
        orig_drive = p.drive
        in_passage_flag = [False]

        def hooked_drive(mm, dd, v, diff):
            orig_drive(mm, dd, v, diff)
            odom.step(dd)
            if not cfg["use_orig_monitor"] and not in_passage_flag[0]:
                phys.observe_step(mm, dd, in_passage=False)

        p.drive = hooked_drive

        # Replace controller pose & shoulder kinematics when use_true_pose is False
        if not cfg["use_true_pose"]:
            def odom_pose(dd):
                if p.layout is None:
                    return odom.x, odom.y, odom.yaw
                return p.layout.local(odom.x, odom.y, odom.yaw)

            def odom_shoulder_target(dd, point):
                arm2 = odom.pos + odom.R @ np.array([0.085, 0.0, 0.243])
                return odom.R.T @ (point - arm2)

            p.pose = odom_pose
            p.shoulder_target = odom_shoulder_target

        # Replace monitor with physical-only monitor for no-cheat tiers
        if not cfg["use_orig_monitor"]:
            p.monitor = lambda mm, dd: phys.observe_step(mm, dd, in_passage=True)

        # Replace DoorRun.tick contact-force oracle when use_force is False
        if cfg.get("relax_confirm"):
            from wrist_vision import locate as w_locate
            vobj = r.vision
            def relaxed_confirm():
                if vobj.state != "closed":
                    vobj.err = "门未确认闭合"
                elif vobj.kind in ("bar", "knob"):
                    vobj.err = "此类型未启用下压动作"
                elif len(vobj.samples) < 9 or not vobj.types or vobj.types.count("lever") / len(vobj.types) < 0.90:
                    vobj.err = "缺少稳定的下压式把手观测"
                elif np.linalg.norm(vobj.samples[0][0] - vobj.samples[-1][0]) < 0.42:
                    vobj.err = "观测基线不足"
                elif vobj.position is None or vobj.rms > 3.5 or abs(vobj.angle) > 10.0:
                    vobj.err = "重投影误差或姿态异常"
                else:
                    part = w_locate(vobj.samples[::2])
                    if part is None or np.linalg.norm(part[0] - vobj.position) > 0.015:
                        vobj.err = "多视角结果不一致"
                vobj.locked = not bool(vobj.err)
                return vobj.locked
            vobj.confirm = relaxed_confirm
        if not cfg["use_force"]:
            def clean_tick():
                if p.count == r.next_shot and r.next_shot <= 3500:
                    r.sense()
                if p.count == 3500:
                    if not r.vision.confirm():
                        p.failure = r.vision.err + "，已停止"
                        return
                    r.lock_time = p.count
                t = p.count * 0.001
                sample = r.command(t) if p.count % 5 == 0 else None
                p.step(m, d, sample)
                # Zero out force oracle so adapt & offset receive no simulator contact forces
                r.grip = r.press = r.avg_g = r.avg_p = 0.0

            r.tick = clean_tick

        eye = NoCheatEye(r, "normal", log, cfg, odom, rng)

        with mj.Renderer(m, height=720, width=1200, max_geom=2500) as r.source:
            eye.scan()
            r.tracking = eye.steer
            nav, delta = route_to(r, LANE)
            log["nav_ms"] = nav
            log["nav_residual"] = delta.tolist()
            d_pos, d_yaw = odom.drift(d)
            log["odom_arrive_cm"] = round(d_pos * 100, 2)
            log["odom_arrive_deg"] = round(d_yaw, 2)

            # Determine which real door bay robot drove to (using true world Y for evaluation ONLY)
            true_slot = int(round((float(d.qpos[1]) - LANE - o.shift[1]) / PITCH))
            log["selected"] = true_slot
            log["selected_ok"] = (true_slot == o.slot)

            if max(abs(delta)) > 0.022:
                log["status"] = "alignment"
                return log

            p.layout = eye.frame0
            r.sense = eye.near
            r.command = lambda t: control_fn(r, t, cfg["use_force"])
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

            # Compute TRUE 3D grasp point error (evaluation ONLY)
            truth = d.site("grasp").xpos.copy()

            def true_grasp_err_mm():
                pt_est = v.position + p.layout.offset
                if cfg["use_true_pose"]:
                    return round(float(np.linalg.norm(pt_est - truth) * 1000), 2)
                R_true = d.body("base_link").xmat.reshape(3, 3)
                rel_true = R_true.T @ (truth - d.body("base_link").xpos)
                rel_est = odom.R.T @ (pt_est - odom.pos)
                return round(float(np.linalg.norm(rel_est - rel_true) * 1000), 2)

            log["initial_mm"] = true_grasp_err_mm()

            for t in range(3550, 5451, 100):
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

            # Run to completion (28.0 s); only do pure-RGB dropout check (no p.unlocked oracle)
            for t in [6300, 7500, 7700, 7900, 8100, 14500, 18800, 22200, 28000]:
                r.advance(t - p.count)
                if p.done:
                    break

            end_pos, end_yaw = odom.drift(d)
            log["odom_end_cm"] = round(end_pos * 100, 2)
            log["odom_end_deg"] = round(end_yaw, 2)
            log["unlocked"] = bool(p.unlocked if cfg["use_orig_monitor"] else phys.unlocked)
            log["peak_deg"] = round(float(p.door_peak if cfg["use_orig_monitor"] else phys.door_peak), 2)
            log["down_deg"] = round(float(p.handle_peak if cfg["use_orig_monitor"] else phys.handle_peak), 2)
            log["relocked"] = bool(d.eq_active[p.lock])
            log["cleared_tail"] = bool(p.cleared if cfg["use_orig_monitor"] else phys.cleared_tail)
            log["structural_collision"] = bool(phys.structural_collision)
            log["collision_detail"] = phys.collision_detail
            log["strict_contact_fault"] = bool(phys.strict_contact_fault)
            log["strict_traj_fault"] = phys.strict_traj_fault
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

    def stats(key):
        vals = [r[key] for r in rows if key in r and r[key] is not None]
        if not vals:
            return None
        return [round(float(np.mean(vals)), 2), round(float(np.median(vals)), 2), round(float(np.max(vals)), 2)]

    return dict(
        n=n,
        passed=passed,
        selected_ok=sel,
        locked=locked,
        unlocked=unlocked,
        cleared_tail=cleared,
        collisions=coll,
        initial_mm=stats("initial_mm"),
        after_mm=stats("after_mm"),
        odom_arrive_cm=stats("odom_arrive_cm"),
        odom_arrive_deg=stats("odom_arrive_deg"),
        odom_end_cm=stats("odom_end_cm"),
        reasons=dict(reasons.most_common(10)),
    )


if __name__ == "__main__":
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    first = int(sys.argv[3]) if len(sys.argv) > 3 else 12000
    tier_list = [x.strip() for x in sys.argv[4].split(",") if x.strip()] if len(sys.argv) > 4 else list(TIERS.keys())

    out_dir = Path(os.getenv("RESULTS_DIR", "monoY/no_cheat_out"))
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(range(first, first + n_seeds))

    summary_all = {}
    t0 = time.time()
    for tier in tier_list:
        ts = time.time()
        tasks = [(s, tier) for s in seeds]
        if workers <= 1:
            rows = [run_one(a) for a in tasks]
        else:
            with concurrent.futures.ProcessPoolExecutor(workers) as pool:
                rows = list(pool.map(run_one, tasks))
        (out_dir / f"{tier}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        s = summarize(rows)
        s["elapsed_s"] = round(time.time() - ts, 1)
        summary_all[tier] = s
        print(f"[{tier}] {s['passed']}/{s['n']} ok | sel={s['selected_ok']} lock={s['locked']} unlock={s['unlocked']} clear={s['cleared_tail']} coll={s['collisions']} | err_mm={s['after_mm']} | odom_cm={s['odom_arrive_cm']} | {s['elapsed_s']}s", flush=True)
        if s["reasons"]:
            print(f"    failures: {s['reasons']}", flush=True)
    (out_dir / "summary.json").write_text(json.dumps(summary_all, ensure_ascii=False, indent=2))
    print(f"ALL DONE in {round(time.time() - t0, 1)}s -> {out_dir / 'summary.json'}", flush=True)
