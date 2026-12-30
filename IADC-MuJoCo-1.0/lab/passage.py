"""Mobile B2-W / PiPER-L scenario. Only motors and arm servos receive commands."""

import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from build import ROOT, assemble, box, element, reset, vec
from door_reference import (
    END,
    GRIP_END,
    HEIGHT,
    HX,
    HY,
    LANE,
    PANEL_START,
    PULL,
    RELEASE,
    RETRACT,
    START,
    STOP,
    SWEEP_END,
    TOTAL,
    TRANSFER_END,
    draw_angle,
    draw_orientation,
    mix,
    reference,
    smooth,
    steady_angle_deg,
    tool_angle,
)
from door_reference import target as target

WHEELS = ("FL", "FR", "RL", "RR")


def mobile(layout=None):
    root = assemble()
    root.find("compiler").set("meshdir", str(ROOT / "assets"))
    world = root.find("worldbody")
    if PULL:
        hinge = world.find(".//joint[@name='hinge']")
        hinge.set("axis", "0 0 -1")
        # Keep the original closer. Match the two finger effort limits in the Xacro.
        for i in (1, 2):
            root.find(f".//actuator/position[@name='servo_gripper_joint{i}']").set(
                "forcerange", "-10 10"
            )
    dog = world.find("body[@name='base_link']")
    dog.set("pos", vec([START, LANE, HEIGHT]))
    dog.insert(0, ET.Element("freejoint", name="floating_base_joint"))
    eq = root.find("equality")
    for e in list(eq):
        eq.remove(e)
    key = root.find("keyframe/key")
    key.set("qpos", vec([START, LANE, HEIGHT, 1, 0, 0, 0]) + " " + key.get("qpos"))
    for w in WHEELS:
        wheel = dog.find(f".//body[@name='{w}_wheel_link']")
        geom = wheel.find("geom[@group='3']")
        geom.set("name", w + "_tyre")
        geom.set("solref", "0.005 1")
        geom.set("friction", "0.95 0.005 0.0001")
        wheel.find("joint").set("damping", "0.2")
    # Recess hinge-side post for the 40 mm thick leaf. Keep both jambs collidable.
    # The latch is a passive lock released by the observed handle motion.
    element(eq, "joint", name="latch", joint1="hinge", solref=[0.003, 1])
    posts = []
    for g in list(world.findall("geom")):
        if g.get("type") != "box":
            continue
        x, y, z = map(float, g.get("pos").split())
        if z < 0.001:
            world.remove(g)
        elif abs(y - (HY + 0.05)) < 0.001:
            g.set("pos", vec([x, y + 0.025, z]))
        if z == 1.05 and g.get("contype") != "0":
            g.set("name", "post_" + str(len(posts)))
            posts.append(g)
        if z == 2.14 and g.get("contype") != "0":
            g.set("name", "lintel")
    assert len(posts) == 2
    for x in np.arange(-1.55, 3.25, 0.25):
        for side in (-1, 1):
            box(
                world,
                [x, LANE + side * 0.315, 0.0005],
                [0.068, 0.005, 0.0005],
                "accent",
            )
    for x in (STOP, END):
        box(world, [x, LANE, 0.0005], [0.008, 0.30, 0.0005], "orange")
    if layout is not None:
        layout.place(world, dog, key)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mj.MjData(m)
    reset(m, d)
    if m.opt.timestep != 0.001 or m.nu != 24 or m.joint("hinge").qposadr[0] != m.nq - 2:
        raise ValueError("协同场景需要原始 B2-W 组合和 1 ms 步长")
    return m, d


def aim(x, y, z, pitch=0):
    # Planar PiPER-L inverse kinematics in the shoulder frame, from URDF axes.
    # J4 stays straight, J6 makes the fingers close vertically.
    a = math.radians(pitch)
    r = math.hypot(x, y) - 0.2335 * math.cos(a)
    h = z - 0.2335 * math.sin(a)
    l1 = 0.33823
    l2 = math.hypot(0.32075, 0.02301)
    c = (r * r + h * h - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    if not -1 <= c <= 1:
        raise ValueError(f"目标超出臂展 {x:.3f}, {y:.3f}, {z:.3f}")
    bend = math.acos(c)
    upper = math.atan2(h, r) + math.atan2(l2 * math.sin(bend), l1 + l2 * c)
    j2 = math.radians(172.22) - upper
    j3 = math.radians(5) + math.atan2(0.02301, 0.32075) - j2 - (upper - bend)
    return np.array(
        [math.atan2(y, x), j2, j3, 0.0, math.radians(5) - j2 - j3 - a, -math.pi / 2]
    )


def wrist_target(point, wrist):
    # Given J4..J6, solve the planar arm with the tool's out-of-plane
    # component removed. This stays continuous when J5 passes through zero.
    x, y, z = point
    j4, j5, j6 = wrist
    sx = 0.32075 + 0.2335 * math.cos(j5)
    sy = 0.2335 * math.sin(j5) * math.sin(j4)
    sz = 0.02301 - 0.2335 * math.sin(j5) * math.cos(j4)
    r = math.sqrt(x * x + y * y - sy * sy)
    j1 = math.atan2(y, x) - math.atan2(sy, r)
    l1, l2 = 0.33823, math.hypot(sx, sz)
    bend = math.acos((r * r + z * z - l1 * l1 - l2 * l2) / (2 * l1 * l2))
    upper = math.atan2(z, r) + math.atan2(l2 * math.sin(bend), l1 + l2 * math.cos(bend))
    j2 = math.radians(172.22) - upper
    j3 = math.radians(5) + math.atan2(sz, sx) - j2 - (upper - bend)
    return np.array([j1, j2, j3, j4, j5, j6])


def edge_wrist(u, point):
    # A monotone quintic with a flatter middle than cubic smoothstep.
    # Spread the wrist roll across 805 ms, reducing overlap
    # with the shoulder's lateral sweep. Endpoints have zero velocity.
    v = min(1.0, max(0.0, (u - 0.025) / 0.805))
    progress = smooth(v) + 4.45 * (v * (1 - v)) ** 2 * (1 - 2 * v)
    wrist = (
        np.radians([-79.0, 50.0, -39.0]) + np.radians([-11.0, -83.0, 39.0]) * progress
    )
    # Pitch clear of the panel while catching it. Then roll and pitch
    # together to reserve slide travel as the supporting face rotates.
    wrist[1] -= math.radians(2.7) * (
        smooth((u - 0.62) / 0.19) - smooth((u - 1.12) / 1.25)
    )
    if u > 2.5:
        wrist = mix(wrist, aim(*point)[3:], (u - 2.5) / 2.7)
    wrist[1] += math.radians(6.5) * (
        smooth((u - 2.5) / 0.85) - smooth((u - 4.55) / 0.65)
    )
    wrist[0] += math.radians(2) * (smooth((u - 1.48) / 1.0) - smooth((u - 4.58) / 1.0))
    return wrist


def pull_aim(t, point):
    if t < RELEASE:
        return handle_aim(t, point)
    u = t - RELEASE
    wrist = edge_wrist(u, point)
    edge = wrist_target(point, wrist)
    if u >= 0.05:
        return edge
    # The handle IK follows the tool axis. The edge IK prescribes the
    # wrist angles. For a large mismatch, blend the orientations before
    # solving again at the same TCP. A 6..9 mrad J2 setpoint step alone
    # adds 13.8..20.7 N m with the model's 2300 N m/rad position gain.
    grip = handle_aim(RELEASE, point)
    weight = smooth((abs(edge[1] - grip[1]) - 0.006) / 0.003)
    if weight == 0:
        return edge
    wrist += weight * (1 - smooth((u + 0.010) / 0.020)) * (grip[3:] - wrist)
    # Preserve the housing-to-spindle clearance while the fingers open.
    wrist[:2] += np.radians([-0.2, 0.12]) * weight * (1 - smooth(u / 0.05))
    return wrist_target(point, wrist)


def handle_aim(t, point):
    # Gripper tool axis follows the handle. The finger closing axis is
    # perpendicular to both the lever and the tool, including lever return.
    blend = smooth((t - 8.2) / 0.8)
    yaw, pitch, lever = draw_orientation(t)
    yaw = math.atan2(point[1], point[0]) * (1 - blend) + yaw * blend
    a = math.radians(tool_angle(t))
    tool = np.array(
        [
            math.cos(yaw) * math.cos(pitch),
            math.sin(yaw) * math.cos(pitch),
            math.sin(pitch),
        ]
    )
    axis = np.array(
        [math.sin(a) * math.cos(lever), math.cos(a) * math.cos(lever), -math.sin(lever)]
    )
    closing = np.cross(axis, tool)
    closing /= np.linalg.norm(closing)
    wx, wy, wz = point - 0.2335 * tool
    q = aim(math.hypot(wx, wy) + 0.2335, 0, wz)
    q[0] = math.atan2(wy, wx)
    c, s = math.cos(q[0]), math.sin(q[0])
    f, g = math.cos(q[4]), math.sin(q[4])
    wrist = np.array([[g * c, g * s, -f], [-s, c, 0], [f * c, f * s, g]])
    direction = wrist @ tool
    q[3] = math.atan2(direction[1], direction[0])
    q[4] = math.atan2(math.hypot(*direction[:2]), direction[2])
    roll = math.atan2(wrist[2] @ closing, -wrist[2] @ np.cross(closing, tool))
    q[5] = math.radians(-121) * (1 - blend) + roll * blend
    return q


class Passage:
    total = TOTAL

    def __init__(self, m, d, layout=None):
        self.layout = layout
        self.wheel = [m.actuator(w + "_wheel").id for w in WHEELS]
        self.vel = [m.joint(w + "_wheel_joint").dofadr[0] for w in WHEELS]
        self.arm = [m.actuator("servo_joint" + str(i)).id for i in range(1, 7)]
        self.finger = [m.actuator("servo_gripper_joint" + str(i)).id for i in (1, 2)]
        self.j1_dof = m.jnt_dofadr[m.actuator_trnid[self.arm[0], 0]]
        self.peak_j1_rad_s = 0.0
        self.peak_j2_Nm = 0.0
        self.lower, self.upper = m.actuator_ctrlrange[self.arm].T
        self.ready = d.ctrl[self.arm].copy()
        self.q = self.ready
        self.stage = "驶向操作位"
        self.count = 0
        leg = m.actuator_trnid[:12, 0]
        self.legq = m.jnt_qposadr[leg]
        self.legv = m.jnt_dofadr[leg]
        self.stand = d.qpos[self.legq].copy()
        # Support the stationary weight with an equal share of the normal force.
        jac = np.zeros((3, m.nv))
        self.support = d.qfrc_bias[self.legv].copy()
        base = m.body("base_link").id
        weight = -m.opt.gravity[2] * m.body_subtreemass[base]
        for wheel in WHEELS:
            body = m.body(wheel + "_wheel_link").id
            center = d.geom(wheel + "_tyre").xpos
            mj.mj_jac(m, d, jac, None, center, body)
            self.support -= jac[2, self.legv] * weight / 4
        self.lock = m.equality("latch").id
        self.tyres = {m.geom(w + "_tyre").id for w in WHEELS}
        self.fingers = {m.geom("gripper_link" + str(i) + "_surface").id for i in (1, 2)}
        self.grip = m.geom("grip").id
        self.panel = m.geom("panel").id
        self.floor = m.geom("ground").id
        self.robot = np.where(m.body_rootid[m.geom_bodyid] == base)[0]
        self.door_peak = self.handle_peak = self.both = self.hold = 0.0
        self.x = START
        self.speed = 0.0
        self.failure = ""
        self.success = False
        self.unlocked = False
        self.touching = False
        self.grasped = False
        self.supported = 4
        self.cleared = False
        self.release_x = None
        self.lost_grasp = 0
        self.rounded = False
        self.received = False
        self.off_panel_ms = 0
        self.no_floor = 0
        self.min_transfer = 180.0
        self.wheel_sign = np.array([1.0, -1.0, 1.0, -1.0])

    @property
    def done(self):
        return self.success or bool(self.failure)

    def pose(self, d):
        r = d.body("base_link").xmat
        yaw = math.atan2(r[3], r[0])
        if self.layout is None:
            return d.qpos[0], d.qpos[1], yaw
        return self.layout.local(*d.qpos[:2], yaw)

    def rear(self, m, d):
        # Conservative world X bound, including visual meshes and leg links.
        g = self.robot
        mat = d.geom_xmat[g, :3]
        x = d.geom_xpos[g, 0]
        if self.layout is not None:
            a = self.layout
            mat = mat * a.c + d.geom_xmat[g, 3:6] * a.s
            x = HX + (x - a.dx) * a.c + (d.geom_xpos[g, 1] - a.dy) * a.s
        bounds = m.geom_aabb[g]
        return float(
            np.min(x + np.sum(mat * bounds[:, :3] - abs(mat) * bounds[:, 3:], axis=1))
        )

    def check_due(self, period, origin=0):
        return (self.count - origin) % period == 0

    def monitor(self, m, d):
        if PULL:
            self.peak_j2_Nm = max(
                self.peak_j2_Nm, abs(float(d.actuator_force[self.arm[1]]))
            )
            self.peak_j1_rad_s = max(
                self.peak_j1_rad_s, abs(float(d.qvel[self.j1_dof]))
            )
        elapsed = self.count * m.opt.timestep
        x, y, _ = self.pose(d)
        ground = set()
        grip = set()
        push = False
        for a, b in d.contact.geom:
            if a == self.floor and b in self.tyres:
                ground.add(b)
            elif b == self.floor and a in self.tyres:
                ground.add(a)
            elif a in self.fingers and b in self.fingers:
                continue
            elif a in self.fingers or b in self.fingers:
                f, other = (a, b) if a in self.fingers else (b, a)
                if other == self.grip and 6.35 < elapsed < (GRIP_END if PULL else 10.7):
                    grip.add(f)
                elif (
                    other == self.panel
                    and (PANEL_START if PULL else 11.35) < elapsed < RETRACT
                ):
                    push = True
                else:
                    self.failure = "夹爪意外接触"
            else:
                self.failure = "机身、机械臂或门框意外接触"
        self.supported = len(ground)
        self.no_floor = self.no_floor + 1 if len(ground) < 4 else 0
        self.grasped = len(grip) == 2
        self.touching = push
        if PULL and 7 <= elapsed <= RELEASE:
            self.lost_grasp = 0 if self.grasped else self.lost_grasp + 1
            if self.lost_grasp > 20:
                self.failure = (
                    "下压时丢失双指夹持" if elapsed < 8.2 else "后拉中丢失双指夹持"
                )
        if self.grasped:
            self.both += m.opt.timestep
        angle, handle = np.degrees(d.qpos[-2:])
        self.door_peak = max(self.door_peak, angle)
        self.handle_peak = max(self.handle_peak, handle)
        if handle >= 25 and not self.unlocked:
            d.eq_active[self.lock] = False
            self.unlocked = True
        if self.unlocked and angle < 0.25 and self.door_peak > 3 and handle < 2:
            d.eq_active[self.lock] = True
        start, end = (RELEASE, TRANSFER_END) if PULL else (10.1, 12.5)
        if start < elapsed < end:
            self.min_transfer = min(self.min_transfer, angle)
        if PULL and 18.5 <= elapsed <= 21.65:
            self.off_panel_ms = 0 if push else self.off_panel_ms + 1
            if self.off_panel_ms > 350:
                self.failure = "撑门接触中断"
        if angle > 85 and push:
            self.hold += m.opt.timestep
            self.release_x = float(x)
        if PULL and push:
            inward = d.body("door").xmat.reshape(3, 3)[:, 0]
            if (
                not self.rounded
                or inward @ (d.site("tcp").xpos - d.body("door").xpos) <= 0
            ):
                self.failure = "未绕边或未从门扇反面接门"
            else:
                self.received = True
        if self.failure or not self.check_due(5):
            return
        if not np.isfinite(d.qpos).all() or any(w.number for w in d.warning):
            self.failure = "仿真求解异常"
        elif abs(x - self.x) > 0.035 or abs(y - LANE) > 0.025:
            self.failure = "底盘偏离路径"
        elif self.no_floor > 40 or d.body("base_link").xmat[8] < 0.99:
            self.failure = "轮地支撑或机身姿态异常"
        elif elapsed > 7.05 and self.both < 0.12:
            self.failure = "未确认双指夹持"
        elif elapsed > 8.19 and not self.unlocked:
            self.failure = "把手下压不足"
        elif PULL:
            self.pull_guard(elapsed, angle, d)
        elif elapsed > 9.25 and self.door_peak < 5:
            self.failure = "未能推开门缝"
        elif 10.1 < elapsed < 22 and d.eq_active[self.lock]:
            self.failure = "换位时门重新锁止"
        elif 12.1 < elapsed < 21.1 and angle + 2.5 < 2.4 + 90.6 * smooth(
            (elapsed - 12.1) / 9
        ):
            self.failure = "门扇开度落后，停止前进"
        elif 21.1 <= elapsed < 22.08 and (angle < 88 or self.hold < 0.5):
            self.failure = "撑门条件不足"
        elif 22.08 < elapsed < 22.6 and (
            self.release_x is None or self.release_x < 1.58
        ):
            self.failure = "撤臂前未持续撑门"
        self.cleared = self.rear(m, d) > SWEEP_END
        if self.count >= round(self.total / m.opt.timestep) and not self.failure:
            self.success = bool(
                self.cleared
                and abs(d.qvel[0]) < 0.01
                and abs(x - END) < 0.01
                and angle < 1
                and d.eq_active[self.lock]
                and np.max(
                    abs(
                        d.qpos[m.jnt_qposadr[m.actuator_trnid[self.arm, 0]]]
                        - self.ready
                    )
                )
                < 0.01
            )
            if not self.success:
                self.failure = "终点位置、收臂或回闭未完成"

    def pull_guard(self, t, angle, d):
        if 8.2 < t < 21.65 and d.eq_active[self.lock]:
            self.failure = "拉门期间门重新锁止"
        elif 8.2 < t <= RELEASE and angle < draw_angle(t) - 2:
            self.failure = "拉门受阻，开度落后"
        elif RELEASE <= t < 13.35:
            local = d.body("door").xmat.reshape(3, 3).T @ (
                d.site("tcp").xpos - d.body("door").xpos
            )
            if local[1] < -0.94 and abs(local[0]) < 0.03:
                self.rounded = True
            if angle < 35:
                self.failure = "松爪后门缝不足"
        elif 13.35 <= t < 18.5:
            if not self.rounded or not self.received:
                self.failure = "接门受阻，未绕边或缺少反面接触"
            elif angle < steady_angle_deg(t) - 1:
                self.failure = "接门受阻，开度落后"
        elif 18.5 <= t <= 21.65 and (
            angle < 88 or self.hold < 0.5 or not self.received
        ):
            self.failure = "撑门条件不足"
        elif t >= 21.65 and (
            self.release_x is None or self.release_x < 0.35 or self.off_panel_ms > 80
        ):
            self.failure = "撤臂前未持续撑门"

    def shoulder_target(self, d, point):
        R = d.body("base_link").xmat.reshape(3, 3)
        return R.T @ (point - d.body("arm_link2").xpos)

    def command(self, m, d, t, sample=None):
        # The ROS adapter supplies a jointly timed base, TCP and gripper sample.
        x, speed, point, gap, self.stage = reference(t) if sample is None else sample
        self.x = x
        self.speed = speed
        if point is not None and self.layout is not None:
            point = self.layout.world(*point)
        self.pos = point
        if point is None:
            q = self.ready
        elif PULL and 8.2 <= t < 18.5:
            q = pull_aim(t, self.shoulder_target(d, point))
            self.q = q
        elif t < RETRACT:
            q = aim(*self.shoulder_target(d, point))
            q[5] -= math.radians(31) * (
                smooth((t - 7) / 1.1) - smooth((t - 9.25) / 0.7)
            )
            if t < 5.4:
                q = mix(self.ready, q, (t - 3.8) / 1.6)
            self.q = q
        else:
            q = mix(self.q, self.ready, (t - RETRACT) / 1.45)
        if np.any((q < self.lower) | (q > self.upper)):
            raise ValueError((round(t, 3), np.degrees(q)))
        d.ctrl[self.arm] = q
        d.ctrl[self.finger] = [gap / 2000, -gap / 2000]

    def step(self, m, d, sample=None):
        if self.done:
            return self.stage
        if self.count % 5 == 0:
            try:
                self.command(m, d, self.count * 0.001, sample)
            except ValueError as exc:
                print("协同逆解失败", exc)
                self.failure = "机械臂目标超出范围"
                return self.stage
        x, y, yaw = self.pose(d)
        v = self.speed + 10 * (self.x - x)
        diff = 2.4 * yaw + 0.8 * (y - LANE)
        self.drive(m, d, v, diff)
        self.count += 1
        self.monitor(m, d)
        return self.stage

    def drive(self, m, d, v, diff):
        cmd = (v + self.wheel_sign * diff) / 0.113
        d.ctrl[self.wheel] = 9 * (cmd - d.qvel[self.vel]) + 0.2 * cmd
        d.ctrl[:12] = (
            self.support
            + 4800 * (self.stand - d.qpos[self.legq])
            - 75 * d.qvel[self.legv]
        )
        mj.mj_step(m, d)
