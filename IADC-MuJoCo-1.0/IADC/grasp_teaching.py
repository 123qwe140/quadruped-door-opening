"""Parked simulation only. Keep the measured aperture and the servo request distinct."""

import numpy as np
from teaching import Teaching


class GraspTeaching(Teaching):
    def __init__(self, panel, lab, folder):
        self.lab = lab
        super().__init__(panel, folder / "抓取点位与轨迹.json")

    def identity(self):
        return dict(super().identity(), task="parked-grasp-v1")

    def write(self, new):
        if len(new["points"]) > len(self.points):
            point = new["points"][next(reversed(new["points"]))]
            point["park_xyz_quat"] = self.lab.park_pose.tolist()
            if self.lab.touches:
                if not self.confirmed():
                    raise ValueError("双指尚未稳定接触把手")
                point["grip_command_mm"] = float(self.panel.goal[-1])
        super().write(new)

    def validate(self, data):
        super().validate(data)
        for item in data["points"].values():
            pose = item["park_xyz_quat"]
            if (
                not isinstance(pose, list)
                or len(pose) != 7
                or any(
                    type(v) not in (int, float) or not np.isfinite(float(v))
                    for v in pose
                )
            ):
                raise ValueError("停靠记录无效")
            if "grip_command_mm" in item:
                g = item["grip_command_mm"]
                if type(g) not in (int, float) or not 0 <= g <= min(
                    self.panel.limits[-1, 1], item["gap_mm"] + 0.5
                ):
                    raise ValueError("夹持指令无效")

    def confirmed(self):
        l = self.lab
        fingers = l.m.jnt_dofadr[self.panel.axes[-2:]]
        return (
            l.mode == "parked"
            and l.both >= 200
            and l.touches == l.p.fingers
            and np.max(abs(l.d.qvel[fingers])) < 0.001
        )

    def begin(self, d):
        super().begin(d)
        point = self.points[self.queue[self.index]["point"]]
        self.close = point.get("grip_command_mm")
        self.feedback_gap = point["gap_mm"]
        if self.close is not None:
            self.end_pose[-1] = self.close
            self.duration = max(
                self.duration, 1.5 * abs(self.close - self.start_pose[-1]) / 50.0
            )

    def tick(self, d):
        elapsed = d.time - self.since
        if self.close is None or elapsed < self.duration:
            return super().tick(d)
        item = self.queue[self.index]
        for i, x in enumerate(self.end_pose):
            self.panel.set(i, x)
        feedback = self.panel.actual(d)
        ok = (
            self.confirmed()
            and abs(feedback[-1] - self.feedback_gap) <= 0.5
            and max(abs(feedback[:-1] - self.end_pose[:-1])) <= 0.2
            and np.max(abs(self.panel.command - self.panel.target)) < 1e-6
        )
        if not ok:
            self.stable = None
            self.message = "等待双指稳定接触"
        elif self.stable is None:
            self.stable = d.time
            self.message = "双指接触把手，保持中"
        elif d.time - self.stable >= item["hold_s"] + 0.06:
            self.index += 1
            if self.index == len(self.queue):
                self.queue = []
                self.message = "回放完成，双指稳定接触把手"
            else:
                self.begin(d)
            return
        if elapsed > self.duration + item["hold_s"] + 3:
            self.stop(d, "夹持未通过复核，已停止回放")
