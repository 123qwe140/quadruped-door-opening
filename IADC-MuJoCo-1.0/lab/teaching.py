"""Local MuJoCo teach pendant. No SDK formats or hardware transport."""

import copy
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from equipment import DEFAULT, PULL

LIBRARY = DEFAULT.library
FORMAT = "dongli.mujoco.piper_l.teaching.v1"


@contextmanager
def library_lock(path):
    """Serialize the compare-and-replace operation on a stable sidecar file."""
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            # Lock byte zero even on an empty file. Never lock at append offset.
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
            yield


class Teaching:
    def __init__(self, panel, path=LIBRARY):
        self.panel = panel
        self.path = Path(path)
        self.data = {"format": FORMAT, "points": {}, "tracks": {}, "draft": []}
        self.data["equipment"] = self.identity()
        self.raw = None
        self.message = "调好姿态后，按 P 保存并加入轨迹"
        self.editing = False
        self.queue = []
        self.cursor = 0
        self.point = 0
        self.track = 0
        self.invalid = False
        try:
            if self.path.exists():
                self.raw = self.path.read_bytes()
                data = json.loads(self.raw)
                self.validate(data)
                self.data = data
                self.message = f"已恢复草稿 · {len(self.draft)} 个点位"
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            OverflowError,
        ) as exc:
            print("点位库无法读取，保留原件", exc)
            self.message = "点位库读取失败，已保护原文件"
            self.invalid = True
        self.cursor = max(len(self.draft) - 1, 0)
        self.point = max(len(self.points) - 1, 0)
        self.track = max(len(self.tracks) - 1, 0)

    @property
    def points(self):
        return self.data["points"]

    @property
    def tracks(self):
        return self.data["tracks"]

    @property
    def draft(self):
        return self.data["draft"]

    @property
    def playing(self):
        return bool(self.queue)

    def identity(self):
        rig = self.panel.rig
        return {
            "dog": rig.dog,
            "arm": rig.arm,
            "tool": rig.tool,
            "mount_mm_deg": list(rig.mount),
            "key": rig.signature,
        }

    def pose(self, item):
        angles = item["angles_deg"]
        if not isinstance(angles, list) or not all(
            type(x) in (int, float) for x in [*angles, item["gap_mm"]]
        ):
            raise ValueError("点位格式无效")
        v = np.array([*angles, item["gap_mm"]], float)
        if (
            v.shape != (self.panel.dof + 1,)
            or not np.isfinite(v).all()
            or np.any(abs(v - np.clip(v, *self.panel.limits.T)) > 1e-5)
        ):
            raise ValueError("姿态超出仿真范围")
        return v

    def validate(self, data):
        if "equipment" not in data:
            if PULL or not self.panel.rig.legacy:
                raise ValueError("旧版点位只能用于原始组合")
            data["equipment"] = self.identity()
        if data["equipment"] != self.identity():
            raise ValueError("设备组合不匹配")
        if data["format"] != FORMAT:
            raise ValueError("点位格式不符")
        for prefix, key in [("P", "points"), ("T", "tracks")]:
            if not isinstance(data[key], dict) or any(
                name != f"{prefix}{i:03}" for i, name in enumerate(data[key], 1)
            ):
                raise ValueError("编号不连续")
        for item in data["points"].values():
            self.pose(item)
        for seq in [data["draft"], *data["tracks"].values()]:
            if not isinstance(seq, list):
                raise TypeError("轨迹格式不符")
            for item in seq:
                if item["point"] not in data["points"] or not 0 <= item["hold_s"] <= 30:
                    raise ValueError("轨迹点无效")

    def write(self, new):
        if self.invalid:
            raise ValueError("请先检查原始点位库")
        self.validate(new)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        buf = (
            json.dumps(new, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        ).encode()
        with library_lock(self.path.with_suffix(".lock")):
            if (self.path.read_bytes() if self.path.exists() else None) != self.raw:
                raise ValueError("另一窗口已修改点位库，请重开")
            with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as tmp:
                name = Path(tmp.name)
                tmp.write(buf)
                tmp.flush()
                os.fsync(tmp.fileno())
            try:
                os.replace(name, self.path)
            finally:
                name.unlink(missing_ok=True)
        self.raw = buf
        self.data = new

    def edit(self, cmd, d):
        if self.playing:
            return
        if cmd == "tab":
            self.editing = not self.editing
            self.panel.dragging = False
            return
        if cmd.startswith("row:"):
            self.cursor = int(cmd.split(":")[1])
            self.point = list(self.points).index(self.draft[self.cursor]["point"])
            return
        for tag, values in [("point", self.points), ("track", self.tracks)]:
            if cmd in (tag + "+", tag + "-"):
                if values:
                    setattr(
                        self,
                        tag,
                        (getattr(self, tag) + (1 if cmd[-1] == "+" else -1))
                        % len(values),
                    )
                return
        try:
            new = copy.deepcopy(self.data)
            pts, seq, tracks = new["points"], new["draft"], new["tracks"]
            i = self.cursor

            def archive():
                name = f"T{len(tracks) + 1:03}"
                tracks[name] = copy.deepcopy(seq)
                return name

            if cmd in ("record", "append"):
                if cmd == "record":
                    v = self.panel.actual(d)
                    key = f"P{len(pts) + 1:03}"
                    # Ignore only sub-micron roundoff at the zero-width stop.
                    if np.max(abs(v - np.clip(v, *self.panel.limits.T))) > 1e-4:
                        raise ValueError("反馈超出模型限位，请先调整")
                    v = np.clip(v, *self.panel.limits.T).round(6)
                    pts[key] = {
                        "angles_deg": v[:-1].tolist(),
                        "gap_mm": float(v[-1]),
                        "tcp_world_m": d.site("tcp").xpos.round(8).tolist(),
                        "tcp_world_rotation": d.site("tcp").xmat.round(8).tolist(),
                    }
                else:
                    if not pts:
                        raise ValueError("请先保存点位")
                    key = list(pts)[self.point]
                seq.append({"point": key, "hold_s": 0.5})
                i = len(seq) - 1
                msg = (
                    ("已保存并追加 " if cmd == "record" else "已追加 ")
                    + key
                    + f"  ·  共 {len(seq)} 步"
                )
            elif cmd == "save":
                if not seq:
                    raise ValueError("请先加入点位")
                msg = f"已保存轨迹 {archive()}  ·  {len(seq)} 步"
            elif cmd in ("new", "load"):
                if cmd == "load" and not tracks:
                    raise ValueError("暂无已保存轨迹")
                source = list(tracks)[self.track] if cmd == "load" else None
                prefix = ""
                if seq and seq not in tracks.values():
                    prefix = f"草稿存为 {archive()}，"
                new["draft"] = copy.deepcopy(tracks[source]) if source else []
                msg = prefix + (f"已载入 {source}" if source else "已新建空轨迹")
                i = 0
            elif not seq:
                raise ValueError("请先加入点位")
            elif cmd == "remove":
                seq.pop(i)
                i = max(0, min(i, len(seq) - 1))
                msg = "已移出这一步，点位库仍保留"
            elif cmd in ("up", "down"):
                j = i + (-1 if cmd == "up" else 1)
                if not 0 <= j < len(seq):
                    return
                seq[i], seq[j] = seq[j], seq[i]
                i = j
                msg = "已调整顺序"
            elif cmd in ("longer", "shorter"):
                seq[i]["hold_s"] = max(
                    0, min(30, seq[i]["hold_s"] + (0.5 if cmd == "longer" else -0.5))
                )
                msg = "已调整到位后停留时间"
            else:
                return
            self.write(new)
            self.message = msg
            self.cursor = i
            if cmd == "record":
                self.point = len(self.points) - 1
            if cmd == "save":
                self.track = len(self.tracks) - 1
        except (ValueError, OSError) as exc:
            self.message = (
                str(exc)
                if isinstance(exc, ValueError)
                else "写入失败，请检查目录权限和空间"
            )

    def start(self, d, single=False):
        if not self.draft and not single:
            self.message = "请先保存或追加点位"
            return
        if single and not self.points:
            self.message = "暂无已保存点位"
            return
        self.queue = (
            [{"point": list(self.points)[self.point], "hold_s": 0.2}]
            if single
            else copy.deepcopy(self.draft)
        )
        self.single = single
        self.index = 0
        self.panel.hold(d)
        self.panel.command[:] = self.panel.target
        self.begin(d)

    def begin(self, d):
        item = self.queue[self.index]
        if not self.single:
            self.cursor = self.index
        self.start_pose = self.panel.goal.copy()
        self.end_pose = self.pose(self.points[item["point"]])
        # Cubic ease-in/out has peak slope 1.5. Segment duration bounds all seven speeds.
        self.duration = max(
            0.35,
            1.5
            * float(
                np.max(
                    abs(self.end_pose - self.start_pose)
                    / np.array([30] * self.panel.dof + [50])
                )
            ),
        )
        self.since = d.time
        self.stable = None
        self.message = (
            f"正在前往 {item['point']}   ·   {self.index + 1} / {len(self.queue)}"
        )

    def stop(self, d, msg="已停止，保持当前姿态"):
        self.queue = []
        self.panel.hold(d)
        self.panel.command[:] = self.panel.target
        self.message = msg

    def tick(self, d):
        elapsed = d.time - self.since
        item = self.queue[self.index]
        if elapsed < self.duration:
            t = elapsed / self.duration
            goal = self.start_pose + (self.end_pose - self.start_pose) * (
                t * t * (3 - 2 * t)
            )
            for i, x in enumerate(goal):
                self.panel.set(i, x)
            return
        if self.stable is None:
            for i, x in enumerate(self.end_pose):
                self.panel.set(i, x)
        err = abs(self.panel.actual(d) - self.end_pose)
        if err[:-1].max() <= 0.2 and err[-1] <= 0.5:
            if self.stable is None:
                self.stable = d.time
                self.message = (
                    f"已到 {item['point']}   ·   停留 {item['hold_s']:.1f} 秒"
                )
            if d.time - self.stable >= item["hold_s"] + 0.06:
                self.index += 1
                if self.index == len(self.queue):
                    self.queue = []
                    self.message = (
                        "已到达所选点位" if self.single else "回放完成，保持末点"
                    )
                else:
                    self.begin(d)
        else:
            self.stable = None
        if (
            self.playing
            and elapsed > self.duration + item["hold_s"] + 3
            and self.queue[self.index] is item
        ):
            self.stop(d, f"{item['point']} 未到位，已停止回放")
