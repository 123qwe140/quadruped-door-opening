"""Device catalogue, immutable assembly selection and per-combination storage."""

import hashlib
import json
import math
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from door_reference import PULL

ROOT = Path(__file__).resolve().parent
CAT = json.loads((ROOT / "devices.json").read_text())
SETTINGS = json.loads((ROOT / "settings.json").read_text())
RECORDS = ROOT.parent / "示教记录"
if PULL:
    RECORDS /= "拉门"
LAST = RECORDS / "上次设备.json"
BOUNDS = ((-180, 110), (-50, 50), (100, 240), (-180, 180))


@dataclass(frozen=True)
class Rig:
    dog: str = "b2w"
    arm: str = "piper_l"
    tool: str = "agx"
    mount: tuple = (85, 0, 120, 0)

    def __post_init__(self):
        for k in CAT:
            if getattr(self, k) not in CAT[k]:
                raise ValueError("未知设备")
        if len(self.mount) != 4 or not all(
            math.isfinite(x) and lo <= x <= hi
            for x, (lo, hi) in zip(self.mount, BOUNDS)
        ):
            raise ValueError("安装参数超出本平台范围")

    def info(self, k):
        return CAT[k][getattr(self, k)]

    @property
    def display(self):
        return "   /   ".join(self.info(k)["name"] for k in CAT)

    @property
    def signature(self):
        payload = {
            "rig": asdict(self),
            "modules": [self.info(k) for k in CAT],
            "settings": SETTINGS,
        }
        if PULL:
            payload["bench"] = "pull-fixed-v1"
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[
            :12
        ]

    @property
    def legacy(self):
        return (
            self == Rig()
            and SETTINGS["mount_xyz_m"] == [0.085, 0, 0.12]
            and SETTINGS["stance_thigh_rad"] == 0.93
        )

    @property
    def library(self):
        if self.legacy:
            return RECORDS / "点位与轨迹.json"
        return RECORDS / f"{self.dog}_{self.arm}_{self.tool}_{self.signature}.json"

    def cycle(self, k, delta):
        keys = list(CAT[k])
        return replace(
            self, **{k: keys[(keys.index(getattr(self, k)) + delta) % len(keys)]}
        )

    def remember(self, path=LAST):
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
            json.dump(asdict(self), f, indent=2)
        Path(f.name).replace(path)

    @classmethod
    def restore(cls, path=LAST):
        try:
            data = json.loads(path.read_text())
            data["mount"] = tuple(data["mount"])
            return cls(**data)
        except (OSError, KeyError, ValueError, TypeError):
            return DEFAULT


DEFAULT = Rig(mount=tuple(round(x * 1000) for x in SETTINGS["mount_xyz_m"]) + (0,))
