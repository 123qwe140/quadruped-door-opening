"""50 Hz simulated camera transport. Times are simulation times."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import math

import numpy as np

from vision import Observation, extrinsics, locate_at


@dataclass(frozen=True)
class Profile:
    sigma_mm: float = 3.0
    sigma_deg: float = 0.25
    delay_ms: int = 60
    jitter_ms: int = 20
    loss: float = 0.10
    seed: int = 42
    blackout: bool = False

    def __post_init__(self):
        if not (
            0 <= self.sigma_mm <= 100
            and 0 <= self.sigma_deg <= 20
            and 0 <= self.loss <= 1
            and type(self.seed) is int
            and self.seed >= 0
            and all(
                type(x) is int and x % 20 == 0 for x in (self.delay_ms, self.jitter_ms)
            )
            and 0 <= self.jitter_ms <= self.delay_ms <= 1000
        ):
            raise ValueError("视觉参数无效")


MIXED = Profile()
OUTAGE = Profile(blackout=True)


class Channel:
    def __init__(self, profile):
        self.profile = profile
        self.rng = np.random.default_rng(profile.seed)
        self.queue = []
        self.samples = deque(maxlen=20)
        self.sent = self.dropped = self.accepted = self.late = 0
        self.arrival = self.capture = -1.0
        self.start = None
        self.latest = None
        self.visible = False
        self.fresh = False
        self.age_ms = None
        self.max_age_ms = 0
        self.last_packet = None
        self.cut = False

    def enqueue(self, d, source):
        p = self.profile
        # Draw every value even for losses and zero amplitudes for paired runs.
        loss = self.rng.random()
        jitter = int(self.rng.integers(-1, 2))
        noise = self.rng.standard_normal(4)
        self.sent += 1
        if self.cut or loss < p.loss:
            self.dropped += 1
            return
        frame = source(d)
        origin, R = extrinsics(d)
        delay = p.delay_ms + jitter * p.jitter_ms
        self.queue.append(
            (
                d.time + delay * 0.001,
                d.time,
                origin.copy(),
                R.copy(),
                deepcopy(frame),
                noise,
            )
        )

    def poll(self, d, source):
        """Use only delivered packets with the optical pose at their exposure."""
        if self.start is None:
            self.start = d.time
        self.enqueue(d, source)
        self.fresh = False
        pending = []
        for due, t, origin, R, frame, noise in self.queue:
            if due > d.time + 1e-9:
                pending.append((due, t, origin, R, frame, noise))
                continue
            if t <= self.capture:
                self.late += 1
                continue
            if d.time - t > 0.100000001:
                raise ValueError("传输超时，请复位")
            self.capture = t
            self.arrival = d.time
            self.fresh = True
            if frame is None:
                if self.visible:
                    raise ValueError("视觉丢失，请复位")
                continue
            if (
                not isinstance(frame, Observation)
                or frame.stamp != t
                or np.shape(frame.point) != (3,)
                or np.shape(frame.outward) != (3,)
            ):
                raise ValueError("视觉帧格式或曝光时刻异常")
            p = self.profile
            theta = math.radians(noise[3] * p.sigma_deg)
            c, s = math.cos(theta), math.sin(theta)
            rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            frame = Observation(
                frame.stamp,
                frame.point + noise[:3] * p.sigma_mm * 0.001,
                rotation @ frame.outward,
            )
            point, n = locate_at(t, origin, R, frame)
            if self.latest is not None:
                prev, normal = self.latest
                if (
                    np.linalg.norm(point - prev) > 0.035
                    or np.linalg.norm(n - normal) > 0.07
                ):
                    raise ValueError("视觉跳变")
            self.samples.append((t, point, n))
            self.last_packet = (frame, point, n)
            self.latest = self.average(self.samples)
            self.visible = True
            self.accepted += 1
        self.queue = pending
        self.age_ms = round(
            1000 * (d.time - (self.capture if self.capture >= 0 else self.start))
        )
        self.max_age_ms = max(self.max_age_ms, self.age_ms)
        if self.age_ms >= 160:
            raise ValueError("视觉断流，请复位")
        return self.latest

    @staticmethod
    def average(samples):
        point = np.mean([v[1] for v in samples], axis=0)
        n = np.mean([v[2] for v in samples], axis=0)
        return point, n / np.linalg.norm(n)

    def parked(self, since):
        # No observations from the preceding approach may authorize a grasp.
        frames = [v for v in self.samples if v[0] >= since]
        if not self.fresh or len(frames) < 12:
            return None
        return self.average(frames)


NOISE = Profile(delay_ms=0, jitter_ms=0, loss=0)
DELAY = Profile(sigma_mm=0, sigma_deg=0, loss=0)
LOSS = Profile(sigma_mm=0, sigma_deg=0, delay_ms=0, jitter_ms=0)
PROFILES = {
    "混合": MIXED,
    "理想": None,
    "噪声": NOISE,
    "延迟": DELAY,
    "丢帧": LOSS,
    "断流": OUTAGE,
}
