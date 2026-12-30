import math
import numpy as np


def legs(phase, side, yaw):
    out = []
    # FR, FL, RR, RL actuator order. Phase spans one diagonal gait cycle.
    for i in range(4):
        k = -1 if i % 2 == 0 else 1
        v = side + (0.3285 if i < 2 else -0.3285) * yaw
        t = (phase + (0.5 if i in (1, 2) else 0)) % 1
        # Stance fraction .6
        a = 0.6
        # Nominal B2-W lateral lever arm, tire height and two 350 mm links.
        hip = 0.16546 * k
        if t < a:
            y = hip + v * (a / 2 - t)
            z = 0.41848
        else:
            u = (t - a) / (1 - a)
            y = hip + v * (a / 2 - t + u * u * (3 - 2 * u))
            z = 0.41848 - 0.023 * math.sin(math.pi * u) ** 2
        h = math.sqrt(y * y + z * z - hip * hip)
        q = math.atan2(y, z) - math.atan2(hip, h)
        b = math.acos(h / 0.7)
        out.extend((q, b, -2 * b))
    return np.array(out)


class Steps:
    """Drive the existing 12 leg motors and wheel drives. No external wrenches."""

    def __init__(self, p):
        self.neutral = p.stand.copy()
        self.tick = 0
        self.v = self.w = self.lift = 0.0
        self.command(0.0, 0.0)

    def command(self, v, w):
        self.desired = (v, w, min(1, max(abs(w) / 0.066, abs(v) / 0.018)))

    def advance(self, p, compensate):
        # 1 ms actuator loop. Smooth step amplitude as well as commanded speeds.
        v, w, h = self.desired
        self.v += 0.009 * (v - self.v)
        self.w += 0.009 * (w - self.w)
        self.lift += 0.009 * (h - self.lift)
        if self.lift < 0.001 and h == 0:
            p.stand = self.neutral
            return 0.0, 0.0
        self.tick += 1
        scale = 0.44 / max(0.5, self.lift)
        q = legs((self.tick % 440) / 440, self.v * scale, self.w * scale)
        p.stand = self.neutral + self.lift * (q - self.neutral)
        return (0.012 + compensate) * self.lift, -self.w * 0.237
