"""IADC • local, offline MuJoCo scene. +X from the light floor into the lab."""

import json, math, os, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import mujoco as mj

HERE = Path(__file__).resolve().parent
LAB = HERE.parent / "lab"
sys.path.insert(0, str(LAB))
os.environ["DOOR_MODE"] = "push"
from build import assemble, element as add, vec, reset
from passage import WHEELS, HEIGHT

OBS = np.deg2rad([0, 50, -92, 0, 47, -90])
BOUNDS = dict(
    handle_height_m=(0.78, 1.35),
    leaf_width_m=(0.76, 1.18),
    leaf_height_m=(2.0, 2.65),
    leaf_thickness_m=(0.03, 0.07),
    lock_backset_m=(0.04, 0.12),
    lever_length_m=(0.09, 0.17),
    lever_radius_m=(0.006, 0.018),
    lever_offset_m=(0.04, 0.09),
    other_leaf_open_deg=(0, 100),
    start_distance_m=(0.95, 2.65),
    start_lateral_m=(-0.54, 0.46),
    start_yaw_deg=(-180, 180),
)


def read_config():
    return json.loads((HERE / "dimensions.json").read_text())


def validate(c):
    if not isinstance(c, dict) or c.keys() != BOUNDS.keys():
        raise ValueError("请核对 dimensions.json 字段")
    for k, (lo, hi) in BOUNDS.items():
        if type(c[k]) not in (float, int) or not lo <= c[k] <= hi:
            raise ValueError(f"{k} 应在 {lo} 到 {hi} 内")
    if c["lock_backset_m"] + c["lever_length_m"] >= c["leaf_width_m"] * 0.32:
        raise ValueError("把手与观察窗位置冲突")


def grip_y(c):
    return 0.004 + c["lock_backset_m"] + c["lever_length_m"] * 0.64


def block(parent, mat, xyz, full, solid=False, **kw):
    if not solid:
        kw.update(contype=0, conaffinity=0, mass=0)
    return add(
        parent, "geom", type="box", pos=xyz, size=np.array(full) / 2, material=mat, **kw
    )


def rod(p, mat, a, b, r, **kw):
    kw.setdefault("contype", 0)
    kw.setdefault("conaffinity", 0)
    kw.setdefault("mass", 0)
    return add(
        p, "geom", type="cylinder", fromto=[*a, *b], size=[r], material=mat, **kw
    )


def palette(root):
    asset = root.find("asset")
    for name, rgb in dict(
        chalk="efece2",
        leaf="e2dfd3",
        edge="ccc9be",
        baseboard="726e68",
        steel="89867c",
        nickel="b4ad9e",
        shadow="494844",
        ice="d4e8ec",
        seal="2c3639",
        safety="13758b",
        signal="b23729",
        red="bd241e",
        ochre="e9b62b",
        label="fdfaf3",
        paper="c79a68",
        tape="ab7640",
        graphite2="34424c",
        sky="9bc1d4",
        hall="bcb9b0",
        resin="888e8c",
        lightbar="fffdf7",
        blue="386487",
    ).items():
        metal = name in ("nickel", "steel")
        add(
            asset,
            "material",
            name=name,
            rgba=[
                *(int(rgb[i : i + 2], 16) / 255 for i in (0, 2, 4)),
                0.19 if name == "ice" else 1,
            ],
            shininess=0.52 if metal else 0.24,
            specular=0.85 if metal else 0.09,
            emission=0.5 if name == "lightbar" else 0,
        )
    for light in list(root.findall("worldbody/light")):
        root.find("worldbody").remove(light)
    for pos, direction, diff, shadow in [
        ([-2, -1, 6], [0.51, 0.25, -1], 0.39, True),
        ([2, 3, 5], [-0.48, -0.36, -1], 0.24, False),
    ]:
        add(
            root.find("worldbody"),
            "light",
            pos=pos,
            dir=direction,
            type="directional",
            castshadow=str(shadow).lower(),
            diffuse=[diff] * 3,
            specular=[0.32] * 3,
        )
    root.find("visual/headlight").attrib.update(
        ambient=".46 .46 .475", diffuse=".28 .28 .28", specular=".18 .18 .18"
    )
    root.find("visual/quality").set("shadowsize", "2048")
    root.find("visual/map").attrib.update(fogstart="3.5", fogend="6", znear=".002")
    root.find("visual/global").attrib.update(fovy="43", azimuth="-28", elevation="-14")
    root.find("statistic").attrib.update(center="-.6 0 1.02", extent="3.4")
    root.find('asset/texture[@type="skybox"]').attrib.update(
        rgb1=".62 .72 .79", rgb2=".76 .8 .81"
    )


def poster(body, x, y, z, width, height, tone, sign):
    # Graphic placeholders only, no site documents or identifying text embedded.
    block(body, tone, [x, y, z], [0.002, width, height])

    def ink(dy, dz, w, h, mat):
        block(
            body,
            mat,
            [x + sign * 0.0014, y + dy * width, z + dz * height],
            [0.0005, width * w, height * h],
        )

    ink(0, -0.04, 0.92, 0.84, "label")
    ink(0.19, 0.414, 0.46, 0.044, "label")
    for i in range(10):
        a = 0.27 - i * 0.07
        ink(
            0.03,
            a,
            0.82 if i % 3 else 0.69,
            0.012 if i % 3 else 0.024,
            "steel" if i % 3 else tone,
        )
    ink(-0.31, 0.41, 0.15, 0.06, "ochre")


def leaf(parent, c, main=True):
    w, h, t = c["leaf_width_m"], c["leaf_height_m"], c["leaf_thickness_m"]
    s = 1 if main else -1
    angle = 0 if main else -math.radians(c["other_leaf_open_deg"])
    body = add(
        parent,
        "body",
        name="door" if main else "side_leaf",
        pos=[0, s * (w + 0.004), 0],
        quat=[math.cos(angle / 2), 0, 0, math.sin(angle / 2)],
    )
    if main:
        add(
            body,
            "joint",
            name="hinge",
            axis=[0, 0, 1],
            range=[0, math.radians(100)],
            stiffness=12,
            damping=16,
            solreflimit=[0.005, 1],
        )
    # Full-size collision rectangle includes the recessed, unbroken glazed panel.
    block(
        body,
        "leaf",
        [0, -s * w / 2, (h + 0.012) / 2],
        [t, w, h - 0.012],
        True,
        name="panel" if main else "side_panel",
        mass=30 if main else 0,
        rgba=[0, 0, 0, 0],
        group=3,
    )
    mid = 0.63 * w
    half = 0.098 * w
    sill = 0.16 * h
    top = 0.813 * h
    for y1, y2, z1, z2 in (
        (0, mid - half, 0.012, h),
        (mid + half, w, 0.012, h),
        (mid - half, mid + half, 0.012, sill),
        (mid - half, mid + half, top, h),
    ):
        block(
            body, "leaf", [0, -s * (y1 + y2) / 2, (z1 + z2) / 2], [t, y2 - y1, z2 - z1]
        )
    block(body, "ice", [0, -s * mid, (sill + top) / 2], [0.006, 2 * half, top - sill])
    for sign in (-1, 1):
        x = sign * (t / 2 + 0.001)
        block(body, "steel", [x, -s * w / 2, 0.16], [0.003, w - 0.002, 0.292])
        for edge in (-1, 1):
            for mat, delta, thick in [
                ("chalk", 0.002, 0.016),
                ("steel", -0.007, 0.003),
            ]:
                block(
                    body,
                    mat,
                    [
                        x + sign * 0.003,
                        -s * mid + edge * (half + delta),
                        (sill + top) / 2,
                    ],
                    [0.009, thick, top - sill + 0.013],
                )
                block(
                    body,
                    mat,
                    [
                        x + sign * 0.003,
                        -s * mid,
                        (sill + top) / 2 + edge * ((top - sill) / 2 + delta),
                    ],
                    [0.009, 2 * half + 0.014, thick],
                )
    for a in (0.15, 0.69, 0.89):
        rod(body, "nickel", [t / 2, 0, h * a - 0.056], [t / 2, 0, h * a + 0.056], 0.011)
    if main:
        poster(body, -t / 2 - 0.002, -w * 0.305, h * 0.636, 0.31, 0.215, "edge", -1)
        for z in [h * 0.53, h * 0.72]:
            poster(body, t / 2 + 0.002, -w * 0.285, z, 0.32, h * 0.184, "safety", 1)
    else:
        poster(body, t / 2 + 0.002, w * 0.33, h * 0.62, 0.235, 0.34, "label", 1)
    block(body, "steel", [t / 2 + 0.033, -s * 0.19, h - 0.048], [0.064, 0.19, 0.047])
    rod(
        body,
        "shadow",
        [t / 2 + 0.036, -s * 0.18, h - 0.023],
        [t / 2 + 0.13, -s * 0.39, h + 0.018],
        0.009,
    )
    if not main:
        return
    y = -w + c["lock_backset_m"]
    z = c["handle_height_m"]
    off = t / 2 + c["lever_offset_m"]
    lev = add(body, "body", name="lever", pos=[0, y, z], gravcomp=1)
    add(
        lev,
        "joint",
        name="handle",
        axis=[-1, 0, 0],
        range=[0, math.radians(38)],
        stiffness=1.3,
        damping=0.14,
        armature=0.002,
        solreflimit=[0.004, 1],
    )
    for sign in (-1, 1):
        x = sign * (t / 2 + 0.003)
        block(body, "steel", [x, y, z - 0.024], [0.006, 0.055, 0.19], True, mass=0.1)
        for h0 in (0.055, -0.101):
            rod(body, "shadow", [x, y, z + h0], [x + sign * 0.004, y, z + h0], 0.003)
        rod(body, "nickel", [x, y, z - 0.055], [x + sign * 0.006, y, z - 0.055], 0.011)
        block(body, "shadow", [x + sign * 0.007, y, z - 0.055], [0.002, 0.011, 0.002])
        rod(
            lev,
            "nickel",
            [x, 0, 0],
            [sign * off, 0, 0],
            0.012,
            contype=1,
            conaffinity=1,
            mass=0.065,
        )
        rod(lev, "steel", [x, 0, 0], [x + sign * 0.009, 0, 0], 0.016)
        add(
            lev,
            "geom",
            type="capsule",
            name="grip" if sign < 0 else "outside_grip",
            fromto=[sign * off, 0, 0, sign * off, c["lever_length_m"], 0],
            size=[c["lever_radius_m"]],
            material="nickel",
            mass=0.12,
            friction=[1.2, 0.003, 0.0001],
            solref=[0.004, 1],
            condim=4,
        )
    add(
        lev,
        "site",
        name="grasp",
        pos=[-off, c["lever_length_m"] * 0.64, 0],
        rgba=[0, 0, 0, 0],
        size=0.003,
    )
    add(lev, "site", name="spindle", pos=[0, 0, 0], rgba=[0, 0, 0, 0], size=0.003)


def room(w, c):
    a = c["leaf_width_m"] + 0.004
    h = c["leaf_height_m"]
    # Single physical floor. Visual finishes meet at x=0 without a step.
    add(
        w,
        "geom",
        type="plane",
        size=[0, 0, 0.03],
        pos=[0, 0, 0],
        material="resin",
        name="ground",
    )
    block(w, "hall", [-2.5, 0, -0.0019], [5, 8, 0.004])
    for y in np.arange(-3.6, 3.6, 0.6):
        block(w, "edge", [-2.5, y, 0.0002], [5, 0.002, 0.0002])
    for x in np.arange(0.6, 6, 0.9):
        block(w, "steel", [x, 0, 0.00018], [0.002, 7, 0.0002])
    for s in (-1, 1):
        block(
            w,
            "chalk",
            [0, s * (a + 0.066), (h + 0.02) / 2],
            [0.205, 0.078, h + 0.02],
            True,
        )
        block(w, "edge", [-0.099, s * (a + 0.053), h / 2], [0.014, 0.018, h])
        y1 = a + 0.088
        for z, sz in [(0.434, 0.868), (2.89, 0.94)]:
            block(w, "chalk", [0, s * (4 + y1) / 2, z], [0.158, 4 - y1, sz], True)
        block(w, "baseboard", [0, s * (4 + y1) / 2, 0.055], [0.176, 4 - y1, 0.11])
        if s == 1:
            block(w, "ice", [0, (4 + y1) / 2, 1.644], [0.015, 4 - y1, 1.552], True)
            for y in [y1 + 0.028, 2.45, 3.96]:
                block(w, "leaf", [0, y, 1.645], [0.164, 0.073, 1.555])
            for z in [0.86, 2.42]:
                block(w, "leaf", [0, (4 + y1) / 2, z], [0.215, 4 - y1, 0.08])
        else:
            block(w, "chalk", [0, -(4 + y1) / 2, 1.644], [0.158, 4 - y1, 1.552], True)
    block(w, "chalk", [0, 0, h + 0.056], [0.208, 2 * a + 0.17, 0.082], True)
    block(w, "edge", [0, 0, h + 0.009], [0.177, 2 * a, 0.014])
    block(w, "chalk", [0, 0, (h + 3.46) / 2], [0.158, 2 * a + 0.18, 3.26 - h], True)
    block(w, "chalk", [-2.3, -a - 0.18, 1.66], [4.5, 0.12, 3.32], True)
    block(w, "baseboard", [-2.3, -a - 0.113, 0.058], [4.5, 0.02, 0.116])
    block(w, "chalk", [3.3, -a - 0.19, 1.66], [6.5, 0.12, 3.32], True)
    block(w, "baseboard", [3.3, -a - 0.12, 0.055], [6.5, 0.021, 0.11])
    block(w, "chalk", [6.4, 1.25, 1.69], [0.15, 5.1, 3.38], True)
    for i in range(5):
        y = -0.54 + 0.92 * i
        block(w, "sky", [6.31, y, 1.83], [0.025, 0.87, 2.36])
        for z in [1.35, 2.65]:
            block(w, "leaf", [6.276, y, z], [0.06, 0.9, 0.032])
        block(w, "leaf", [6.268, y, 1.83], [0.054, 0.024, 2.36])
    for x in [1.1, 3.3, 5.5]:
        block(w, "graphite2", [x, 1.25, 3.17], [0.092, 4.8, 0.085])
        for y in [-0.03, 2.22]:
            block(w, "steel", [x, y, 2.98], [0.16, 1.44, 0.065])
            block(w, "lightbar", [x, y, 2.945], [0.12, 1.36, 0.013])
            for dy in (-0.5, 0.5):
                rod(w, "shadow", [x, y + dy, 3], [x, y + dy, 3.16], 0.004)
    block(w, "chalk", [-4.49, 1.2, 1.66], [0.12, 5.1, 3.32], True)
    block(w, "baseboard", [-4.42, 1.2, 0.06], [0.026, 5.1, 0.12])
    block(w, "chalk", [-2.25, 3.79, 1.66], [4.5, 0.12, 3.32], True)
    block(w, "chalk", [3.2, 3.79, 1.66], [6.4, 0.12, 3.32], True)
    # Equipment against the walls. No ramp.
    block(
        w,
        "red",
        [-1.61, -a + 0.06, 0.399],
        [0.46, 0.287, 0.78],
        True,
        name="fire_cabinet",
    )
    block(w, "signal", [-1.61, -a + 0.209, 0.396], [0.425, 0.012, 0.678])
    block(w, "label", [-1.61, -a + 0.217, 0.59], [0.23, 0.005, 0.168])
    for i in range(5):
        block(
            w, "signal", [-1.61, -a + 0.221, 0.555 + 0.023 * i], [0.176, 0.003, 0.008]
        )
    block(w, "ochre", [-1.61, -a + 0.218, 0.815], [0.32, 0.015, 0.017])
    block(w, "leaf", [-1.57, 1.63, 0.39], [1, 0.69, 0.78], True)
    block(w, "chalk", [-1.57, 1.63, 0.795], [1.02, 0.716, 0.043], True)
    for x in [-1.8, -1.39]:
        block(w, "paper", [x, 1.65, 0.962], [0.388, 0.45, 0.29], True)
        block(w, "tape", [x, 1.65, 1.11], [0.057, 0.45, 0.01])
    block(w, "ochre", [0.43, 1.82, 0.396], [0.52, 0.575, 0.652], True)
    block(w, "shadow", [0.43, 1.82, 0.735], [0.535, 0.59, 0.028])
    for z in [0.257, 0.508]:
        rod(w, "graphite2", [0.69, 1.82, z], [0.706, 1.82, z], 0.081)
        rod(w, "steel", [0.708, 1.82, z], [0.713, 1.82, z], 0.034)
    for y in [1.6, 2.04]:
        for x in [0.235, 0.625]:
            rod(w, "rubber", [x, y - 0.02, 0.054], [x, y + 0.02, 0.054], 0.054)
    for x in [3.5, 5.5]:
        block(w, "graphite2", [x, 2.8, 0.782], [1.6, 0.8, 0.06], True)
        for dx in (-0.73, 0.73):
            for dy in (-0.33, 0.33):
                block(w, "steel", [x + dx, 2.8 + dy, 0.38], [0.05, 0.05, 0.76], True)
        block(w, "seal", [x, 2.9, 1.11], [0.58, 0.078, 0.37], True)
        block(w, "steel", [x, 2.9, 0.925], [0.055, 0.042, 0.23])
    leaf(w, c, False)
    leaf(w, c, True)


def xml(c):
    validate(c)
    root = assemble()
    root.set("model", "IADC lab")
    root.find("compiler").set("meshdir", str(LAB / "assets"))
    world = root.find("worldbody")
    dog = world.find("body[@name='base_link']")
    for node in list(world):
        if node is not dog:
            world.remove(node)
    palette(root)
    room(world, c)
    start = [-c["start_distance_m"], grip_y(c) + c["start_lateral_m"], HEIGHT]
    a = math.radians(c["start_yaw_deg"]) / 2
    orient = [math.cos(a), 0, 0, math.sin(a)]
    dog.set("pos", vec(start))
    dog.set("quat", vec(orient))
    dog.insert(0, ET.Element("freejoint", name="floating_base_joint"))
    eq = root.find("equality")
    eq.clear()
    add(eq, "joint", name="latch", joint1="hinge", solref=[0.003, 1])
    # Teaching anchors are inactive during navigation and automatic grasp.
    add(world, "body", name="park_anchor", mocap="true")
    add(
        eq,
        "weld",
        name="parking",
        body1="base_link",
        body2="park_anchor",
        relpose=[0, 0, 0, 1, 0, 0, 0],
        active="false",
        solref=[0.003, 1],
    )
    for side in WHEELS:
        wheel = dog.find(f".//body[@name='{side}_wheel_link']")
        wheel.find("geom[@group='3']").attrib.update(
            name=side + "_tyre", solref="0.005 1", friction="0.95 0.005 0.0001"
        )
        wheel.find("joint").set("damping", "0.2")
    flange = dog.find(".//body[@name='arm_flange_link']")
    block(flange, "graphite2", [0.08, -0.078, 0.042], [0.088, 0.024, 0.025])
    block(flange, "steel", [0.041, -0.046, 0.038], [0.106, 0.012, 0.008])
    block(flange, "steel", [0.08, -0.057, 0.038], [0.02, 0.022, 0.008])
    for x in [0.05, 0.08, 0.11]:
        rod(flange, "seal", [x, -0.078, 0.054], [x, -0.078, 0.057], 0.008)
        rod(flange, "sky", [x, -0.078, 0.057], [x, -0.078, 0.0575], 0.004)
    add(
        flange,
        "camera",
        name="wrist",
        pos=[0.08, -0.078, 0.058],
        xyaxes=[1, 0, 0, 0, -1, 0],
        fovy=93,
    )
    key = root.find("keyframe/key")
    q = np.fromstring(key.get("qpos"), sep=" ")
    ctrl = np.fromstring(key.get("ctrl"), sep=" ")
    q[-10:-4] = ctrl[16:22] = OBS
    q[-4:-2] = ctrl[22:24] = [0.029, -0.029]
    key.set("qpos", vec([*start, *orient, *q]))
    key.set("ctrl", vec(ctrl))
    return ET.tostring(root, encoding="unicode")


def model(c):
    m = mj.MjModel.from_xml_string(xml(c))
    if (
        m.opt.timestep != 0.001
        or m.nu != 24
        or m.joint("handle").qposadr[0] != m.nq - 1
    ):
        raise ValueError("请核对原工程轴序与步长")
    d = mj.MjData(m)
    reset(m, d)
    if any(
        a != m.geom("ground").id and b != m.geom("ground").id for a, b in d.contact.geom
    ):
        raise ValueError("初始位置与场景干涉，请检查尺寸及站位")
    return m, d
