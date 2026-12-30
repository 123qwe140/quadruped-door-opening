"""Assemble the offline, fixed-station manipulation bench from local source models."""

import math
import xml.etree.ElementTree as E
from pathlib import Path

import mujoco as mj
import numpy as np

from equipment import DEFAULT
from equipment import SETTINGS as cfg

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "source"

s = E.SubElement


def vec(a):
    return " ".join(f"{v:.11g}" for v in a)


def element(parent, tag, **attrs):
    return s(
        parent,
        tag,
        {
            k: vec(v) if isinstance(v, (list, tuple, np.ndarray)) else str(v)
            for k, v in attrs.items()
        },
    )


def shape(parent, kind, pos, size, material, **kw):
    return element(
        parent, "geom", type=kind, pos=pos, size=size, material=material, **kw
    )


def deco(parent, kind, pos, size, material, **kw):
    return shape(
        parent, kind, pos, size, material, mass=0, contype=0, conaffinity=0, **kw
    )


def box(parent, pos, size, mat, **kw):
    return deco(parent, "box", pos, size, mat, **kw)


def environment(rig, base):
    root = E.parse(SRC / base["xml"]).getroot()
    root.set("model", "Dongli | " + rig.display)
    if root.find("keyframe") is not None:
        root.remove(root.find("keyframe"))
    root.find("compiler").set("eulerseq", "XYZ")
    element(
        root,
        "option",
        timestep=0.001,
        integrator="implicitfast",
        cone="elliptic",
        impratio=5,
        iterations=60,
    )
    element(root, "statistic", center=[0, 0.12, 0.96], extent=2.6)
    visual = element(root, "visual")
    element(
        visual,
        "global",
        azimuth=54,
        elevation=-14,
        offwidth=1920,
        offheight=1200,
        fovy=36,
    )
    element(visual, "quality", shadowsize=4096, offsamples=4, numslices=48)
    element(
        visual,
        "map",
        znear=0.006,
        zfar=20,
        haze=0,
        shadowscale=1.2,
        fogstart=1.85,
        fogend=4.9,
    )
    element(visual, "rgba", fog=[0.41, 0.5, 0.59, 1])
    element(
        visual,
        "headlight",
        ambient=[0.33, 0.34, 0.36],
        diffuse=[0.26, 0.26, 0.28],
        specular=[0.18, 0.18, 0.18],
    )
    asset = root.find("asset")
    world = root.find("worldbody")
    dog = world.find("body")
    act = root.find("actuator")
    eq = element(root, "equality")
    for mesh in asset.findall("mesh"):
        mesh.set("file", base["meshes"] + "/" + mesh.get("file"))
    element(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=[0.38, 0.47, 0.56],
        rgb2=[0.41, 0.5, 0.59],
        width=512,
        height=3072,
    )
    element(
        asset,
        "texture",
        name="grid",
        type="2d",
        builtin="checker",
        rgb1=[0.265, 0.324, 0.39],
        rgb2=[0.28, 0.34, 0.405],
        mark="edge",
        markrgb=[0.205, 0.26, 0.33],
        width=512,
        height=512,
    )
    element(
        asset,
        "material",
        name="floor",
        texture="grid",
        texuniform="true",
        texrepeat=[1, 1],
        specular=0.06,
        shininess=0.2,
    )
    colors = {
        "graphite": ".103 .152 .208",
        "alloy": ".62 .7 .76",
        "ivory": ".89 .92 .94",
        "jade": ".055 .34 .36",
        "inset": ".044 .285 .303",
        "trim": ".095 .435 .435",
        "brass": ".99 .57 .17",
        "rubber": ".066 .083 .11",
        "accent": ".24 .88 .79",
        "orange": ".96 .32 .085",
    }
    for name, rgb in colors.items():
        element(
            asset,
            "material",
            name=name,
            rgba=rgb + " 1",
            specular=0.55 if name in ("brass", "alloy") else 0.22,
            shininess=0.45,
        )

    element(
        world,
        "light",
        pos=[-1.8, -2.8, 4.6],
        dir=[0.37, 0.54, -1],
        type="directional",
        diffuse=[0.63, 0.61, 0.54],
        specular=[0.4, 0.39, 0.35],
    )
    element(
        world,
        "light",
        pos=[1, 1.5, 3],
        dir=[-0.5, -0.7, -1],
        type="directional",
        castshadow="false",
        diffuse=[0.37, 0.43, 0.51],
        specular=[0.25, 0.25, 0.27],
    )
    shape(world, "plane", [0, 0, 0], [0, 0, 0.05], "floor", name="ground")
    for x in [-0.67, 0.49]:
        for y in [-0.41, 0.41]:
            box(
                world,
                [x - math.copysign(0.066, x), y, 0.0005],
                [0.074, 0.008, 0.0005],
                "accent",
            )
            box(
                world,
                [x, y - math.copysign(0.055, y), 0.0005],
                [0.008, 0.055, 0.0005],
                "accent",
            )

    return root, world, dog, asset, act, eq


def chassis(root, base, dog, eq, rig):
    # Keep wheel/leg coordinates and actuators, constrain them at the reference pose.
    thigh = cfg["stance_thigh_rad"]
    height = base["foot_radius"] + 0.7 * math.cos(thigh)
    dog.set("pos", vec([0, 0, height]))
    dog.remove(dog.find("joint"))
    for b in dog.iter("body"):
        j = b.find("joint")
        if j is not None:
            name = j.get("name")
            a = thigh if "thigh" in name else -2 * thigh if "calf" in name else 0.0
            if a:
                b.set("quat", vec([math.cos(a / 2), 0, math.sin(a / 2), 0]))
                j.set("ref", str(a))
            element(eq, "joint", joint1=name, solref=[0.003, 1])
        for g in list(b.findall("geom")):
            if g.get("class") == "collision":
                if "wheel" in g.get("mesh", ""):
                    # The vendor visual is already laterally offset; avoid duplicate collision hulls.
                    b.remove(g)
                continue
            key = g.get("mesh", "")
            mat = "alloy"
            if key == "base_link":
                mat = "ivory"
            if any(
                v in key
                for v in (
                    "ladar",
                    "logo",
                    "_dc",
                    "_oc",
                    "fake",
                    "calf",
                    "hip",
                    "protect",
                )
            ):
                mat = "graphite"
            if "wheel" in key or "_foot" in key:
                mat = "rubber"
            g.attrib.pop("rgba", None)
            g.set("material", mat)
            if "wheel" in key:
                g.set("contype", "0")
                g.set("conaffinity", "0")
                side = 1 if key[1] == "L" else -1
                shape(
                    b,
                    "cylinder",
                    [0, side * 0.04582, 0],
                    [0.113, 0.025],
                    "rubber",
                    quat=[0.707107, 0.707107, 0, 0],
                    group=3,
                    mass=0,
                )
                deco(
                    b,
                    "cylinder",
                    [0, side * 0.071, 0],
                    [0.054, 0.002],
                    "graphite",
                    quat=[0.707107, 0.707107, 0, 0],
                )
                deco(
                    b,
                    "cylinder",
                    [0, side * 0.073, 0],
                    [0.026, 0.002],
                    "alloy",
                    quat=[0.707107, 0.707107, 0, 0],
                )
    root.find("default/default[@class='b2']/default[@class='collision']/geom").set(
        "rgba", "0 0 0 0"
    )
    for g in dog.iter("geom"):
        if g.get("group") == "3":
            g.set("rgba", "0 0 0 0")
    # Arm is a true descendant of the chassis; reset inherited mesh defaults.
    arm_pos = np.array(rig.mount[:3]) / 1000
    plate = element(dog, "body", name="adapter", pos=arm_pos, childclass="main")
    h = (arm_pos[2] - 0.088) / 2
    shape(plate, "box", [0, 0, -h], [0.096, 0.104, h], "graphite", name="plate")
    box(plate, [0, 0, -0.004], [0.097, 0.105, 0.004], "orange")
    for x in (-0.084, 0.084):
        for y in (-0.092, 0.092):
            deco(plate, "cylinder", [x, y, 0.001], [0.005, 0.002], "alloy")

    return plate


def arm_chain(plate, asset, act, arm, tool, yaw):
    links = {"world": plate}
    arm_names = []
    for src, part in [
        (arm["urdf"], "arm"),
        (arm["flange"], "flange"),
        (arm["tool_file"], "tool"),
    ]:
        if part == "tool" and tool["type"] != "agx":
            continue
        robot = E.parse(SRC / src)
        for joint in robot.findall("joint"):
            name = joint.find("child").get("link")
            if (part == "flange" and name != "flange_link") or (
                part == "tool" and name == "flange_link"
            ):
                continue
            if name == "gripper_link":
                continue
            link = robot.find(f"link[@name='{name}']")
            org = joint.find("origin")
            b = element(
                links[joint.find("parent").get("link")],
                "body",
                name="arm_" + name,
                pos=org.get("xyz"),
                euler=org.get("rpy"),
                gravcomp=1,
            )
            if name == "base_link" and yaw:
                b.set("euler", vec([0, 0, yaw]))
            links[name] = b
            inertia = link.find("inertial")
            tensor = inertia.find("inertia")
            element(
                b,
                "inertial",
                pos=inertia.find("origin").get("xyz"),
                mass=inertia.find("mass").get("value"),
                fullinertia=[
                    float(tensor.get("i" + k))
                    for k in ("xx", "yy", "zz", "xy", "xz", "yz")
                ],
            )
            file = Path(link.find("collision/geometry/mesh").get("filename")).name
            mesh = "piper_" + name
            element(
                asset,
                "mesh",
                name=mesh,
                file=(tool if part == "tool" else arm)["meshes"] + "/" + file,
            )
            finger = name.startswith("gripper_link")
            mat = (
                "graphite"
                if name in ("base_link", "link1", "link4", "link6", "gripper_base")
                else "ivory"
            )
            if finger:
                mat = "orange"
            element(
                b,
                "geom",
                name=name + "_surface",
                pos=link.find("collision/origin").get("xyz"),
                euler=link.find("collision/origin").get("rpy"),
                type="mesh",
                mesh=mesh,
                material=mat,
                friction=[1.35, 0.003, 0.0001],
                solref=[0.004, 1],
                solimp=[0.95, 0.99, 0.001],
                condim=4,
            )
            if joint.get("type") == "fixed":
                continue
            lim = joint.find("limit")
            jname = joint.get("name")
            arm_names.append(jname)
            bounds = lim.get("lower") + " " + lim.get("upper")
            element(
                b,
                "joint",
                name=jname,
                type="slide" if finger else "hinge",
                axis=joint.find("axis").get("xyz"),
                range=bounds,
                armature=0.015 if finger else 0.04,
                damping=1,
            )
            kp, kv, cap = (
                (2600, 17, 12)
                if finger
                else (2300, 54, 45)
                if jname in ("joint1", "joint2", "joint3")
                else (520, 10, 15)
            )
            element(
                act,
                "position",
                name="servo_" + jname,
                joint=jname,
                kp=kp,
                kv=kv,
                ctrlrange=bounds,
                forcerange=[-cap, cap],
            )

    return links, arm_names


def door_bench(world):
    # Rotate the original door bench into +X. Use a passive spindle and no door motor.
    old = E.parse(SRC / "door.xml").find("worldbody/body[@name='panel']")
    hx, hy = cfg["door_hinge_xy_m"]
    hz = cfg["handle_z_m"]
    for y in (hy - 0.95, hy + 0.05):
        shape(world, "box", [hx, y, 1.05], [0.055, 0.04, 1.05], "graphite")
        box(world, [hx - 0.056, y, 1.05], [0.003, 0.026, 1.05], "alloy")
        box(world, [hx, y, 0.015], [0.12, 0.068, 0.015], "graphite")
    shape(world, "box", [hx, hy - 0.45, 2.14], [0.055, 0.54, 0.04], "graphite")
    box(world, [hx - 0.056, hy - 0.45, 2.14], [0.003, 0.526, 0.026], "alloy")
    panel = element(world, "body", name="door", pos=[hx, hy, 0])
    element(
        panel,
        "joint",
        name="hinge",
        axis=[0, 0, 1],
        range=[0, math.radians(95)],
        stiffness=cfg["door_stiffness_Nm_rad"],
        damping=cfg["door_damping_Nms_rad"],
        solreflimit=[0.005, 1],
    )
    shape(
        panel,
        "box",
        [0, -0.45, 1.045],
        [0.02, 0.45, 1.03],
        "jade",
        mass=old.find("geom").get("mass"),
        name="panel",
    )
    for z, sz in ((0.53, 0.37), (1.66, 0.275)):
        box(panel, [-0.0204, -0.45, z], [0.0005, 0.329, sz], "inset")
        for t in [-1, 1]:
            box(
                panel, [-0.022, -0.45 + t * 0.33, z], [0.002, 0.005, sz + 0.005], "trim"
            )
            box(panel, [-0.022, -0.45, z + t * sz], [0.002, 0.33, 0.005], "trim")
    for z in [0.24, 1.05, 1.85]:
        deco(panel, "cylinder", [-0.018, 0, z], [0.013, 0.066], "alloy")
    rot = [0.707107, 0, 0.707107, 0]
    deco(panel, "cylinder", [-0.024, -0.8, hz], [0.039, 0.005], "graphite", quat=rot)
    deco(panel, "cylinder", [-0.029, -0.8, hz], [0.032, 0.003], "brass", quat=rot)
    lever = element(panel, "body", name="lever", gravcomp=1, pos=[-0.06, -0.8, hz])
    element(
        lever,
        "joint",
        name="handle",
        axis=[-1, 0, 0],
        range=[0, math.radians(42)],
        stiffness=cfg["handle_return_Nm_rad"],
        damping=cfg["handle_damping_Nms_rad"],
        armature=0.002,
        solreflimit=[0.004, 1],
    )
    shape(
        lever,
        "cylinder",
        [0.016, 0, 0],
        [0.015, 0.021],
        "brass",
        quat=rot,
        mass=0.10,
        name="spindle",
    )
    element(
        lever,
        "geom",
        name="grip",
        type="capsule",
        fromto=[0, 0, 0, 0, 0.148, 0],
        size=cfg["handle_radius_m"],
        material="brass",
        mass=0.16,
        friction=[1.2, 0.003, 0.0001],
        solref=[0.004, 1],
        solimp=[0.95, 0.99, 0.001],
        condim=4,
    )
    element(lever, "site", name="grasp", pos=[0, 0.1, 0], size=0.003, rgba=[0, 0, 0, 0])


def example_tool(tool, flange, act, names):
    """Parametric collision shapes with explicit moving fingers and a common aperture."""
    length = tool["tcp"]
    reach = tool["stroke_mm"] / 2000
    count = len(tool["factors"])
    radial = tool["type"] == "radial"
    base = element(flange, "body", name="arm_gripper_base", gravcomp=1)
    shape(base, "cylinder", [0, 0, 0.012], [0.034, 0.012], "graphite", mass=0.09)
    if radial:
        shape(
            base, "cylinder", [0, 0, 0.043], [reach + 0.022, 0.019], "alloy", mass=0.2
        )
        deco(base, "cylinder", [0, 0, 0.046], [reach + 0.023, 0.006], "jade")
    else:
        shape(
            base,
            "box",
            [0, 0, 0.04],
            [0.027, reach + 0.022, 0.016],
            "graphite",
            mass=0.18,
        )
        box(base, [0, 0, 0.042], [0.028, reach + 0.023, 0.006], "brass")
    for i in range(count):
        name = f"gripper_joint{i + 1}"
        names.append(name)
        yaw = 2 * math.pi * i / count
        b = element(
            base, "body", name=f"arm_gripper_link{i + 1}", euler=[0, 0, yaw], gravcomp=1
        )
        element(
            b,
            "joint",
            name=name,
            type="slide",
            axis=[0, 1, 0],
            range=[tool.get("min_mm", 0) / 2000, reach],
            armature=0.015,
            damping=1,
        )
        start = 0.062 if radial else 0.056
        y = 0.008
        size = 0.009 if radial else 0.016
        shape(
            b,
            "box",
            [0, y, (start + length + 0.012) / 2],
            [size, 0.006, (length + 0.012 - start) / 2],
            "accent" if radial else "brass",
            mass=0.03,
            name=f"gripper_link{i + 1}_surface",
        )
        shape(
            b,
            "box",
            [0, y - 0.007, length - 0.006],
            [size, 0.001, 0.016],
            "rubber",
            mass=0.003,
            friction=[1.35, 0.003, 0.0001],
        )
        element(
            act,
            "position",
            name="servo_" + name,
            joint=name,
            kp=2600,
            kv=17,
            ctrlrange=[tool.get("min_mm", 0) / 2000, reach],
            forcerange=[-12, 12],
        )


def assemble(rig=DEFAULT):
    base, arm, tool = [rig.info(k) for k in ("dog", "arm", "tool")]
    root, world, dog, asset, act, eq = environment(rig, base)
    plate = chassis(root, base, dog, eq, rig)
    links, arm_names = arm_chain(
        plate, asset, act, arm, tool, math.radians(rig.mount[3])
    )
    if tool["type"] != "agx":
        example_tool(tool, links["flange_link"], act, arm_names)
    if len(arm_names) != len(arm["ready"]) + len(tool["factors"]):
        raise ValueError("设备轴数不匹配")
    element(
        links["flange_link"],
        "site",
        name="tcp",
        pos=[0, 0, tool.get("tcp", arm["tcp"])],
        size=0.003,
        rgba=[0, 0, 0, 0],
    )
    # Mesh hulls of contiguous parts overlap at their designed joints.
    contact = element(root, "contact")
    for a, b in [("base_link", "link1")]:
        element(contact, "exclude", body1="arm_" + a, body2="arm_" + b)
    # Nero's wrist and its integrated flange overlap inside the convex link-5 hull.
    if rig.arm == "nero":
        for other in ["arm_link7", "arm_flange_link"]:
            element(contact, "exclude", body1="arm_link5", body2=other)
    door_bench(world)
    for site in ("tcp", "grasp"):
        element(
            root.find("sensor"),
            "framepos",
            name=site + "_pos",
            objtype="site",
            objname=site,
        )
    for j in ["hinge", "handle"] + arm_names:
        element(root.find("sensor"), "jointpos", name=j + "_pos", joint=j)

    # Each modeled joint is scalar, so XML traversal order is also qpos order.
    angles = dict(zip(arm_names, np.deg2rad(arm["ready"])))
    if tool["type"] != "agx":
        for j, f in zip(arm_names[len(arm["ready"]) :], tool["factors"]):
            angles[j] = f * 0.020
    q = [
        angles.get(j.get("name"), float(j.get("ref", "0"))) for j in world.iter("joint")
    ]
    ctrl = [angles.get(a.get("joint"), 0) for a in act]
    element(element(root, "keyframe"), "key", name="ready", qpos=q, ctrl=ctrl)
    return root


def reset(m, d):
    mj.mj_resetDataKeyframe(m, d, m.key("ready").id)
    mj.mj_forward(m, d)


def compile_rig(rig=DEFAULT):
    from door_reference import PULL

    root = assemble(rig)
    if PULL and rig.legacy:
        # Fixed pull bench only. Keep the original 12/16 closer and no latch.
        # Start farther back so the leaf has room in front of the wheels.
        base = root.find("worldbody/body[@name='base_link']")
        pos = base.get("pos").split()
        base.set("pos", " ".join(["-0.10", *pos[1:]]))
        root.find(".//joint[@name='hinge']").set("axis", "0 0 -1")
    root.find("compiler").set("meshdir", str(ROOT / "assets"))
    m = mj.MjModel.from_xml_string(E.tostring(root, encoding="unicode"))
    d = mj.MjData(m)
    reset(m, d)
    if not np.isfinite(d.qpos).all():
        raise ValueError("无效的初始姿态")
    return m, d


if __name__ == "__main__":
    m, d = compile_rig()
    root = assemble()
    E.indent(root)
    (ROOT / "scene.xml").write_text(E.tostring(root, encoding="unicode"))
    print(DEFAULT.display, m.nbody, m.njnt, m.nu)
