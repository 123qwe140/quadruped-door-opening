"""Render 6 crystal-clear 3D MuJoCo comparison figures (3 camera schemes x 2 stages) with exact 3D FOV frustums + live robot camera feeds."""
import math
import os
import sys
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/home/admin/haomeng/IADC-Dog")
sys.path.insert(0, str(ROOT / "IADC-MuJoCo-1.0" / "lab"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "monoY"))
sys.path.insert(0, str(ROOT / "monoC"))

from dual_cam_eval import make_dual_scene
from patrol_fold_eval import Q_PATROL
from free_eye import config, LANE, START, PITCH, HX, HY
from free_chase import spawn
from passage import aim

OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)


def find_cjk_font():
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


FONT_PATH = find_cjk_font()
print("Using font:", FONT_PATH)


def get_font(size):
    if FONT_PATH:
        try:
            return ImageFont.truetype(FONT_PATH, size, index=2)
        except Exception:
            try:
                return ImageFont.truetype(FONT_PATH, size)
            except Exception:
                pass
    return ImageFont.load_default()


def observer_camera_matrix(cam, width, height, fovy_deg=45.0):
    """Compute exact 3D world->pixel projection matching MuJoCo mjvCamera free camera."""
    az = math.radians(cam.azimuth)
    el = math.radians(cam.elevation)
    lookat = np.array(cam.lookat, dtype=float)
    # MuJoCo free camera offset from lookat:
    # forward = [cos(el)*cos(az), cos(el)*sin(az), sin(el)] points FROM camera TO lookat
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    pos = lookat - cam.distance * fwd
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up)
    f = (height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)

    def proj(p3):
        v = np.asarray(p3, dtype=float) - pos
        z = float(np.dot(v, fwd))
        if z <= 0.05:
            return None
        x = float(np.dot(v, right))
        y = float(np.dot(v, up))
        u = width / 2.0 + f * x / z
        vv = height / 2.0 - f * y / z
        return (u, vv)

    return pos, proj


def camera_frustum_corners(O, R, depth, fovy_deg, aspect, portrait_crop=False):
    """Return 4 far-plane 3D world corners of a MuJoCo camera (optical axis = -R[:,2])."""
    half_h = depth * math.tan(math.radians(fovy_deg) / 2.0)
    half_w = half_h * aspect
    if portrait_crop:
        # Wrist camera uses central 960/1200 crop
        half_w = half_h * (960.0 / 720.0)
    right = R[:, 0]
    up = R[:, 1]
    fwd = -R[:, 2]
    center = O + depth * fwd
    return [
        center - half_w * right + half_h * up,
        center + half_w * right + half_h * up,
        center + half_w * right - half_h * up,
        center - half_w * right - half_h * up,
    ]


def draw_frustum_on_rgba(img_rgba, proj, O, corners, fill_rgba, edge_rgba, dashed=False):
    """Draw translucent 3D camera frustum pyramid onto RGBA PIL image."""
    pO = proj(O)
    pC = [proj(c) for c in corners]
    if pO is None or any(p is None for p in pC):
        return

    overlay = Image.new("RGBA", img_rgba.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # 4 side faces + far rectangle
    faces = [
        [pO, pC[0], pC[1]],
        [pO, pC[1], pC[2]],
        [pO, pC[2], pC[3]],
        [pO, pC[3], pC[0]],
        [pC[0], pC[1], pC[2], pC[3]],
    ]
    for idx, poly in enumerate(faces):
        alpha = fill_rgba[3] if idx < 4 else int(fill_rgba[3] * 0.55)
        draw.polygon(poly, fill=(fill_rgba[0], fill_rgba[1], fill_rgba[2], alpha))

    def draw_seg(a, b, width=2):
        if not dashed:
            draw.line([a, b], fill=edge_rgba, width=width)
        else:
            dist = math.hypot(b[0] - a[0], b[1] - a[1])
            steps = max(2, int(dist / 12))
            for i in range(0, steps, 2):
                t0 = i / steps
                t1 = min(1.0, (i + 1) / steps)
                p0 = (a[0] + (b[0] - a[0]) * t0, a[1] + (b[1] - a[1]) * t0)
                p1 = (a[0] + (b[0] - a[0]) * t1, a[1] + (b[1] - a[1]) * t1)
                draw.line([p0, p1], fill=edge_rgba, width=width)

    for c in pC:
        draw_seg(pO, c, width=2)
    for i in range(4):
        draw_seg(pC[i], pC[(i + 1) % 4], width=2)

    # Camera lens glow dot
    r = 7
    draw.ellipse([pO[0] - r, pO[1] - r, pO[0] + r, pO[1] + r], fill=edge_rgba, outline=(255, 255, 255, 240), width=2)
    img_rgba.alpha_composite(overlay)
    return pO


def setup_scene_pose(scheme, stage):
    """Build deterministic clean scene (seed=12002, target door in middle bay slot=0 for symmetric, ultra-clear view!)."""
    o = config(12002, "normal")
    o.slot = 0  # center bay so left & right neighbor doors frame the 3D scene symmetrically!
    o.yaw = 0.0
    r = make_dual_scene(o)
    m, d, p = r.m, r.d, r.p
    arm_adr = m.jnt_qposadr[m.actuator_trnid[p.arm, 0]]
    sx, sy = o.shift[0], o.shift[1]

    if stage == "patrol":
        # Robot patrolling in corridor ~2.3m before center door
        spawn(r, -1.75 + sx, LANE + sy - 0.10, 0.04)
        if scheme == "fold":
            d.qpos[arm_adr] = Q_PATROL
            d.ctrl[p.arm] = Q_PATROL
        else:
            d.qpos[arm_adr] = p.ready
            d.ctrl[p.arm] = p.ready
        d.qpos[-2] = 0.0
        d.qpos[-1] = 0.0
        mj.mj_forward(m, d)
    else:
        # Stage 2: Robot actively pushing the door open (~48 deg) while advancing into doorway!
        spawn(r, 0.02 + sx, LANE + sy, 0.0)
        door_ang = math.radians(48.0)
        d.eq_active[p.lock] = False
        d.qpos[-2] = door_ang
        d.qpos[-1] = 0.0
        mj.mj_forward(m, d)
        # Position PiPER-L wrist pressing against the opened door panel (~0.62m from hinge along leaf)
        hinge_xy = np.array([HX + sx, HY + sy])
        # Door swings into +X (hinge at +Y, leaf extends along -Y when closed, rotated by +door_ang around +Z -> [sin(a), -cos(a)])
        leaf_dir = np.array([math.sin(door_ang), -math.cos(door_ang)])
        normal_in = np.array([math.cos(door_ang), math.sin(door_ang)])
        push_pt = np.array([hinge_xy[0] + 0.56 * leaf_dir[0] - 0.04 * normal_in[0],
                            hinge_xy[1] + 0.56 * leaf_dir[1] - 0.04 * normal_in[1],
                            1.10])
        R_b = d.body("base_link").xmat.reshape(3, 3)
        rel_sh = R_b.T @ (push_pt - d.body("arm_link2").xpos)
        try:
            q_push = aim(*rel_sh, pitch=0)
            q_push = np.clip(q_push, p.lower, p.upper)
        except Exception:
            q_push = np.radians([12, 72, -62, 0, -5, -90])
        d.qpos[arm_adr] = q_push
        d.ctrl[p.arm] = q_push
        mj.mj_forward(m, d)

    return r, o


def make_composite(scheme, stage, out_name):
    r, o = setup_scene_pose(scheme, stage)
    m, d, p = r.m, r.d, r.p
    sx, sy = o.shift[0], o.shift[1]

    # Hide near side wall & ceiling lights for unobstructed 3D cutaway view
    opt = mj.MjvOption()
    mj.mjv_defaultOption(opt)
    opt.geomgroup[4] = 0  # near side wall

    # Place observer camera on the robot's side (-X, -Y looking toward +X, +Y, az ~ 48 deg)
    # so the entire B2-W + PiPER-L robot, 3D FOV frustums, and 3-door corridor are 100% unobstructed!
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    if stage == "patrol":
        cam.lookat[:] = [-0.45 + sx, 0.25 + sy, 0.88]
        cam.distance = 4.35
        cam.azimuth = 48.0
        cam.elevation = -21.0
    else:
        cam.lookat[:] = [0.22 + sx, 0.25 + sy, 0.90]
        cam.distance = 3.25
        cam.azimuth = 46.0
        cam.elevation = -24.0

    # Temporarily hide near side wall & ceiling lights for unobstructed 3D cutaway view
    pos = m.geom_pos
    static = m.geom_bodyid == 0
    hide_ids = np.where(static & ((pos[:, 2] > 2.5) | (np.isclose(pos[:, 1], sy - 3.4) & (m.geom_size[:, 0] > 2.5))))[0]
    saved_rgba = m.geom_rgba[hide_ids].copy()
    m.geom_rgba[hide_ids, 3] = 0.0

    # Shift front camera slightly forward to front bumper brow [0.40, 0, 0.19] so chassis carapace doesn't clip bottom of front view
    f_id = m.camera("front").id
    m.cam_pos[f_id] = [0.40, 0.0, 0.19]
    mj.mj_forward(m, d)

    W_main, H_main = 820, 560
    with mj.Renderer(m, height=H_main, width=W_main, max_geom=2500) as ren:
        ren.update_scene(d, camera=cam, scene_option=opt)
        main_rgb = ren.render().copy()

    # Restore hidden wall geoms for authentic robot first-person camera renders!
    m.geom_rgba[hide_ids] = saved_rgba

    # Render live first-person robot views
    with mj.Renderer(m, height=360, width=600, max_geom=2500) as ren_fp:
        ren_fp.update_scene(d, camera="front")
        front_rgb = ren_fp.render().copy()
        ren_fp.update_scene(d, camera="wrist")
        wrist_raw = ren_fp.render().copy()

    if (scheme == "fold" and stage == "patrol") or stage == "push":
        wrist_view = wrist_raw  # Landscape upright (J6 = -90 deg)!
    else:
        crop = wrist_raw[:, 60:540]  # 360 x 480
        wrist_view = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)  # 480 x 360

    # Draw exact 3D FOV frustum(s) on main 3D render
    main_img = Image.fromarray(main_rgb).convert("RGBA")
    _, proj = observer_camera_matrix(cam, W_main, H_main, fovy_deg=float(m.vis.global_.fovy))

    w_id = m.camera("wrist").id
    Ow, Rw = d.cam_xpos[w_id].copy(), d.cam_xmat[w_id].reshape(3, 3).copy()
    Of, Rf = d.cam_xpos[f_id].copy(), d.cam_xmat[f_id].reshape(3, 3).copy()

    pO_w = pO_f = None
    if scheme == "mono":
        depth_w = 1.85 if stage == "patrol" else 0.36
        corners_w = camera_frustum_corners(Ow, Rw, depth_w, 93.0, 960.0 / 720.0, portrait_crop=(stage == "patrol"))
        pO_w = draw_frustum_on_rgba(main_img, proj, Ow, corners_w, (16, 185, 129, 46), (16, 185, 129, 240))
    elif scheme == "fold":
        if stage == "patrol":
            corners_w = camera_frustum_corners(Ow, Rw, 1.95, 93.0, 1200.0 / 720.0, portrait_crop=False)
            pO_w = draw_frustum_on_rgba(main_img, proj, Ow, corners_w, (245, 158, 11, 46), (245, 158, 11, 245))
        else:
            corners_w = camera_frustum_corners(Ow, Rw, 0.36, 93.0, 960.0 / 720.0, portrait_crop=False)
            pO_w = draw_frustum_on_rgba(main_img, proj, Ow, corners_w, (245, 158, 11, 48), (245, 158, 11, 245))
    elif scheme == "dual":
        depth_f = 2.05 if stage == "patrol" else 1.55
        corners_f = camera_frustum_corners(Of, Rf, depth_f, 93.0, 1200.0 / 720.0, portrait_crop=False)
        pO_f = draw_frustum_on_rgba(main_img, proj, Of, corners_f, (59, 130, 246, 48), (59, 130, 246, 250))
        depth_w = 1.05 if stage == "patrol" else 0.36
        corners_w = camera_frustum_corners(Ow, Rw, depth_w, 93.0, 960.0 / 720.0, portrait_crop=(stage == "patrol"))
        pO_w = draw_frustum_on_rgba(main_img, proj, Ow, corners_w, (16, 185, 129, 34), (16, 185, 129, 230), dashed=(stage == "patrol"))

    # Compose final wide figure: [820x560 3D scene] + [340x560 right sidebar with real camera feed(s)]
    W_tot, H_tot = 1180, 560
    canvas = Image.new("RGB", (W_tot, H_tot), (15, 23, 34))
    canvas.paste(main_img.convert("RGB"), (0, 0))
    draw = ImageDraw.Draw(canvas)

    f_title = get_font(17)
    f_sub = get_font(13)
    f_badge = get_font(14)

    # Top-left title pill on 3D view
    titles = {
        ("mono", "patrol"): ("单腕部竖屏（mono_v2）· 巡检寻门", "93° 竖屏需原地摆臂 5 角（6.65 s），单帧仅覆盖单扇门"),
        ("mono", "push"):   ("单腕部竖屏（mono_v2）· 推门过门", "腕部紧贴门板，门洞间隙与门后完全盲区（2/60 撞半开门）"),
        ("fold", "patrol"): ("单腕部折叠前视（patrol_fold）· 巡检寻门", "机械臂折至 Q_PATROL，120.7° 横屏单帧看全 3 扇门与地面"),
        ("fold", "push"):   ("单腕部折叠前视（patrol_fold）· 推门过门", "展开推门后相机贴门板，同样丧失门洞与门后防撞视野"),
        ("dual", "patrol"): ("双摄像头（dual_cam）· 巡检寻门 ★", "机身刚性前视 120.7° 看全 3 门与地面，无 6 轴关节偏置"),
        ("dual", "push"):   ("双摄像头（dual_cam）· 推门过门 ★", "机身前视穿透门洞实时监控净空（60 场景 0 碰撞 + 门后可见）"),
    }
    t1, t2 = titles[(scheme, stage)]
    # Semi-transparent banner over top of 3D view
    banner = Image.new("RGBA", (W_main, 62), (10, 17, 28, 195))
    tmp = canvas.convert("RGBA")
    tmp.alpha_composite(banner, (0, 0))
    canvas = tmp.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 10), t1, fill=(241, 245, 249), font=f_title)
    draw.text((16, 36), t2, fill=(148, 163, 184), font=f_sub)

    # Callout tags near 3D camera positions
    def draw_tag(pt, text, bg_rgb):
        if pt is None:
            return
        x, y = int(pt[0]), int(pt[1])
        bbox = draw.textbbox((0, 0), text, font=f_sub)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = max(10, min(W_main - tw - 18, x - tw // 2))
        ty = max(68, min(H_main - th - 14, y - th - 18))
        draw.rounded_rectangle([tx - 6, ty - 4, tx + tw + 6, ty + th + 4], radius=5, fill=bg_rgb, outline=(255, 255, 255), width=1)
        draw.text((tx, ty), text, fill=(255, 255, 255), font=f_sub)

    if pO_w is not None:
        w_lbl = "折叠腕部 (120.7°)" if (scheme == "fold" and stage == "patrol") else "腕部相机 (93°)"
        w_col = (217, 119, 6) if scheme == "fold" else (5, 150, 105)
        draw_tag(pO_w, w_lbl, w_col)
    if pO_f is not None:
        draw_tag((pO_f[0] - 10, pO_f[1] + 44), "机身前视 (120.7° 刚性)", (37, 99, 235))

    # Blind-zone / Clear-zone highlight badge on 3D view during push
    if stage == "push":
        if scheme == "dual":
            draw.rounded_rectangle([W_main - 255, H_main - 66, W_main - 14, H_main - 14], radius=8, fill=(6, 78, 59), outline=(52, 211, 153), width=2)
            draw.text((W_main - 242, H_main - 56), "前视实时穿透门洞监控", fill=(167, 243, 208), font=f_badge)
            draw.text((W_main - 242, H_main - 35), "车轮净空 / 门扇开度 / 门后可见", fill=(209, 250, 229), font=f_sub)
        else:
            draw.rounded_rectangle([W_main - 255, H_main - 66, W_main - 14, H_main - 14], radius=8, fill=(127, 29, 29), outline=(248, 113, 113), width=2)
            draw.text((W_main - 242, H_main - 56), "过门盲区：无前视视野", fill=(254, 202, 202), font=f_badge)
            draw.text((W_main - 242, H_main - 35), "腕部贴门板，看不见轮距与门后", fill=(254, 226, 226), font=f_sub)

    # Right Sidebar (x = 820..1180): Actual Robot First-Person Camera Views
    sx0 = 834
    sw = 332
    draw.text((sx0, 12), "机器人真实第一视角画面", fill=(226, 232, 240), font=f_badge)

    def place_feed(arr, y_top, h_box, label, border_rgb):
        draw.rounded_rectangle([sx0 - 2, y_top - 2, sx0 + sw + 2, y_top + h_box + 2], radius=6, fill=(24, 34, 48), outline=border_rgb, width=2)
        im = Image.fromarray(arr)
        # Fit preserving aspect ratio with dark letterbox
        iw, ih = im.size
        scale = min(sw / iw, (h_box - 26) / ih)
        nw, nh = int(iw * scale), int(ih * scale)
        im_r = im.resize((nw, nh), Image.Resampling.LANCZOS)
        ox = sx0 + (sw - nw) // 2
        oy = y_top + 26 + ((h_box - 26) - nh) // 2
        canvas.paste(im_r, (ox, oy))
        draw.rectangle([sx0, y_top, sx0 + sw, y_top + 25], fill=(15, 23, 34))
        draw.text((sx0 + 8, y_top + 5), label, fill=border_rgb, font=f_sub)

    if scheme == "dual":
        place_feed(front_rgb, 42, 242, "机身前视相机（120.7° 实时画面）", (96, 165, 250))
        place_feed(wrist_view, 300, 242, "腕部手眼相机（93° 实时画面）", (52, 211, 153))
    else:
        lbl_w = "腕部相机·折叠前视（120.7°）" if (scheme == "fold" and stage == "patrol") else "腕部相机（93° 唯一输入画面）"
        col_w = (251, 191, 36) if scheme == "fold" else (52, 211, 153)
        place_feed(wrist_view, 42, 290, lbl_w, col_w)
        # Bottom box showing absent body-front view
        y2, h2 = 348, 194
        draw.rounded_rectangle([sx0 - 2, y2 - 2, sx0 + sw + 2, y2 + h2 + 2], radius=6, fill=(24, 30, 42), outline=(100, 116, 139), width=2)
        draw.rectangle([sx0, y2, sx0 + sw, y2 + 25], fill=(15, 23, 34))
        draw.text((sx0 + 8, y2 + 5), "机身前视视角（未配置）", fill=(148, 163, 184), font=f_sub)
        if stage == "push":
            draw.text((sx0 + 24, y2 + 62), "无前视相机监控门洞", fill=(248, 113, 113), font=f_badge)
            draw.text((sx0 + 24, y2 + 92), "• 腕部画面大部分被门板遮挡且视角偏斜", fill=(203, 213, 225), font=f_sub)
            draw.text((sx0 + 24, y2 + 116), "• 无法确认门扇是否推足开度", fill=(203, 213, 225), font=f_sub)
            draw.text((sx0 + 24, y2 + 140), "• 无法看见门后行人或障碍物", fill=(203, 213, 225), font=f_sub)
        else:
            if scheme == "mono":
                draw.text((sx0 + 24, y2 + 62), "单帧仅见 1 扇门（需摆臂扫描）", fill=(251, 191, 36), font=f_badge)
                draw.text((sx0 + 24, y2 + 92), "• 需原地摆臂 5 角耗时 6.65 s", fill=(203, 213, 225), font=f_sub)
                draw.text((sx0 + 24, y2 + 116), "• 缺少邻门参照，易误判 15° 半开门", fill=(203, 213, 225), font=f_sub)
                draw.text((sx0 + 24, y2 + 140), "• 镜头抬仰 +7.7°，看不到地面障碍", fill=(203, 213, 225), font=f_sub)
            else:
                draw.text((sx0 + 24, y2 + 62), "折叠复用腕部相机作前视", fill=(251, 191, 36), font=f_badge)
                draw.text((sx0 + 24, y2 + 92), "• 巡检态看全 3 门与地面，快 ~8 s", fill=(203, 213, 225), font=f_sub)
                draw.text((sx0 + 24, y2 + 116), "• 仍叠加 6 轴关节偏置与行走振动", fill=(203, 213, 225), font=f_sub)
                draw.text((sx0 + 24, y2 + 140), "• 靠门近时下倾 -6° 易裁切门顶/把手", fill=(203, 213, 225), font=f_sub)

    out_path = OUT / out_name
    canvas.save(out_path, quality=92, optimize=True)
    print(f"Saved {out_path} ({out_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    for scheme in ("mono", "fold", "dual"):
        for stage in ("patrol", "push"):
            make_composite(scheme, stage, f"3d_{scheme}_{stage}.jpg")
