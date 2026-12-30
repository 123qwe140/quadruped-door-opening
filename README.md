# Quadruped Door Opening (`quadruped-door-opening`)

B2-W 轮足机器狗 + PiPER-L 六轴机械臂在 MuJoCo 走廊仿真环境中的**视觉寻门、把手精定位、自主解锁推门与全身协同通行**项目，包含：

- 原版单腕部相机三门走廊仿真与实时网页演示（`monoY/`、`spark_viewer.py`、`door.html`）
- **去仿真外挂（Zero-Cheat）配对评测框架**（`monoY/no_cheat_eval.py`）：撤除底盘真值位姿、已知墙向 `o.yaw`、完美手眼/关节标定与仿真接触力 `mj_contactForce`，替换为四轮中位数 + IMU 积分里程计与真实传感器噪声
- **三套无外挂相机方案同条件 60 场景对比**：
  1. `monoY/mono_v2_eval.py` — 单腕部竖屏补强（SE(2) 门墙法向估计 + 主动视差在线手眼自标定 + 联合重锚定）
  2. `monoY/patrol_fold_eval.py` — 单腕部折叠前视 120.7° 巡检导航 → 到门前展开抓取 → 过门重折叠
  3. `monoY/dual_cam_eval.py` — **双摄像头协同**（机身刚性前视 120.7° + 腕部手眼 93°）

---

## 无外挂 60 场景同条件对比结果（`T3` 零外挂基准）

> 共同无外挂条件：四轮中位数 + IMU 里程计（开机局部 `(0,0)`，未知初始墙向 `o.yaw`）、关节零偏 ±0.35° + 噪声、手眼/安装标定误差 ±2 mm / ±0.5°–0.8°、像素噪声、零仿真接触力外挂。

| 方案（全去外挂 `T3`） | 开发 30 (`12000–29`) | 盲测 30 (`12050–79`) | **60 场景总通关率** | **碰撞次数** | **5 组负样本拦截（15°/35°半开门 + 无把手）** | 机身系握点误差 均值 (mm) | 最大接触力 中位/最大 (N) | 平均耗时 (s) |
|---|---:|---:|---:|---:|---|---|---|---|
| 原版 `monoY`（原门限 / 放宽） | 0/30 (0%) / 12/30 (40%) | — | 0% / 40% | 1 + 8 失稳 + 过载 | — | 16.24（最大 34.2） | >120 N 过载 | ~52 s |
| 1. 单腕部竖屏补强 (`mono_v2`) | 28/30 (93.3%) | **30/30 (100%)** | **58/60 (96.7%)** | 2 次（盲推撞门板） | 漏拦（15° 误放行） | ~6.6 | 43.6 / 72.9 | ~52 s |
| 2. 单腕部折叠前视 (`patrol_fold`) | 26/30 (86.7%) | 26/30 (86.7%) | 52/60 (86.7%) | 1 次（后轮蹭门板） | **5/5 (100%)** | ~6.8 | **30.2 / 55.6** | ~44 s |
| **3. 双摄像头 (`dual_cam`) ★** | **29/30 (96.7%)** | **28/30 (93.3%)** | **57/60 (95.0%)** | **0 / 60（零碰撞）** | **5/5 (100%)** | **~6.8** | 48.7 / 90.1 | **~42.6 s** |

交互式可视化对比看板见 [`docs/camera_comparison_dashboard.html`](docs/camera_comparison_dashboard.html)，完整交接说明见 [`HANDOFF.md`](HANDOFF.md)。

---

## 目录索引

- `IADC-MuJoCo-1.0/` — B2-W + PiPER-L MuJoCo 物理模型、网格资产与基础过门参考轨迹（`lab/passage.py`）
- `monoY/` — 三门走廊视觉检测（`bay3.onnx` / `metric.npz`）、原版批测（`shift_run.py`）及无外挂对照评测脚本：
  - `monoY/no_cheat_eval.py`（`T0 → T3` 消融阶梯，结果：`monoY/no_cheat_30/`）
  - `monoY/mono_v2_eval.py`（单腕部补强版，结果：`monoY/mono_v2_30_r6/`、`monoY/mono_v2_heldout30/`）
  - `monoY/patrol_fold_eval.py`（单腕部折叠前视版，结果：`monoY/patrol_fold_60_r2/`）
  - `monoY/dual_cam_eval.py`（双摄像头协同版，结果：`monoY/dual_cam_60_r2/`）
- `monoC/` — 三门走廊场景构建与 RGB 检查（`hall.py`、`wide.py`）
- `wrist_vision.py`、`image_features.py`、`vision_door.py`、`door_run.py` — 近距离多视角拟合与门控执行
- `spark_viewer.py`、`door.html`、`viewer.html` — 实时仿真 Web 可视化与手动操控台
- `docs/camera_comparison_dashboard.html` — 60 场景与负样本交互式可视化对比看板
- `HANDOFF.md` — 项目交接与复现手册

---

## 快速复现命令（Linux / EGL 离屏渲染）

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:monoY:monoC

# 1. 去外挂消融阶梯（T0 -> T3，30 场景）
RESULTS_DIR=monoY/replay_nocheat .venv/bin/python -u monoY/no_cheat_eval.py 30 7 12000

# 2. 单腕部相机补强版（30 场景全去外挂）
RESULTS_DIR=monoY/replay_monov2 .venv/bin/python -u monoY/mono_v2_eval.py 30 7 12000

# 3. 单腕部折叠前视巡检版（60 场景 + 5 负样本）
RESULTS_DIR=monoY/replay_patrol .venv/bin/python -u monoY/patrol_fold_eval.py 7

# 4. 双摄像头协同版（60 场景 + 5 负样本）
RESULTS_DIR=monoY/replay_dual .venv/bin/python -u monoY/dual_cam_eval.py 7
```
