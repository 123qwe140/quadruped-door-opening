"""在 Spark 上汇总当前目录中实测的三份仿真记录。"""
import csv
from pathlib import Path
from math import sqrt
from statistics import median
import platform
import socket
import mujoco
root=Path(__file__).resolve().parent
def read(name):
    with (root/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
a=read('results/angles.csv')
v=read('results/vision.csv')
b=read('固定偏差试验.csv')
assert len(a)==30 and len(v)==26 and len(b)==9, '记录尚未齐全'
mix=[x for x in v if x['profile']=='混合']
allgrasp=[x for x in v if x['profile']!='断流']
cut=next(x for x in v if x['profile']=='断流')
n=sum(int(x['moving_pairs']) for x in mix)
def rms(key):
    return sqrt(sum(int(x['moving_pairs'])*float(x[key])**2 for x in mix)/n)
def peak(rows,key):
    return max(abs(float(x[key])) for x in rows)
def fmt(x):
    return f"{float(x):.2f}" if x else "—"
def passed(rows):
    return sum(x['outcome']=='通过' for x in rows)
report=f"""# IADC 1.0 机器狗项目分析

本次实测在 {socket.gethostname()}（{platform.machine()}）完成，Python {platform.python_version()}，MuJoCo {mujoco.__version__}。以下运动时长均按仿真时钟统计。

## 任务和实现

B2-W 先在平地上寻找门把手并对正，停稳之后，PiPER-L 六轴臂伸向握点，AGX 双指夹爪合拢。G 自动抓取，H 停稳后把机械臂交给操作者示教。自动流程以夹持为终点，主门始终锁止。项目没有接入实机驱动、现场相机或 ROS 2。

|环节|实现位置|实际作用|
|---|---|---|
|建模|IADC/scene.py、dimensions.json、lab/build.py|组装 24 个执行器，包含 12 个腿关节、4 个轮、6 个臂关节和 2 个手指。默认把手中心高 1.020 m，直径 18 mm。|
|模拟观测|IADC/vision.py、channel.py|从场景读取握点和门面法向，转到腕部光学坐标，按 50 Hz 模拟噪声、延迟和丢帧。画面用于显示，观测无需检测图像像素。|
|底盘闭环|IADC/simulation.py、gait.py、lab/passage.py|以 1 ms 步长更新物理状态。按偏航、横向、前后依次修正。对角换撑周期 440 ms，腿部使用支撑补偿和 PD 控制，轮子通过速度反馈驱动。|
|伸臂|Lab.navigate、Lab.arm、passage.aim|混合模式要求连续停稳 450 ms，复核至少 12 个新样本。随后锁定目标，按底盘反馈和解析逆解更新关节，先到预抓位再向前靠近 120 mm。|
|验收与示教|IADC/check_vision.py、grasp_teaching.py、pendant.py|自动完成需连续双指接触至少 200 ms。独立验收另查停靠位置、目标和工具中心点误差。H 模式引入临时焊接约束，回放核对接触和夹爪实测开度。|

## Spark 实测

- 站位与等待试验中 {sum(x['stages'].endswith('hold') for x in a)}/30 到达夹持，最大停靠横偏 {peak(a,'park_side_mm'):.2f} mm，前后误差 {peak(a,'park_range_mm'):.2f} mm，偏航 {peak(a,'park_yaw_deg'):.3f}°。
- 视觉验收中 {passed(allgrasp)}/25 通过，其中 {sum(x['stages'].count('turn')>1 for x in allgrasp)} 次重新对正。强制断流单列，结果为“{cut['outcome']}”，阶段为 {cut['stages']}。
- 混合模式 {passed(mix)}/13 通过，中位用时 {median(float(x['time_s']) for x in mix):.3f} s，最大停靠横偏 {peak(mix,'park_side_mm'):.2f} mm，最大工具中心点误差 {peak(mix,'tcp_error_mm'):.2f} mm。末端误差已经扣除设计的 16 mm 插入量。
- 在 {n} 对运动中观测上，以接收时的相机姿态计算，均方根误差为 {rms('wrong_pose_rms_mm'):.2f} mm。采用拍摄时的姿态后为 {rms('capture_pose_rms_mm'):.2f} mm。这说明时间同步对移动平台很重要。
- 两套验收包含重复场景，不能合并估算现场成功率。单元和界面结果分别见 results/unit.log、results/ui.log。

本次单元测试 33 项全部通过。NVIDIA GB10 默认图形后端在隐藏窗口下未通过 studio.py 第 520 行的视角栏像素比对，记录在 results/ui-default.log。切换到 Mesa llvmpipe 后，原版界面回归通过，覆盖关节调节、驻车示教、保存、载入和回放。启动脚本仅为 demo 和 ui 进程默认选择 Mesa，未改动原版程序或全局图形配置。若要单独复查 NVIDIA 后端，可在命令前设置 IADC_GL=native。

## 补测固定偏差

固定默认起点（距门 1.58 m、横偏 −0.15 m、偏航 +30°）和混合扰动种子 42。在每个有效观测的腕部光学坐标中叠加固定偏差，独立对比每个方向。这是测量偏差敏感性试验，不能代表完整的相机标定误差分布。

|右 / 下 / 前 偏差 (mm)|控制器状态|独立验收|实际停靠横偏 (mm)|末端误差 (mm)|连续双指接触 (ms)|
|---|---|---|---:|---:|---:|
"""
for x in b:
    report+=f"|{x['right_mm']} / {x['down_mm']} / {x['forward_mm']}|{x['mode']}|{x['outcome']}|{fmt(x['park_side_mm'])}|{fmt(x['tcp_error_mm'])}|{x['contact_ms']}|\n"
report+=f"""
在 8 个非零偏差条件下，有 {sum(x['mode']=='hold' and x['outcome']!='通过' for x in b[1:])} 个进入夹持状态但未通过独立验收。表中缺失的末端误差表示未进入夹持状态。零均值噪声可以通过多帧平均减弱，固定偏差会保留下来。双指碰到手柄只能说明发生了接触，不能单独验证夹持位置、夹持力或带载稳定性。

## 建议的开发顺序

1. 先补充参数化试验，覆盖固定偏差、低摩擦、把手直径和不同安装高度，分别记录停靠、接触、位置和带载结果。
2. 接入基于图像或深度的握点和门面法向估计，沿用带时间戳的 Observation 接口，替换依赖仿真真值的相机和机身位姿。伸臂期间增加近距离复核。
3. 回放前比较当前站位和记录的 park_xyz_quat。跨站位使用相对把手的位姿重新求解，避免原样套用关节角。
4. 如果目标是开门，先测按压角、手柄反力、夹持滑移和锁舌释放，再做门扇运动与底盘协同。驻车焊接约束下测得的位移不代表实车抗扰能力。

## 在 Spark 上复现

在 /home/admin/haomeng/IADC-Dog 目录运行。原始项目位于 IADC-MuJoCo-1.0 子目录。运行 all 会更新日志与 CSV。

```bash
bash run-spark.sh check
bash run-spark.sh all
DISPLAY=:2 bash run-spark.sh ui
.venv/bin/python summarize_spark.py
```

有桌面显示时运行 bash run-spark.sh demo。纯 SSH 会话若未设置 DISPLAY，可在已验证的 Spark 图形会话中使用 DISPLAY=:2 bash run-spark.sh demo。窗口出现在 Spark 桌面。
"""
(root/'项目分析.md').write_text(report,encoding='utf-8')
print(report[report.index('## Spark 实测'):report.index('## 建议的开发顺序')])
