# 单目开门升级实验

本目录属于 Spark 项目 IADC-Dog。原网页服务未改，使用项目根目录的虚拟环境、monoC 夹具以及物理控制器。复现实验时在项目根目录运行。

```sh
cd /home/admin/haomeng/IADC-Dog
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=.:monoY:monoC MUJOCO_GL=egl RESULTS_DIR=monoY/replay
.venv/bin/python monoY/shift_run.py 100 7 12000 > monoY/replay.log 2>&1
.venv/bin/python monoY/report.py
.venv/bin/python monoY/fresh_eval.py
```

## 文件与方法

- 最终控制入口 shift_run.py，使用 free_eye.py、free_chase.py、fixture.py、detector.py、patches.py。单颗腕部 RGB，原始 1200 × 720，中心裁剪用于搜索、深度与定位。仅额外检查时使用完整幅面。早期 eval_run.py 和 free_run.py 是对照开发版本。
- GB10 上用 PyTorch 和 Ultralytics 8.3.200 训练 YOLOv8n。fit.py 训练基础权重，retrain.py 对细长提案纵向放大后再训练。最终 bay3.onnx 和 bay3.pt。RGB 金色候选切片经 YOLO 输出检测框和类别，再按框匹配候选，按原分辨率细化轮廓。近处沿用 wrist32.onnx 复核及初始开闭状态分类。
- metric.npz 为单目目标深度 MLP，使用归一化形状、图像位置与尺度特征校正已知尺寸的透视估计。输入只来自单帧，输出估计把手中心沿光轴距离。只给下压式把手测距，不生成全图深度。先用它筛选目标和估计搜索范围，再将面板两侧边缘投影成三维门位。接近阶段不断复测并调节底盘。接近后从多视角拟合圆杆的初始握点。
- 伸臂时每 100 毫秒尝试测量末端轮廓，结合图像雅可比矩阵修正横向和高度，视角过斜或超出画面时拒绝更新。微小偏差设死区。下压及过门依靠参考轨迹、力反馈与阶段性 RGB 检查，不是全程视觉伺服。
## 验证范围及边界

- 只用仿真真值做训练标注、建场、底层物理、安全检查和评估。仍用模拟底盘位姿作为理想里程计，读取关节位置做正运动学，并使用仿真接触信号。铰链角和锁状态仍参与物理与保护检查。推门力补偿使用规划角度及夹爪反馈。未读取目标门的真实门位或握点作为运动指令。门位索引和真实误差在评测中记录。已知门宽 0.90 m、标准下压杆尺寸、平面朝向及推门方向。依赖特定门板和把手颜色。未训练任意材质和复杂遮挡。
- final/summary.json 为正式测试。统计数组依次为均值、中位数、第 95 百分位、最大值。常规指标取完成通行的试验。normal_12000 至 12099 是独立场景。相对原场景门墙增加 X 正负 32 cm、Y 正负 39 cm 以内的随机整体平移。半数为较远、偏离目标通道的起点。左右两个干扰门面是静态模型，只有目标门可开启。计时为仿真时间。
- bias_on 和 bias_off 各十次，在视觉锁定后人为给握点估计增加横向 5 mm、高度负 6 mm 的偏差，验证视觉伺服。不是移动真实门把手。故障注入另有七次，停止仿真不等同于真实机器人安全制动。
- fresh.log 记录全新渲染的候选切片验证，类别依次为背景、下压式、球形、推杆。检测框需与候选中心匹配，统计为候选分类表现，未计算整帧 mAP 或召回率。测距误差为按真实光轴距离归一化的绝对误差。检测与深度结果仅代表同类合成场景。
