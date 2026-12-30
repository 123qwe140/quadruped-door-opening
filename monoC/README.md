# Spark 单目三门走廊仿真
## 最终版

使用同一颗固定腕部相机的较大成像范围。单帧输入 1200 × 720 RGB，旋正后增加上下视野。找门与定位使用中央区域，近接触阶段使用完整图像。既有模型和焦距不变。没有增加深度或第二个视角。单时刻双指接触检查改为观察持续夹持、实际解锁、丢失接触的最长时间（不超过 20 ms）。保持接触力保护。下压阶段四帧中至少两帧能看见把手特征。

```sh
cd /home/admin/haomeng/IADC-Dog
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export RESULTS_DIR=monoC/replay_wide
.venv/bin/python -u monoC/wide.py 100 6 3000 > monoC/replay_wide.log 2>&1
.venv/bin/python monoC/wide_report.py
```

最终独立测试记录位于 wide100/summary.json，编号 3000 至 3099。optics/ 保存了上一轮四次中止的复测。原来三次下压后把手在画面下缘消失，一次在检查时刻丢失了瞬时接触。改变可见范围和夹持判断后，四次均已通过。不同批次使用不同随机种子，不能把批次间差异解释为只改变镜头产生的提升。未对真实镜头的畸变、运动模糊或曝光做验收。

## 早期版本和场景说明

在 IADC-Dog 项目根目录执行。依赖已有的虚拟环境、门体控制器和 wrist32.onnx。全部运算在 Spark 上运行，不需要浏览器。原网页保持原样。

```sh
cd /home/admin/haomeng/IADC-Dog
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
export RESULTS_DIR=monoC/replay
.venv/bin/python -u monoC/extended.py 100 6 2000 > monoC/replay.log 2>&1
.venv/bin/python monoC/report.py
```

## 实验记录

- benchmark/summary.json 为初版 trial.py 的 100 组实验，编号 1000 至 1099。两例中止，1012 下压后把手被遮挡，1096 初始闭门置信度不足。validation/ 保留这两例在改进后的回归记录。改进版使用连续四次下压观察和实际夹持、解锁状态。初始判断不明确时，另取九帧复查。初版结果保持不变。
- holdout/summary.json 为改进版 extended.py 的独立测试汇总。编号 2000 至 2099，normal_*.json 是逐次结果。报告中各项统计依次为最小值、均值、第 95 百分位、最大值，按完成通行样本统计。时间为仿真秒。前两次保留腕部相机原图。额外六次故障注入单独统计。仿真中止不代表实机安全停车验证。
- hall.py 创建三处已知门位。下压式门有可碰撞门扇、被动铰链和门锁。另外两个为带球形把手、推杆的静态干扰门面。随机改变目标所在门位、机器狗出发距离和航向、横向偏差、把手位置和杂物间距。两侧有可碰撞柜体和圆桶，通道可通行。未实现任意障碍物绕行。
- 只渲染一个 960 × 720 腕部 RGB 视角。机械臂摆动获取五个视角，用已知墙面和相机位姿投影，按面板颜色和把手轮廓选门。navigate.py 驱动轮子靠近，途中复查目标。近距离用颜色分割、ONNX 分类和多视角轮廓拟合估计握点。下压、推门和通过时检查画面。起点设置之后未瞬移或重置。
- 使用仿真真值辅助相机位姿、底盘定位、已知门位、机械臂运动、接触状态与开度反馈。把手真值仅在估计后用于误差评分。动作使用参考轨迹与物理反馈，非全程视觉伺服。只能验证当前受控场景，不代表真实环境泛化能力。
