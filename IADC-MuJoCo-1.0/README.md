# IADC 实验室 MuJoCo 仿真交接包

IADC 1.0 · 双画面演示与驻车示教版。B2-W、PiPER-L 和 AGX 双指夹爪。场景为实验室平地门口，把手高约 1.020 m，主门锁止。只运行离线仿真，包含模拟视觉与故障注入。没有真机驱动、ROS 2、现场相机识别或实际开门动作。

## 运行

先完整解压，进入本 README 所在目录。保留 IADC 与 lab 的相对位置。原环境为 macOS、Python 3.13.7、MuJoCo 4.1.0。requirements.txt 记录原环境版本，需另外安装依赖。若已有匹配环境可直接运行最后两行。

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
python3.13 start.py --check
python3.13 start.py
```

在 Mac 创建好上述环境后也可用「启动IADC实验室.command」。界面需要支持 GLFW 和 OpenGL 的桌面会话。在其他系统可使用 Python 直接启动。Windows PowerShell 下依次执行以下命令。启动器优先使用解压目录下的 .venv，否则使用当前解释器。

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
py -3.13 start.py --check
py -3.13 start.py
```

Linux 或缺少中文字体时，将环境变量 LAB_FONT 设为本机可读的中文字体文件路径。无显示器的 agent 可只运行单元测试。其他系统未在本次打包时实测。

## 复现与接手

1. 先看 [IADC 操作说明](IADC/使用说明.md)。首次启动默认混合扰动，种子 42。F1 按 H 自动对正，停稳复核后切入 F3。按 G 可另行演示全自动抓取。演示、手动示教和轨迹回放中都可按 1 到 5 切镜头、6 跟随、C 开关双画面，点击小窗交换腕部与外部视角。
2. F3 手调六轴和夹爪，F4 微调末端。按 P 记录每个点，F5 保存轨迹。示教页按 R 恢复驻车时的快照，回车回放。驻车采用仿真约束，夹持点会同时记下反馈开度和闭合目标。实机稳定性和夹持力尚未验证。
3. IADC/app.py、studio.py 负责窗口和交权。scene.py 根据 dimensions.json 和 lab 中的资源动态生成 MJCF。simulation.py 负责控制和保护。pendant.py、grasp_teaching.py 负责示教与夹持复核。vision.py、channel.py 提供模拟观测。工程只随附 IADC 使用的模型组合，其他设备条目来自原设备目录。
4. 单元测试覆盖 33 项。在图形会话执行 `python start.py --check-ui ui-check` 可用隐藏窗口检查操作与回放，输出截图至 ui-check。这里的 python 指已经安装依赖的解释器。IADC 内两份验收 CSV 为历史仿真记录。
5. 首次保存会在本目录下建立「示教记录/IADC」。原机个人记录、虚拟环境、旧版备份均未打包。模型许可文件见 lab/source。交接 ZIP 中的 SHA256SUMS 可用于逐文件校验，例如在 macOS 执行 `shasum -a 256 -c SHA256SUMS`。
