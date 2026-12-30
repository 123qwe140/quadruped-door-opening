"""IADC 1.0 offline entry. Environment installation is a separate, explicit step."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="IADC 1.0 · MuJoCo 离线实验室")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="运行无窗口回归测试")
    mode.add_argument("--check-ui", type=Path, metavar="DIR", help="窗口回归与截图目录")
    args = parser.parse_args()
    local = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python = str(local) if local.is_file() else sys.executable
    command = [python, "-B", "-X", "utf8"]
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    if args.check:
        command.extend(["-m", "unittest", "discover", "-s", "IADC"])
    else:
        if sys.platform.startswith("linux") and not env.get("LAB_FONT"):
            for font in (
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            ):
                if Path(font).is_file():
                    env["LAB_FONT"] = font
                    break
            else:
                parser.error("请设置 LAB_FONT 为中文字体路径，或用 --check 做无窗口自检")
        command.append("IADC/app.py")
        if args.check_ui:
            command.extend(["--check-ui", str(args.check_ui.resolve())])
    return subprocess.run(command, cwd=ROOT, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
