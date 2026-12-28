"""Windows CUDA installer. Uses only the standard library before creating .venv."""

import os
import platform
import re
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv"
PYTHON = ENV / "Scripts" / "python.exe"

# CUDA versions shipped by the official PyTorch Windows builds.
BUILDS = {
    "cu128": ("2.8.0", "0.23.0"),
    "cu126": ("2.8.0", "0.23.0"),
    "cu118": ("2.7.1", "0.22.1"),
}


def choose_build(header, capability):
    match = re.search(r"CUDA Version\s*:\s*(\d+)\.(\d+)", header)
    if not match:
        raise ValueError(
            "No CUDA version reported by nvidia-smi. Check the NVIDIA driver."
        )
    maximum = tuple(map(int, match.groups()))
    if capability < (5, 0):
        raise ValueError("This GPU is too old for the supported wheels. Use CPU mode.")
    if capability >= (10, 0) and maximum < (12, 8):
        raise ValueError("This GPU needs a driver supporting CUDA 12.8 or newer.")
    if maximum >= (12, 8) and capability >= (7, 5):
        return "cu128"
    if maximum >= (12, 6):
        return "cu126"
    if maximum >= (11, 8):
        return "cu118"
    raise ValueError("Update the NVIDIA driver to support at least CUDA 11.8.")


def detect():
    smi = (
        Path(os.environ.get("SystemRoot", r"C:\Windows"))
        / "System32"
        / "nvidia-smi.exe"
    )
    command = str(smi) if smi.exists() else "nvidia-smi.exe"

    def query(*args):
        return subprocess.check_output(
            [command, *args], text=True, errors="replace", timeout=30
        )

    try:
        header = query()
        gpu = query(
            "--query-gpu=driver_version,compute_cap,name", "--format=csv,noheader"
        ).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            "Cannot query nvidia-smi. Check the NVIDIA GPU and update its driver."
        ) from exc
    if not gpu or "," not in gpu:
        raise ValueError("No NVIDIA GPU detected.")
    driver, capability, name = gpu.splitlines()[0].split(",", 2)
    print(
        f"GPU 0: {name.strip()} | driver {driver} | compute capability {capability.strip()}"
    )
    return choose_build(header, tuple(map(int, capability.strip().split("."))))


def check_python():
    if (
        sys.version_info[:3] != (3, 10, 6)
        or struct.calcsize("P") != 8
        or platform.python_implementation() != "CPython"
    ):
        raise RuntimeError(
            f"Found {sys.executable} ({platform.python_version()}). "
            "Install 64-bit CPython 3.10.6. If .venv uses a different interpreter, "
            "rename it first or use a fresh checkout."
        )


def prepare_env():
    if not ENV.exists():
        print("Creating .venv with Python 3.10.6 ...", flush=True)
        subprocess.run([sys.executable, "-I", "-m", "venv", str(ENV)], check=True)
    if not (ENV / "pyvenv.cfg").is_file() or not PYTHON.is_file():
        raise RuntimeError(
            "Incomplete .venv. Rename it and retry. Existing files have been preserved."
        )
    subprocess.run(
        [
            str(PYTHON),
            "-I",
            "-c",
            "import sys, struct; assert sys.prefix != sys.base_prefix and sys.version_info[:3] == (3,10,6) and struct.calcsize('P') == 8",
        ],
        check=True,
    )


def install(build):
    torch, vision = BUILDS[build]
    pip = [str(PYTHON), "-I", "-m", "pip", "--disable-pip-version-check"]
    wheel_dir = ROOT / "wheels-cuda" / build
    local = ["--no-index", "--find-links", str(wheel_dir)] if wheel_dir.is_dir() else []
    if local:
        print(f"Using offline packages from {wheel_dir}", flush=True)
    else:
        subprocess.run([*pip, "install", "--upgrade", "pip"], check=True)
    subprocess.run(
        [*pip, "install", *local, "-r", str(ROOT / "requirements.txt")], check=True
    )
    source = local or ["--extra-index-url", f"https://download.pytorch.org/whl/{build}"]
    subprocess.run(
        [
            *pip,
            "install",
            *source,
            f"torch=={torch}+{build}",
            f"torchvision=={vision}+{build}",
            "segment-anything==1.0",
        ],
        check=True,
    )
    subprocess.run([*pip, "check"], check=True)


def verify():
    subprocess.run(
        [
            str(PYTHON),
            "-I",
            "-c",
            """
from PySide6 import QtWidgets
import torch, torchvision, segment_anything
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Check your driver and PyTorch installation.")
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda, torch.cuda.get_device_name(0))
boxes = torch.tensor([[0.,0.,10.,10.]], device="cuda")
scores = torch.ones(1, device="cuda")
if torchvision.ops.nms(boxes, scores, .5).tolist() != [0]:
    raise SystemExit("Torchvision GPU verification failed.")
torch.cuda.synchronize()
""",
        ],
        check=True,
    )


def main():
    check_python()
    build = detect()
    print(f"Selected {build} with PyTorch {BUILDS[build][0]}", flush=True)
    prepare_env()
    install(build)
    verify()
    print(
        "CUDA and SAM ready. Open Start.cmd and choose Panel only to test your checkpoint."
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"CUDA setup failed: {exc}", file=sys.stderr)
        sys.exit(1)
