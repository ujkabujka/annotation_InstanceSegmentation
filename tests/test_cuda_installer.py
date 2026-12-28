import subprocess

import pytest

import install_cuda as setup


@pytest.mark.parametrize(
    "version,cap,expected",
    [
        ("13.0", (12, 0), "cu128"),
        ("12.8", (8, 6), "cu128"),
        ("12.8", (6, 1), "cu126"),
        ("12.6", (8, 0), "cu126"),
        ("12.5", (8, 9), "cu118"),
        ("11.8", (7, 5), "cu118"),
    ],
)
def test_detect(monkeypatch, version, cap, expected):
    responses = iter(
        [
            f"| Driver Version: 580.00  CUDA Version: {version} |",
            f"580.00, {cap[0]}.{cap[1]}, Example GPU",
        ]
    )
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: next(responses))
    assert setup.detect() == expected


@pytest.mark.parametrize(
    "version,cap",
    [("N/A", (8, 0)), ("11.7", (7, 5)), ("12.6", (12, 0)), ("12.8", (3, 0))],
)
def test_no_supported_build(version, cap):
    with pytest.raises(ValueError):
        setup.choose_build("CUDA Version: " + version, cap)


def test_missing_driver(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(subprocess, "check_output", missing)
    with pytest.raises(RuntimeError, match="nvidia-smi"):
        setup.detect()


def test_preserve_incomplete_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "ENV", tmp_path)
    marker = tmp_path / "keep"
    marker.write_text("original")
    with pytest.raises(RuntimeError, match="Incomplete"):
        setup.prepare_env()
    assert marker.read_text() == "original"


@pytest.mark.parametrize("offline", [True, False])
def test_install_commands(tmp_path, monkeypatch, offline):
    monkeypatch.setattr(setup, "ROOT", tmp_path)
    if offline:
        (tmp_path / "wheels-cuda" / "cu128").mkdir(parents=True)
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda args, check: calls.append(args))
    setup.install("cu128")
    assert calls[-1][-1] == "check"
    assert all(cmd[0] == str(setup.PYTHON) for cmd in calls)
    assert all(("--no-index" in cmd) == offline for cmd in calls[:-1])
    assert calls[-2][-3:] == [
        "torch==2.8.0+cu128",
        "torchvision==0.23.0+cu128",
        "segment-anything==1.0",
    ]


def test_wrong_version(monkeypatch):
    monkeypatch.setattr(setup.sys, "version_info", (3, 12, 0))
    with pytest.raises(RuntimeError, match="3.10.6"):
        setup.check_python()
