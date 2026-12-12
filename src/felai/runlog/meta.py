"""各runに付ける再現性メタデータ（プロトコル §15）の収集。"""
import hashlib
import importlib.metadata as md
import platform
import re
import subprocess
from datetime import datetime, timezone


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def git_commit():
    sha = _run(["git", "rev-parse", "HEAD"])
    dirty = _run(["git", "status", "--porcelain"])
    return (sha or "uncommitted") + ("-dirty" if dirty else "")


def pkg_version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def swap_used_mb():
    out = _run(["sysctl", "vm.swapusage"])
    m = re.search(r"used = ([\d.]+)M", out)
    return float(m.group(1)) if m else None


def thermal_state():
    """pmset -g therm の要約。警告が無ければ 'nominal'。"""
    out = _run(["pmset", "-g", "therm"])
    if not out:
        return None
    if "No thermal warning level has been recorded" in out and "No performance warning level" in out:
        return "nominal"
    return " / ".join(l.strip() for l in out.splitlines() if l.strip())


def prompt_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def base_meta():
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python_version": platform.python_version(),
        "macOS_version": platform.mac_ver()[0],
        "mlx_version": pkg_version("mlx"),
        "mlx_lm_version": pkg_version("mlx-lm"),
        # M6は macmon 0.8.2 非対応、powermetrics は sudo 必須のため、電力は現状取得不能（2026-09-23）
        "energy_Wh": None,
        "energy_note": "unavailable: macmon 0.8.2 unsupported on M6; powermetrics requires sudo",
    }
