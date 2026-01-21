import subprocess
from pathlib import Path
from typing import Optional
from packaging.version import Version


def get_git_version(cwd: Optional[Path] = None) -> str:
    """
    Get git commit hash.

    Args:
        cwd: Working directory for git command. If None, uses current directory.

    Returns:
        Git commit hash or "unknown" if git is not available.
    """
    try:
        git_version = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=cwd,
                stderr=subprocess.DEVNULL,
            )
            .decode("ascii")
            .strip()
        )
        return git_version
    except Exception:
        return "unknown"


def get_torch_version(version) -> str:
    local_scheme = []
    if version.short_node:
        local_scheme.append(version.short_node)
    if version.node_date and version.dirty:
        date_str = version.node_date.strftime("%Y%m%d")
        local_scheme.append(f"d{date_str}")

    try:
        import torch

        ver = Version(torch.__version__)

        local_scheme.append(f"torch{ver.major}.{ver.minor}")

        return ".".join(local_scheme)
    except Exception:
        local_scheme.append("torch-unknown")
        return ".".join(local_scheme)
