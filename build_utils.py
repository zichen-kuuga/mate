"""Build utilities for version management and git operations."""

import subprocess
from pathlib import Path
from typing import Optional


def get_git_version(cwd: Optional[Path] = None) -> str:
    """Get git commit hash (full).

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


def get_git_short_commit(cwd: Optional[Path] = None) -> Optional[str]:
    """Get short git commit hash (7 characters).

    Args:
        cwd: Working directory for git command. If None, uses current directory.

    Returns:
        Short commit hash (e.g., "g40c8139") or None if git is not available.
    """
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=cwd,
                stderr=subprocess.DEVNULL,
            )
            .decode("ascii")
            .strip()
        )
        return f"g{commit}"
    except Exception:
        return None


def get_torch_version_suffix() -> str:
    """Get torch version suffix for wheel name.

    Returns:
        Torch version string like "torch2.7" or "torch-unknown".
    """
    try:
        import torch

        ver = torch.__version__.split("+")[0]  # Remove local version if present
        major, minor = ver.split(".")[:2]
        return f"torch{major}.{minor}"
    except Exception:
        return "torch-unknown"


def build_version_string(
    base_version: str,
    cwd: Optional[Path] = None,
    dev_suffix: str = "",
    local_version: Optional[str] = None,
) -> tuple[str, str]:
    """Build full version string with git and torch info.

    Args:
        base_version: Base version from version.txt (e.g., "0.1.2")
        cwd: Working directory for git commands
        dev_suffix: Optional dev release suffix (e.g., "1" for .dev1)
        local_version: Optional additional local version string

    Returns:
        Tuple of (full_version, git_version)
        - full_version: e.g., "0.1.2+g40c8139.torch2.7"
        - git_version: full git commit hash
    """
    version = base_version

    # Add dev suffix if specified
    if dev_suffix:
        version = f"{version}.dev{dev_suffix}"

    # Get git version (full hash for metadata)
    git_version = get_git_version(cwd=cwd)

    # Get short commit hash for version string
    short_commit = get_git_short_commit(cwd=cwd)

    # Build local version parts (use '.' as separator per PEP 440)
    local_parts = []

    # Add commit id if available
    if short_commit:
        local_parts.append(short_commit)

    # Add torch version
    torch_suffix = get_torch_version_suffix()
    local_parts.append(torch_suffix)

    # Append additional local version suffix if available
    if local_version:
        local_parts.append(local_version)

    # Combine all parts
    if local_parts:
        local_version_str = ".".join(local_parts)
        version = f"{version}+{local_version_str}"

    return version, git_version
