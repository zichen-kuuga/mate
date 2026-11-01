#!/usr/bin/env python3
from __future__ import annotations

import argparse
import configparser
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Sequence
from urllib.parse import urlsplit

import yaml


class ExportError(RuntimeError):
    """Raised when the public export cannot be completed safely."""


@dataclass(frozen=True)
class PublicRepoConfig:
    url: str
    branch: str


@dataclass(frozen=True)
class CommitConfig:
    author_name: str
    author_email: str
    message: str


@dataclass(frozen=True)
class SubmoduleConfig:
    path: str
    url: str
    branch: str
    commit: str


@dataclass(frozen=True)
class RewriteRule:
    source: str
    target: str


@dataclass(frozen=True)
class ExportConfig:
    public_repo: PublicRepoConfig
    commit: CommitConfig
    submodules: list[SubmoduleConfig]
    drop_paths: list[str]
    text_rewrites: list[RewriteRule]
    deny_patterns: list[str]


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE_REF = "HEAD"
REPORT_SUFFIX = ".export_report.json"
MANDATORY_DROP_PATHS = (
    "internal",
    "3rdparty/asm_render",
    ".ci",
    ".ciConfig.yaml",
    ".mthreads-ci.yml",
    ".mthreads-ci-setup.yml",
    "scripts/ci_test_selector.py",
)
INTERNAL_AGENT_BLOCK_PATH = "AGENTS.md"
INTERNAL_AGENT_BLOCK_START = "<!-- MATE_INTERNAL_ONLY_START -->"
INTERNAL_AGENT_BLOCK_END = "<!-- MATE_INTERNAL_ONLY_END -->"
INTERNAL_PRECOMMIT_BLOCK_PATH = ".pre-commit-config.yaml"
INTERNAL_PRECOMMIT_BLOCK_START = "# MATE_INTERNAL_ONLY_START"
INTERNAL_PRECOMMIT_BLOCK_END = "# MATE_INTERNAL_ONLY_END"
MANDATORY_DENY_PATTERNS = (
    r"sh-code\.mthreads\.com",
    r"sh-moss\.mthreads\.com",
    r"sh-harbor\.mthreads\.com",
    r"/musa/internal/",
    r"MATE_INTERNAL_ONLY_(?:START|END)",
    r"(?i:internal[\\/](?:AGENTS\.md|skills(?:[\\/]|\b)))",
    r"(?i)(?:^|[^A-Za-z0-9_])\.ci(?:[\\/]|[^A-Za-z0-9_]|$)",
    r"(?i)(?:^|[^A-Za-z0-9_])scripts[\\/]ci_test_selector\.py(?:[^A-Za-z0-9_]|$)",
    r"(?i)(?:access_token|api_key|auth_token)=[^&\s\"']+",
)


def _ensure_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ExportError(f"Config field '{field_name}' must be a non-empty string")
    result = value.strip()
    if "\0" in result or any(ord(character) < 32 for character in result):
        raise ExportError(f"Config field '{field_name}' contains control characters")
    return result


def _ensure_list_of_str(value: Any, field_name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ExportError(f"Config field '{field_name}' must be a list of strings")
    return value


def _normalize_relative_path(value: Any, field_name: str) -> str:
    raw = _ensure_str(value, field_name).replace("\\", "/")
    normalized_input = raw.rstrip("/")
    if (
        not normalized_input
        or normalized_input.startswith("/")
        or re.match(r"^[A-Za-z]:", normalized_input)
    ):
        raise ExportError(f"Config field '{field_name}' must be a relative path")
    components = normalized_input.split("/")
    if any(component in {"", ".", ".."} for component in components):
        raise ExportError(f"Config field '{field_name}' contains an unsafe path")
    normalized = PurePosixPath(*components).as_posix()
    if normalized in {"", "."}:
        raise ExportError(f"Config field '{field_name}' must identify a path")
    return normalized


def _ensure_git_token(value: Any, field_name: str) -> str:
    token = _ensure_str(value, field_name)
    if token.startswith("-"):
        raise ExportError(f"Config field '{field_name}' cannot start with '-'")
    return token


def _validate_public_git_url(url: str, field_name: str) -> None:
    if url.startswith("-"):
        raise ExportError(f"Config field '{field_name}' is not a safe Git URL")
    if "://" not in url:
        return
    parsed = urlsplit(url)
    if parsed.query or parsed.fragment:
        raise ExportError(
            f"Config field '{field_name}' must not contain query credentials"
        )
    if parsed.scheme in {"http", "https"} and (
        parsed.username is not None or parsed.password is not None
    ):
        raise ExportError(
            f"Config field '{field_name}' must not contain embedded credentials"
        )


def _is_at_or_below(path: str, parent: str) -> bool:
    return path == parent or path.startswith(f"{parent}/")


def _paths_overlap(left: str, right: str) -> bool:
    return _is_at_or_below(left, right) or _is_at_or_below(right, left)


def _compile_deny_patterns(configured: Sequence[str]) -> list[re.Pattern[str]]:
    pattern_strings = list(dict.fromkeys((*MANDATORY_DENY_PATTERNS, *configured)))
    compiled: list[re.Pattern[str]] = []
    for index, pattern in enumerate(pattern_strings):
        try:
            compiled.append(re.compile(pattern))
        except re.error as exc:
            raise ExportError(f"Invalid deny pattern at index {index}") from exc
    return compiled


def load_config(config_path: Path) -> ExportConfig:
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ExportError(f"Config file not found: {config_path}") from exc
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ExportError(f"Failed to read YAML config: {config_path}") from exc

    if not isinstance(raw, dict):
        raise ExportError("Config root must be a mapping")

    public_repo_raw = raw.get("public_repo")
    if not isinstance(public_repo_raw, dict):
        raise ExportError("Config field 'public_repo' must be a mapping")
    public_url = _ensure_str(public_repo_raw.get("url"), "public_repo.url")
    _validate_public_git_url(public_url, "public_repo.url")
    public_repo = PublicRepoConfig(
        url=public_url,
        branch=_ensure_git_token(
            public_repo_raw.get("branch", "main"), "public_repo.branch"
        ),
    )

    commit_raw = raw.get("commit")
    if not isinstance(commit_raw, dict):
        raise ExportError("Config field 'commit' must be a mapping")
    commit = CommitConfig(
        author_name=_ensure_str(commit_raw.get("author_name"), "commit.author_name"),
        author_email=_ensure_str(commit_raw.get("author_email"), "commit.author_email"),
        message=_ensure_str(commit_raw.get("message"), "commit.message"),
    )

    submodules_raw = raw.get("submodules")
    if not isinstance(submodules_raw, list) or not submodules_raw:
        raise ExportError("Config field 'submodules' must be a non-empty list")
    submodules: list[SubmoduleConfig] = []
    seen_paths: set[str] = set()
    for index, item in enumerate(submodules_raw):
        field = f"submodules[{index}]"
        if not isinstance(item, dict):
            raise ExportError(f"Config field '{field}' must be a mapping")
        submodule_path = _normalize_relative_path(item.get("path"), f"{field}.path")
        if any(
            _paths_overlap(submodule_path, mandatory)
            for mandatory in MANDATORY_DROP_PATHS
        ):
            raise ExportError(
                f"Config field '{field}.path' overlaps a mandatory drop path"
            )
        submodule_url = _ensure_str(item.get("url"), f"{field}.url")
        _validate_public_git_url(submodule_url, f"{field}.url")
        submodule = SubmoduleConfig(
            path=submodule_path,
            url=submodule_url,
            branch=_ensure_git_token(item.get("branch", "main"), f"{field}.branch"),
            commit=_ensure_git_token(item.get("commit"), f"{field}.commit"),
        )
        if submodule.path in seen_paths:
            raise ExportError(f"Duplicate submodule path in config at index {index}")
        seen_paths.add(submodule.path)
        submodules.append(submodule)

    rewrites_raw = raw.get("text_rewrites") or []
    if not isinstance(rewrites_raw, list):
        raise ExportError("Config field 'text_rewrites' must be a list")
    text_rewrites: list[RewriteRule] = []
    for index, item in enumerate(rewrites_raw):
        field = f"text_rewrites[{index}]"
        if not isinstance(item, dict):
            raise ExportError(f"Config field '{field}' must be a mapping")
        text_rewrites.append(
            RewriteRule(
                source=_ensure_str(item.get("from"), f"{field}.from"),
                target=_ensure_str(item.get("to"), f"{field}.to"),
            )
        )

    drop_paths_raw = _ensure_list_of_str(raw.get("drop_paths"), "drop_paths")
    drop_paths = list(
        dict.fromkeys(
            _normalize_relative_path(item, f"drop_paths[{index}]")
            for index, item in enumerate(drop_paths_raw)
        )
    )
    deny_patterns = _ensure_list_of_str(raw.get("deny_patterns"), "deny_patterns")
    _compile_deny_patterns(deny_patterns)

    return ExportConfig(
        public_repo=public_repo,
        commit=commit,
        submodules=submodules,
        drop_paths=drop_paths,
        text_rewrites=text_rewrites,
        deny_patterns=deny_patterns,
    )


def _sanitize_credentials(value: str) -> str:
    return re.sub(
        r"(?i)((?:access_token|api_key|auth_token)=)[^&\s\"']+",
        r"\1<redacted>",
        value,
    )


def _run(
    args: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        args,
        cwd=str(cwd) if cwd else None,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    if check and result.returncode != 0:
        details = result.stderr.strip() or result.stdout.strip()
        details = _sanitize_credentials(details)
        if not details:
            details = f"exit code {result.returncode}"
        executable = Path(args[0]).name if args else "command"
        raise ExportError(f"{executable} command failed: {details}")
    return result


def _remove_path(path: Path) -> bool:
    if not path.exists() and not path.is_symlink():
        return False
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()
    return True


def _report_path_for(output_dir: Path) -> Path:
    return output_dir.parent / f"{output_dir.name}{REPORT_SUFFIX}"


def _git_dirty(repo_root: Path) -> bool:
    result = _run(["git", "-C", str(repo_root), "status", "--short"], check=True)
    return bool(result.stdout.strip())


def _is_github_url(url: str) -> bool:
    if "://" in url:
        try:
            return (urlsplit(url).hostname or "").casefold() == "github.com"
        except ValueError:
            return False
    return bool(re.match(r"^(?:[^/@\s]+@)?github\.com:", url, flags=re.IGNORECASE))


def _validate_source_push_remotes(repo_root: Path) -> None:
    remotes = _run(["git", "-C", str(repo_root), "remote"], check=True)
    for remote in remotes.stdout.splitlines():
        remote = remote.strip()
        if not remote:
            continue
        push_urls = _run(
            [
                "git",
                "-C",
                str(repo_root),
                "remote",
                "get-url",
                "--push",
                "--all",
                remote,
            ],
            check=True,
        )
        if any(_is_github_url(url.strip()) for url in push_urls.stdout.splitlines()):
            raise ExportError(
                "The internal source repository has a GitHub push URL configured; "
                "publish only from a generated export repository"
            )


def _validate_archive_member(member: tarfile.TarInfo) -> None:
    _normalize_relative_path(member.name, "archive member")
    if member.isdev() or member.isfifo():
        raise ExportError("Source archive contains an unsupported special file")
    if member.islnk():
        _normalize_relative_path(member.linkname, "archive hard-link target")


def _archive_source_tree(repo_root: Path, source_ref: str, target_dir: Path) -> None:
    source_ref = _ensure_git_token(source_ref, "source_ref")
    _run(
        [
            "git",
            "-C",
            str(repo_root),
            "rev-parse",
            "--verify",
            f"{source_ref}^{{commit}}",
        ],
        check=True,
    )
    tar_path = target_dir.parent / "source-archive.tar"
    try:
        with tar_path.open("wb") as tar_file:
            archive = subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo_root),
                    "archive",
                    "--format=tar",
                    source_ref,
                ],
                check=False,
                stdout=tar_file,
                stderr=subprocess.PIPE,
                text=False,
            )
        if archive.returncode != 0:
            details = archive.stderr.decode("utf-8", errors="replace").strip()
            raise ExportError(
                f"Failed to archive the source ref: {_sanitize_credentials(details)}"
            )
        with tarfile.open(tar_path) as archive_file:
            for member in archive_file.getmembers():
                _validate_archive_member(member)
            archive_file.extractall(target_dir)
    finally:
        tar_path.unlink(missing_ok=True)


def _iter_tree_entries(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        relative = path.relative_to(root)
        if ".git" in relative.parts:
            continue
        yield path


def _iter_text_files(root: Path) -> Iterable[Path]:
    for path in _iter_tree_entries(root):
        if not path.is_symlink() and path.is_file():
            yield path


def _safe_candidate(root: Path, relative: str) -> Path:
    candidate = root.joinpath(*PurePosixPath(relative).parts)
    try:
        candidate.parent.resolve().relative_to(root.resolve())
    except (OSError, RuntimeError, ValueError) as exc:
        raise ExportError(
            "A configured path traverses outside the export tree"
        ) from exc
    return candidate


def _drop_paths(root: Path, relative_paths: Iterable[str]) -> list[str]:
    dropped: list[str] = []
    for relative in relative_paths:
        candidate = _safe_candidate(root, relative)
        if _remove_path(candidate):
            dropped.append(relative)
    return dropped


def _strip_private_block(
    root: Path,
    *,
    relative_path: str,
    start_marker: str,
    end_marker: str,
    block_label: str,
) -> dict[str, Any]:
    candidate = _safe_candidate(root, relative_path)
    result: dict[str, Any] = {
        "path": relative_path,
        "removed": 0,
    }
    if not candidate.exists():
        return result
    if candidate.is_symlink() or not candidate.is_file():
        raise ExportError(f"{relative_path} must be a regular file for public export")

    try:
        original = candidate.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise ExportError(f"Failed to read {relative_path} for public export") from exc

    start_occurrences = original.count(start_marker)
    end_occurrences = original.count(end_marker)
    if start_occurrences == 0 and end_occurrences == 0:
        return result

    lines = original.splitlines(keepends=True)
    start_lines = [
        index for index, line in enumerate(lines) if line.strip() == start_marker
    ]
    end_lines = [
        index for index, line in enumerate(lines) if line.strip() == end_marker
    ]
    if (
        start_occurrences != 1
        or end_occurrences != 1
        or len(start_lines) != 1
        or len(end_lines) != 1
        or start_lines[0] >= end_lines[0]
    ):
        raise ExportError(
            f"{relative_path} contains a malformed private {block_label} block"
        )

    updated = "".join(lines[: start_lines[0]] + lines[end_lines[0] + 1 :])
    try:
        candidate.write_text(updated, encoding="utf-8")
    except OSError as exc:
        raise ExportError(
            f"Failed to sanitize {relative_path} for public export"
        ) from exc
    result["removed"] = 1
    return result


def _strip_internal_agent_block(root: Path) -> dict[str, Any]:
    return _strip_private_block(
        root,
        relative_path=INTERNAL_AGENT_BLOCK_PATH,
        start_marker=INTERNAL_AGENT_BLOCK_START,
        end_marker=INTERNAL_AGENT_BLOCK_END,
        block_label="agent",
    )


def _strip_internal_precommit_block(root: Path) -> dict[str, Any]:
    return _strip_private_block(
        root,
        relative_path=INTERNAL_PRECOMMIT_BLOCK_PATH,
        start_marker=INTERNAL_PRECOMMIT_BLOCK_START,
        end_marker=INTERNAL_PRECOMMIT_BLOCK_END,
        block_label="pre-commit",
    )


def _apply_text_rewrites(
    root: Path, rewrites: list[RewriteRule]
) -> list[dict[str, Any]]:
    replacements: list[dict[str, Any]] = []
    if not rewrites:
        return replacements

    for path in _iter_text_files(root):
        try:
            original = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        updated = original
        changed_rules: list[dict[str, int]] = []
        for index, rewrite in enumerate(rewrites):
            occurrences = updated.count(rewrite.source)
            if not occurrences:
                continue
            updated = updated.replace(rewrite.source, rewrite.target)
            changed_rules.append({"rule_index": index, "count": occurrences})
        if updated != original:
            path.write_text(updated, encoding="utf-8")
            replacements.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "rules": changed_rules,
                }
            )
    return replacements


def _pattern_hits(
    value: str,
    patterns: Sequence[re.Pattern[str]],
    *,
    kind: str,
    path: str,
    line: int | None = None,
) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for pattern_index, pattern in enumerate(patterns):
        if pattern.search(value):
            hit: dict[str, Any] = {
                "kind": kind,
                "path": path,
                "pattern_index": pattern_index,
                "redacted": True,
            }
            if line is not None:
                hit["line"] = line
            hits.append(hit)
    return hits


def _symlink_is_safe(path: Path, root: Path, target: str) -> bool:
    if os.path.isabs(target) or re.match(r"^[A-Za-z]:", target):
        return False
    try:
        relative = (path.parent / target).resolve().relative_to(root.resolve())
    except (OSError, RuntimeError, ValueError):
        return False
    return bool(relative.parts) and relative.parts[0] != ".git"


def _scan_entry(
    path: Path,
    root: Path,
    relative: str,
    patterns: Sequence[re.Pattern[str]],
) -> list[dict[str, Any]]:
    hits = _pattern_hits(relative, patterns, kind="filename", path=relative)
    if path.is_symlink():
        target = os.readlink(path)
        hits.extend(
            _pattern_hits(
                target,
                patterns,
                kind="symlink_target",
                path=relative,
            )
        )
        if not _symlink_is_safe(path, root, target):
            hits.append(
                {
                    "kind": "unsafe_symlink",
                    "path": relative,
                    "redacted": True,
                }
            )
        return hits
    if not path.is_file():
        return hits

    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return hits
    content_kind = "gitmodules" if relative == ".gitmodules" else "file"
    for line_number, line in enumerate(content.splitlines(), start=1):
        hits.extend(
            _pattern_hits(
                line,
                patterns,
                kind=content_kind,
                path=relative,
                line=line_number,
            )
        )
    return hits


def _scan_tree(
    root: Path,
    patterns: Sequence[re.Pattern[str]],
    tracked_paths: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    if tracked_paths is None:
        entries = (
            (path, path.relative_to(root).as_posix())
            for path in _iter_tree_entries(root)
        )
    else:
        entries = (
            (root.joinpath(*PurePosixPath(relative).parts), relative)
            for relative in tracked_paths
        )
    for path, relative in entries:
        hits.extend(_scan_entry(path, root, relative, patterns))
    return hits


def _scan_snapshot(root: Path, deny_patterns: Sequence[str]) -> list[dict[str, Any]]:
    return _scan_tree(root, _compile_deny_patterns(deny_patterns))


def _tracked_paths(repo_root: Path) -> list[str]:
    result = _run(["git", "-C", str(repo_root), "ls-files", "-z"], check=True)
    return [entry for entry in result.stdout.split("\0") if entry]


def _scan_output_repo(
    repo_root: Path, deny_patterns: Sequence[str]
) -> list[dict[str, Any]]:
    patterns = _compile_deny_patterns(deny_patterns)
    hits = _scan_tree(repo_root, patterns, _tracked_paths(repo_root))
    remote_output = _run(
        ["git", "-C", str(repo_root), "remote", "-v"], check=True
    ).stdout
    for line_number, line in enumerate(remote_output.splitlines(), start=1):
        hits.extend(
            _pattern_hits(
                line,
                patterns,
                kind="remote",
                path="git remote -v",
                line=line_number,
            )
        )
    return hits


def _scan_config_targets(
    config: ExportConfig, patterns: Sequence[re.Pattern[str]]
) -> list[dict[str, Any]]:
    values: list[tuple[str, str]] = [
        ("public_repo.url", config.public_repo.url),
        *(
            (f"submodules[{index}].url", submodule.url)
            for index, submodule in enumerate(config.submodules)
        ),
        *(
            (f"text_rewrites[{index}].to", rewrite.target)
            for index, rewrite in enumerate(config.text_rewrites)
        ),
    ]
    hits: list[dict[str, Any]] = []
    for field_name, value in values:
        hits.extend(_pattern_hits(value, patterns, kind="config", path=field_name))
    return hits


def _assert_mandatory_paths_absent(repo_root: Path) -> None:
    for tracked in _tracked_paths(repo_root):
        if any(
            _is_at_or_below(tracked, mandatory) for mandatory in MANDATORY_DROP_PATHS
        ):
            raise ExportError("A mandatory private path is tracked in the output")


def _fetch_public_base(public_repo: PublicRepoConfig, base_repo: Path) -> str:
    _run(["git", "init", "-q", "-b", public_repo.branch, str(base_repo)], check=True)
    _run(
        ["git", "-C", str(base_repo), "remote", "add", "origin", public_repo.url],
        check=True,
    )
    _run(
        [
            "git",
            "-C",
            str(base_repo),
            "fetch",
            "--depth=1",
            "origin",
            public_repo.branch,
        ],
        check=True,
    )
    head = _run(
        ["git", "-C", str(base_repo), "rev-parse", f"origin/{public_repo.branch}"],
        check=True,
    ).stdout.strip()
    _run(["git", "-C", str(base_repo), "reset", "--hard", head], check=True)
    return head


def _validate_remote_commit(remote_url: str, commit: str) -> None:
    with tempfile.TemporaryDirectory(
        prefix="mate-public-export-submodule-"
    ) as temp_dir:
        temp_repo = Path(temp_dir) / "validate-repo"
        _run(["git", "init", "-q", str(temp_repo)], check=True)
        _run(
            ["git", "-C", str(temp_repo), "remote", "add", "origin", remote_url],
            check=True,
        )
        result = _run(
            [
                "git",
                "-C",
                str(temp_repo),
                "-c",
                "protocol.file.allow=always",
                "fetch",
                "--depth=1",
                "origin",
                commit,
            ],
            check=False,
        )
    if result.returncode != 0:
        raise ExportError("Failed to fetch the configured public submodule commit")


def _ensure_directory(path: Path) -> None:
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        _remove_path(path)
    path.mkdir(parents=True, exist_ok=True)


def _prepare_destination_parent(base_dir: Path, relative: str) -> None:
    current = base_dir
    for component in PurePosixPath(relative).parts[:-1]:
        current = current / component
        _ensure_directory(current)


def _overlay_snapshot(base_dir: Path, snapshot_dir: Path) -> list[str]:
    deleted_public_only: list[str] = []
    existing_tracked = _tracked_paths(base_dir)

    for relative in existing_tracked:
        source = snapshot_dir.joinpath(*PurePosixPath(relative).parts)
        if not source.exists() and not source.is_symlink():
            _run(
                ["git", "-C", str(base_dir), "rm", "-r", "-f", "--", relative],
                check=False,
            )
            deleted_public_only.append(relative)

    for path in _iter_tree_entries(snapshot_dir):
        relative = path.relative_to(snapshot_dir).as_posix()
        destination = base_dir.joinpath(*PurePosixPath(relative).parts)
        _prepare_destination_parent(base_dir, relative)
        if path.is_symlink():
            _remove_path(destination)
            os.symlink(os.readlink(path), destination)
        elif path.is_dir():
            _ensure_directory(destination)
        else:
            if destination.is_symlink() or destination.is_dir():
                _remove_path(destination)
            shutil.copy2(path, destination)

    return deleted_public_only


def _filter_deleted_public_only_paths(
    deleted_paths: list[str], submodules: list[SubmoduleConfig]
) -> list[str]:
    excluded = {".gitmodules", *(submodule.path for submodule in submodules)}
    return [path for path in deleted_paths if path not in excluded]


def _replace_submodules(output_dir: Path, submodules: list[SubmoduleConfig]) -> None:
    _remove_path(output_dir / ".gitmodules")
    (output_dir / ".gitmodules").write_text("", encoding="utf-8")
    for submodule in submodules:
        submodule_path = _safe_candidate(output_dir, submodule.path)
        _remove_path(submodule_path)
        _prepare_destination_parent(output_dir, submodule.path)
        _validate_remote_commit(submodule.url, submodule.commit)
        _run(
            [
                "git",
                "-C",
                str(output_dir),
                "-c",
                "protocol.file.allow=always",
                "submodule",
                "add",
                "-b",
                submodule.branch,
                submodule.url,
                submodule.path,
            ],
            check=True,
        )
        _run(
            [
                "git",
                "-C",
                str(submodule_path),
                "-c",
                "protocol.file.allow=always",
                "fetch",
                "--depth=1",
                "origin",
                submodule.commit,
            ],
            check=True,
        )
        _run(
            [
                "git",
                "-C",
                str(submodule_path),
                "checkout",
                "--detach",
                submodule.commit,
            ],
            check=True,
        )
        _run(
            ["git", "-C", str(output_dir), "add", ".gitmodules", submodule.path],
            check=True,
        )


def _parse_gitmodules(repo_root: Path) -> dict[str, dict[str, str]]:
    gitmodules = repo_root / ".gitmodules"
    if not gitmodules.exists():
        return {}
    parser = configparser.ConfigParser(interpolation=None)
    try:
        parser.read(gitmodules, encoding="utf-8")
    except (configparser.Error, OSError, UnicodeError) as exc:
        raise ExportError("Unable to parse the generated .gitmodules") from exc
    parsed: dict[str, dict[str, str]] = {}
    for section in parser.sections():
        path = parser.get(section, "path", fallback="")
        if path:
            parsed[path] = {
                "url": parser.get(section, "url", fallback=""),
                "branch": parser.get(section, "branch", fallback=""),
            }
    return parsed


def _gitlink_commit(repo_root: Path, submodule_path: str) -> str:
    result = _run(
        ["git", "-C", str(repo_root), "ls-files", "-s", "--", submodule_path],
        check=True,
    )
    fields = result.stdout.strip().split()
    if len(fields) < 2 or fields[0] != "160000":
        raise ExportError("A configured submodule is not staged as a gitlink")
    return fields[1]


def _validate_output_repo(repo_root: Path, config: ExportConfig) -> dict[str, Any]:
    origin = _run(
        ["git", "-C", str(repo_root), "remote", "get-url", "origin"], check=True
    ).stdout.strip()
    if origin != config.public_repo.url:
        raise ExportError("The generated output origin does not match the config")

    gitmodules = _parse_gitmodules(repo_root)
    expected_paths = {submodule.path for submodule in config.submodules}
    if set(gitmodules) != expected_paths:
        raise ExportError("The generated .gitmodules has unexpected entries")

    validated: list[dict[str, str]] = []
    for submodule in config.submodules:
        module_entry = gitmodules[submodule.path]
        if (
            module_entry.get("url") != submodule.url
            or module_entry.get("branch") != submodule.branch
        ):
            raise ExportError("Generated public submodule metadata does not match")
        gitlink_commit = _gitlink_commit(repo_root, submodule.path)
        if gitlink_commit != submodule.commit:
            raise ExportError("Generated public submodule commit does not match")
        validated.append(
            {
                "path": submodule.path,
                "url": submodule.url,
                "branch": submodule.branch,
                "commit": gitlink_commit,
            }
        )
    return {"origin": origin, "submodules": validated}


def _commit_output_repo(repo_root: Path, commit: CommitConfig) -> str:
    env = os.environ.copy()
    env.update(
        {
            "GIT_AUTHOR_NAME": commit.author_name,
            "GIT_AUTHOR_EMAIL": commit.author_email,
            "GIT_COMMITTER_NAME": commit.author_name,
            "GIT_COMMITTER_EMAIL": commit.author_email,
        }
    )
    _run(["git", "-C", str(repo_root), "add", "-A"], check=True)
    diff = _run(
        ["git", "-C", str(repo_root), "diff", "--quiet", "--cached", "HEAD"],
        check=False,
    )
    if diff.returncode == 0:
        raise ExportError("No changes to commit")
    if diff.returncode != 1:
        raise ExportError("Unable to compare the generated tree with its public base")
    _run(
        ["git", "-C", str(repo_root), "commit", "-m", commit.message],
        env=env,
        check=True,
    )
    return _run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"], check=True
    ).stdout.strip()


def _redact_data(value: Any, patterns: Sequence[re.Pattern[str]]) -> Any:
    if isinstance(value, str):
        redacted = _sanitize_credentials(value)
        for pattern in patterns:
            redacted = pattern.sub("<redacted>", redacted)
        return redacted
    if isinstance(value, list):
        return [_redact_data(item, patterns) for item in value]
    if isinstance(value, tuple):
        return [_redact_data(item, patterns) for item in value]
    if isinstance(value, dict):
        return {key: _redact_data(item, patterns) for key, item in value.items()}
    return value


def _write_report(
    path: Path, report: dict[str, Any], patterns: Sequence[re.Pattern[str]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    safe_report = _redact_data(report, patterns)
    path.write_text(
        json.dumps(safe_report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def export_public_repo(
    repo_root: Path,
    config_path: Path,
    output_dir: Path,
    *,
    source_ref: str = DEFAULT_SOURCE_REF,
    dry_run: bool = False,
) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    config_path = config_path.resolve()
    output_dir = output_dir.resolve()
    report_path = _report_path_for(output_dir)
    report_patterns = _compile_deny_patterns(())
    report: dict[str, Any] = {
        "config_path": str(config_path),
        "dry_run": dry_run,
        "output_dir": str(output_dir),
        "report_path": str(report_path),
        "recommended_push_command": f"cd {output_dir} && git push origin main",
        "source_ref": source_ref,
        "source_repo": str(repo_root),
        "status": "failed",
    }
    created_output_dir = False

    try:
        config = load_config(config_path)
        report_patterns = _compile_deny_patterns(config.deny_patterns)
        if output_dir.exists():
            raise ExportError(f"Output directory already exists: {output_dir}")

        config_hits = _scan_config_targets(config, report_patterns)
        report["config_leak_hits"] = config_hits
        if config_hits:
            raise ExportError("Leak scan failed for public config targets")

        report["drop_policy"] = {
            "mandatory": [
                "internal/",
                "3rdparty/asm_render/",
                ".ci/",
                ".ciConfig.yaml",
                ".mthreads-ci.yml",
                ".mthreads-ci-setup.yml",
                "scripts/ci_test_selector.py",
            ],
            "configured": config.drop_paths,
        }
        report["recommended_push_command"] = (
            f"cd {output_dir} && git push origin {config.public_repo.branch}"
        )
        report["public_repo"] = {
            "url": config.public_repo.url,
            "branch": config.public_repo.branch,
        }
        report["submodules"] = [
            {
                "path": submodule.path,
                "url": submodule.url,
                "branch": submodule.branch,
                "commit": submodule.commit,
            }
            for submodule in config.submodules
        ]

        _validate_source_push_remotes(repo_root)
        source_ref = _ensure_git_token(source_ref, "source_ref")
        source_ref_resolved = _run(
            [
                "git",
                "-C",
                str(repo_root),
                "rev-parse",
                "--verify",
                f"{source_ref}^{{commit}}",
            ],
            check=True,
        ).stdout.strip()
        report["source_ref_resolved"] = source_ref_resolved
        report["source_repo_dirty"] = _git_dirty(repo_root)

        with tempfile.TemporaryDirectory(prefix="mate-public-export-") as temp_dir:
            temp_root = Path(temp_dir)
            snapshot_root = temp_root / "snapshot"
            snapshot_root.mkdir()
            _archive_source_tree(repo_root, source_ref, snapshot_root)

            dropped_mandatory = _drop_paths(snapshot_root, MANDATORY_DROP_PATHS)
            dropped_configured = _drop_paths(snapshot_root, config.drop_paths)
            generated_drop_paths = [
                ".gitmodules",
                *(submodule.path for submodule in config.submodules),
            ]
            dropped_generated = _drop_paths(snapshot_root, generated_drop_paths)
            report["dropped_paths"] = {
                "mandatory": dropped_mandatory,
                "configured": dropped_configured,
                "generated": dropped_generated,
            }
            report["private_agent_block"] = _strip_internal_agent_block(snapshot_root)
            report["private_precommit_block"] = _strip_internal_precommit_block(
                snapshot_root
            )
            report["text_rewrites"] = _apply_text_rewrites(
                snapshot_root, config.text_rewrites
            )

            pre_hits = _scan_tree(snapshot_root, report_patterns)
            report["pre_export_leak_hits"] = pre_hits
            if pre_hits:
                raise ExportError("Leak scan failed before Git initialization")

            base_repo = temp_root / "base-repo"
            base_repo.mkdir()
            base_public_commit = _fetch_public_base(config.public_repo, base_repo)
            report["base_public_commit"] = base_public_commit

            deleted_public_only = _overlay_snapshot(base_repo, snapshot_root)
            report["deleted_public_only_paths"] = _filter_deleted_public_only_paths(
                deleted_public_only,
                config.submodules,
            )

            _replace_submodules(base_repo, config.submodules)
            _run(["git", "-C", str(base_repo), "add", "-A"], check=True)
            _assert_mandatory_paths_absent(base_repo)
            report["validated_output"] = _validate_output_repo(base_repo, config)

            post_hits = _scan_tree(
                base_repo,
                report_patterns,
                _tracked_paths(base_repo),
            )
            remote_hits = _scan_output_repo(base_repo, config.deny_patterns)
            remote_hits = [hit for hit in remote_hits if hit.get("kind") == "remote"]
            post_hits.extend(remote_hits)
            report["post_export_leak_hits"] = post_hits
            if post_hits:
                raise ExportError("Leak scan failed after Git initialization")

            if dry_run:
                report["status"] = "ok"
                report["commit"] = None
                report["result_mode"] = "dry-run"
                return report

            diff = _run(
                ["git", "-C", str(base_repo), "diff", "--quiet", "--cached", "HEAD"],
                check=False,
            )
            if diff.returncode == 0:
                report["status"] = "ok"
                report["commit"] = None
                report["result_mode"] = "noop"
                report["message"] = (
                    "No changes between source ref and public base; nothing to publish"
                )
                return report
            if diff.returncode != 1:
                raise ExportError(
                    "Unable to compare the generated tree with its public base"
                )

            shutil.copytree(base_repo, output_dir, symlinks=True)
            created_output_dir = True
            report["commit"] = _commit_output_repo(output_dir, config.commit)
            _assert_mandatory_paths_absent(output_dir)
            final_hits = _scan_output_repo(output_dir, config.deny_patterns)
            if final_hits:
                report["final_export_leak_hits"] = final_hits
                raise ExportError("Leak scan failed for the final output repository")
            report["final_export_leak_hits"] = []
            report["status"] = "ok"
            report["result_mode"] = "commit"

        return report
    except Exception as exc:
        if isinstance(exc, ExportError):
            export_error = exc
        else:
            export_error = ExportError("Unexpected exporter failure")
        report["error"] = str(export_error)
        if created_output_dir and output_dir.exists():
            shutil.rmtree(output_dir)
        if export_error is exc:
            raise
        raise export_error from exc
    finally:
        _write_report(report_path, report, report_patterns)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export a sanitized MATE snapshot into a separate public Git "
            "repository. This command never pushes."
        )
    )
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="Path to the YAML export config",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Path for the generated public Git repository",
    )
    parser.add_argument(
        "--source-ref",
        default=DEFAULT_SOURCE_REF,
        help="Git ref to export from the source repository (default: HEAD)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full validation without writing the final output repository",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = export_public_repo(
            REPO_ROOT,
            args.config,
            args.output_dir,
            source_ref=args.source_ref,
            dry_run=args.dry_run,
        )
    except ExportError as exc:
        report_path = _report_path_for(args.output_dir.resolve())
        print(f"Export failed: {_sanitize_credentials(str(exc))}", file=sys.stderr)
        print(f"Report: {report_path}", file=sys.stderr)
        return 1

    report_path = _report_path_for(args.output_dir.resolve())
    result_mode = report.get("result_mode", "unknown")
    if result_mode == "dry-run":
        print(f"Dry-run validation passed: {args.output_dir} not written")
    elif result_mode == "noop":
        print("No changes to publish: source tree matches public base")
    else:
        print(f"Generated public repository: {args.output_dir}")
    print(f"Report: {report_path}")
    if report.get("commit"):
        print(f"Commit: {report['commit']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
