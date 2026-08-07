#!/usr/bin/env python3
"""Select and run MATE tests from a repository-owned JSON manifest."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from typing import Iterable, Sequence


DEFAULT_MANIFEST = ".ci/test_sets.json"
PLAN_VERSION = 1
TRUTHY = {"1", "true", "yes", "on"}
REQUIRED_FULL_PATHS = {
    ".ciConfig.yaml",
    ".pre-commit-config.yaml",
    "scripts/ci_test_selector.py",
    "tests/conftest.py",
}


class ManifestError(ValueError):
    """Raised when the test impact manifest is invalid."""


@dataclass(frozen=True)
class TestSetSpec:
    name: str
    tests: tuple[str, ...]
    preflight_tests: tuple[str, ...]
    ci_job: str


@dataclass(frozen=True)
class RuleSpec:
    rule_id: str
    patterns: tuple[str, ...]
    test_sets: tuple[str, ...]
    full: bool
    skip: bool


@dataclass(frozen=True)
class Manifest:
    path: Path
    config_sha256: str
    full_test_targets: tuple[str, ...]
    always_run: tuple[str, ...]
    test_sets: dict[str, TestSetSpec]
    rules: tuple[RuleSpec, ...]


def _json_object_without_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ManifestError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _expect_keys(data: dict, allowed: set[str], context: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ManifestError(f"{context} has unknown keys: {', '.join(unknown)}")


def _string_list(value, context: str, *, allow_empty: bool = False) -> tuple[str, ...]:
    if not isinstance(value, list) or (not value and not allow_empty):
        qualifier = "a list" if allow_empty else "a non-empty list"
        raise ManifestError(f"{context} must be {qualifier}")
    if any(not isinstance(item, str) or not item for item in value):
        raise ManifestError(f"{context} must contain non-empty strings")
    if len(value) != len(set(value)):
        raise ManifestError(f"{context} contains duplicate entries")
    return tuple(value)


def _validate_repo_path(path: str, context: str) -> None:
    if "\0" in path or "\\" in path:
        raise ManifestError(f"{context} must be a POSIX repository-relative path")
    candidate = Path(path)
    if candidate.is_absolute() or path.startswith("/"):
        raise ManifestError(f"{context} must be relative, got {path!r}")
    parts = path.split("/")
    if not path or any(part in {"", ".", ".."} for part in parts):
        raise ManifestError(f"{context} has an invalid component: {path!r}")


def _validate_pattern(pattern: str, context: str) -> None:
    _validate_repo_path(pattern, context)
    for component in pattern.split("/"):
        if "**" in component and component != "**":
            raise ManifestError(
                f"{context} may use ** only as a complete path component: {pattern!r}"
            )


def load_manifest(root: Path, manifest_path: Path) -> Manifest:
    raw = manifest_path.read_bytes()
    try:
        data = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_json_object_without_duplicates
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestError(f"{manifest_path} must contain valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ManifestError("manifest root must be an object")
    _expect_keys(
        data,
        {"version", "full_test_targets", "always_run", "test_sets", "rules"},
        "manifest",
    )
    if data.get("version") != 1:
        raise ManifestError("manifest version must be 1")

    full_test_targets = _string_list(data.get("full_test_targets"), "full_test_targets")
    for index, path in enumerate(full_test_targets):
        _validate_repo_path(path, f"full_test_targets[{index}]")

    raw_test_sets = data.get("test_sets")
    if not isinstance(raw_test_sets, dict) or not raw_test_sets:
        raise ManifestError("test_sets must be a non-empty object")
    test_sets: dict[str, TestSetSpec] = {}
    for name, spec in raw_test_sets.items():
        if not isinstance(name, str) or not name:
            raise ManifestError("test set names must be non-empty strings")
        if not isinstance(spec, dict):
            raise ManifestError(f"test_sets.{name} must be an object")
        _expect_keys(
            spec,
            {"tests", "preflight_tests", "ci_job"},
            f"test_sets.{name}",
        )
        tests = _string_list(spec.get("tests"), f"test_sets.{name}.tests")
        preflight_tests = _string_list(
            spec.get("preflight_tests", []),
            f"test_sets.{name}.preflight_tests",
            allow_empty=True,
        )
        if not set(preflight_tests).issubset(tests):
            raise ManifestError(
                f"test_sets.{name}.preflight_tests must be a subset of tests"
            )
        ci_job = spec.get("ci_job")
        if not isinstance(ci_job, str) or not ci_job:
            raise ManifestError(f"test_sets.{name}.ci_job must be a non-empty string")
        for index, path in enumerate((*tests, *preflight_tests)):
            _validate_repo_path(path, f"test_sets.{name} path {index}")
        test_sets[name] = TestSetSpec(name, tests, preflight_tests, ci_job)

    always_run = _string_list(
        data.get("always_run", []), "always_run", allow_empty=True
    )
    unknown_always = sorted(set(always_run) - set(test_sets))
    if unknown_always:
        raise ManifestError(
            "always_run references unknown test sets: " + ", ".join(unknown_always)
        )

    raw_rules = data.get("rules")
    if not isinstance(raw_rules, list) or not raw_rules:
        raise ManifestError("rules must be a non-empty list")
    rules: list[RuleSpec] = []
    seen_rule_ids: set[str] = set()
    for index, raw_rule in enumerate(raw_rules):
        context = f"rules[{index}]"
        if not isinstance(raw_rule, dict):
            raise ManifestError(f"{context} must be an object")
        _expect_keys(raw_rule, {"id", "patterns", "test_sets", "full", "skip"}, context)
        rule_id = raw_rule.get("id")
        if not isinstance(rule_id, str) or not rule_id:
            raise ManifestError(f"{context}.id must be a non-empty string")
        if rule_id in seen_rule_ids:
            raise ManifestError(f"duplicate rule id {rule_id!r}")
        seen_rule_ids.add(rule_id)
        patterns = _string_list(raw_rule.get("patterns"), f"{context}.patterns")
        for pattern_index, pattern in enumerate(patterns):
            _validate_pattern(pattern, f"{context}.patterns[{pattern_index}]")

        has_test_sets = "test_sets" in raw_rule
        is_full = raw_rule.get("full", False)
        is_skip = raw_rule.get("skip", False)
        if not isinstance(is_full, bool):
            raise ManifestError(f"{context}.full must be a boolean")
        if not isinstance(is_skip, bool):
            raise ManifestError(f"{context}.skip must be a boolean")
        action_count = int(has_test_sets) + int(is_full) + int(is_skip)
        if action_count != 1:
            raise ManifestError(
                f"{context} must define exactly one action: test_sets, full=true, or skip=true"
            )
        selected_sets = (
            _string_list(raw_rule["test_sets"], f"{context}.test_sets")
            if has_test_sets
            else ()
        )
        unknown_sets = sorted(set(selected_sets) - set(test_sets))
        if unknown_sets:
            raise ManifestError(
                f"{context} references unknown test sets: {', '.join(unknown_sets)}"
            )
        rules.append(RuleSpec(rule_id, patterns, selected_sets, is_full, is_skip))

    return Manifest(
        path=manifest_path,
        config_sha256=hashlib.sha256(raw).hexdigest(),
        full_test_targets=full_test_targets,
        always_run=always_run,
        test_sets=test_sets,
        rules=tuple(rules),
    )


def _component_matches(pattern: str, value: str) -> bool:
    # Components cannot contain '/', so fnmatch-like expansion is safe here.
    pattern_index = value_index = 0
    star_index = -1
    star_value_index = -1
    while value_index < len(value):
        if pattern_index < len(pattern) and pattern[pattern_index] in {
            "?",
            value[value_index],
        }:
            pattern_index += 1
            value_index += 1
        elif pattern_index < len(pattern) and pattern[pattern_index] == "*":
            star_index = pattern_index
            star_value_index = value_index
            pattern_index += 1
        elif star_index >= 0:
            pattern_index = star_index + 1
            star_value_index += 1
            value_index = star_value_index
        else:
            return False
    while pattern_index < len(pattern) and pattern[pattern_index] == "*":
        pattern_index += 1
    return pattern_index == len(pattern)


def glob_matches(pattern: str, path: str) -> bool:
    """Match a normalized path with component-aware * and ** semantics."""

    pattern_parts = tuple(pattern.split("/"))
    path_parts = tuple(path.split("/"))
    cache: dict[tuple[int, int], bool] = {}

    def visit(pattern_index: int, path_index: int) -> bool:
        key = (pattern_index, path_index)
        if key in cache:
            return cache[key]
        if pattern_index == len(pattern_parts):
            result = path_index == len(path_parts)
        elif pattern_parts[pattern_index] == "**":
            result = visit(pattern_index + 1, path_index) or (
                path_index < len(path_parts) and visit(pattern_index, path_index + 1)
            )
        else:
            result = (
                path_index < len(path_parts)
                and _component_matches(
                    pattern_parts[pattern_index], path_parts[path_index]
                )
                and visit(pattern_index + 1, path_index + 1)
            )
        cache[key] = result
        return result

    return visit(0, 0)


def _normalize_changed_path(root: Path, value: str) -> str | None:
    if not value or "\0" in value or "\\" in value:
        return None
    candidate = Path(value)
    if candidate.is_absolute():
        try:
            candidate = candidate.resolve().relative_to(root.resolve())
        except ValueError:
            return None
    parts = candidate.as_posix().split("/")
    while parts and parts[0] == ".":
        parts.pop(0)
    if not parts or any(part in {"", ".", ".."} for part in parts):
        return None
    return "/".join(parts)


def _matching_rules(manifest: Manifest, path: str) -> tuple[RuleSpec, ...]:
    return tuple(
        rule
        for rule in manifest.rules
        if any(glob_matches(pattern, path) for pattern in rule.patterns)
    )


def _all_test_sets(manifest: Manifest) -> tuple[str, ...]:
    return tuple(sorted(manifest.test_sets))


def _plan_payload(
    manifest: Manifest,
    *,
    mode: str,
    reason: str,
    changed_paths: Sequence[str],
    matches: Sequence[dict],
    unmapped_paths: Sequence[str],
    selected_test_sets: Iterable[str],
) -> dict:
    selected_names = tuple(sorted(set(selected_test_sets)))
    tests: set[str] = set()
    preflight_tests: set[str] = set()
    required_ci_jobs: set[str] = set()
    tests_by_ci_job: dict[str, set[str]] = {}
    preflight_by_ci_job: dict[str, set[str]] = {}
    for name in selected_names:
        spec = manifest.test_sets[name]
        tests.update(spec.tests)
        preflight_tests.update(spec.preflight_tests)
        required_ci_jobs.add(spec.ci_job)
        tests_by_ci_job.setdefault(spec.ci_job, set()).update(spec.tests)
        preflight_by_ci_job.setdefault(spec.ci_job, set()).update(spec.preflight_tests)
    return {
        "plan_version": PLAN_VERSION,
        "mode": mode,
        "reason": reason,
        "config_sha256": manifest.config_sha256,
        "changed_paths": sorted(set(changed_paths)),
        "matches": sorted(matches, key=lambda item: item["path"]),
        "unmapped_paths": sorted(set(unmapped_paths)),
        "test_sets": list(selected_names),
        "tests": sorted(tests),
        "preflight_tests": sorted(preflight_tests),
        "required_ci_jobs": sorted(required_ci_jobs),
        "tests_by_ci_job": {
            name: sorted(values) for name, values in sorted(tests_by_ci_job.items())
        },
        "preflight_tests_by_ci_job": {
            name: sorted(values) for name, values in sorted(preflight_by_ci_job.items())
        },
        "full_test_targets": list(manifest.full_test_targets),
    }


def create_plan(
    manifest: Manifest,
    changed_paths: Iterable[str],
    *,
    root: Path,
    force_full_reason: str | None = None,
    discovery_error: str | None = None,
) -> dict:
    normalized: list[str] = []
    invalid_paths: list[str] = []
    for raw_path in changed_paths:
        path = _normalize_changed_path(root, raw_path)
        if path is None:
            invalid_paths.append(raw_path)
        else:
            normalized.append(path)
    normalized = sorted(set(normalized))

    if force_full_reason is not None or discovery_error is not None:
        reason = force_full_reason or f"change discovery failed: {discovery_error}"
        return _plan_payload(
            manifest,
            mode="full",
            reason=reason,
            changed_paths=normalized,
            matches=[],
            unmapped_paths=invalid_paths,
            selected_test_sets=_all_test_sets(manifest),
        )
    if not normalized and not invalid_paths:
        return _plan_payload(
            manifest,
            mode="skip",
            reason="no_changes",
            changed_paths=[],
            matches=[],
            unmapped_paths=[],
            selected_test_sets=[],
        )
    if not invalid_paths and all(path.lower().endswith(".md") for path in normalized):
        return _plan_payload(
            manifest,
            mode="skip",
            reason="markdown_only",
            changed_paths=normalized,
            matches=[],
            unmapped_paths=[],
            selected_test_sets=[],
        )

    selected_sets = set(manifest.always_run)
    matches: list[dict] = []
    unmapped_paths = list(invalid_paths)
    explicit_full_rules: set[str] = set()
    only_skip_paths = True
    has_non_markdown_path = False
    for path in normalized:
        if path.lower().endswith(".md"):
            continue
        has_non_markdown_path = True
        rules = _matching_rules(manifest, path)
        if not rules:
            unmapped_paths.append(path)
            matches.append({"path": path, "rules": [], "test_sets": []})
            only_skip_paths = False
            continue
        path_test_sets: set[str] = set()
        for rule in rules:
            path_test_sets.update(rule.test_sets)
            if rule.full:
                explicit_full_rules.add(rule.rule_id)
        if path_test_sets or any(rule.full for rule in rules):
            only_skip_paths = False
        selected_sets.update(path_test_sets)
        matches.append(
            {
                "path": path,
                "rules": sorted(rule.rule_id for rule in rules),
                "test_sets": sorted(path_test_sets),
            }
        )

    if unmapped_paths:
        return _plan_payload(
            manifest,
            mode="full",
            reason="unmapped_non_markdown_path",
            changed_paths=normalized,
            matches=matches,
            unmapped_paths=unmapped_paths,
            selected_test_sets=_all_test_sets(manifest),
        )
    if explicit_full_rules:
        return _plan_payload(
            manifest,
            mode="full",
            reason="explicit_full:" + ",".join(sorted(explicit_full_rules)),
            changed_paths=normalized,
            matches=matches,
            unmapped_paths=[],
            selected_test_sets=_all_test_sets(manifest),
        )
    if has_non_markdown_path and only_skip_paths and not selected_sets:
        return _plan_payload(
            manifest,
            mode="skip",
            reason="ignored_paths",
            changed_paths=normalized,
            matches=matches,
            unmapped_paths=[],
            selected_test_sets=[],
        )
    if not selected_sets:
        return _plan_payload(
            manifest,
            mode="full",
            reason="no_test_set_selected",
            changed_paths=normalized,
            matches=matches,
            unmapped_paths=[],
            selected_test_sets=_all_test_sets(manifest),
        )
    return _plan_payload(
        manifest,
        mode="selected",
        reason="mapped",
        changed_paths=normalized,
        matches=matches,
        unmapped_paths=[],
        selected_test_sets=selected_sets,
    )


def _git_paths(root: Path, *args: str) -> list[str]:
    command = ["git", "-C", str(root), *args]
    result = subprocess.run(command, check=True, capture_output=True)
    return [
        item.decode("utf-8", "surrogateescape")
        for item in result.stdout.split(b"\0")
        if item
    ]


def tracked_paths(root: Path) -> list[str]:
    return _git_paths(root, "ls-files", "-z")


def changed_paths_between(root: Path, base: str, head: str) -> list[str]:
    return _git_paths(
        root,
        "diff",
        "--name-only",
        "-z",
        "--no-renames",
        f"{base}...{head}",
    )


def _manifest_at_revision(root: Path, revision: str) -> tuple[Manifest, dict]:
    """Load and validate the manifest stored in a Git revision."""
    result = subprocess.run(
        ["git", "-C", str(root), "show", f"{revision}:{DEFAULT_MANIFEST}"],
        check=True,
        capture_output=True,
    )
    raw = result.stdout
    data = json.loads(
        raw.decode("utf-8"), object_pairs_hook=_json_object_without_duplicates
    )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "test_sets.json"
        path.write_bytes(raw)
        manifest = load_manifest(root, path)
    return manifest, data


def _manifest_change_selection(
    base_data: dict, head_data: dict, manifest: Manifest
) -> tuple[set[str], str | None]:
    """Return affected current test sets, or a reason requiring full CI."""
    if base_data.get("version") != head_data.get("version"):
        return set(), "manifest_version_changed"
    if base_data.get("full_test_targets") != head_data.get("full_test_targets"):
        return set(), "manifest_full_targets_changed"
    selected: set[str] = set()
    if base_data.get("always_run") != head_data.get("always_run"):
        selected.update(head_data.get("always_run", []))
    base_sets = base_data.get("test_sets", {})
    head_sets = head_data.get("test_sets", {})
    for name in set(base_sets) | set(head_sets):
        if base_sets.get(name) != head_sets.get(name) and name in manifest.test_sets:
            selected.add(name)
    base_rules = {rule.get("id"): rule for rule in base_data.get("rules", [])}
    head_rules = {rule.get("id"): rule for rule in head_data.get("rules", [])}
    for rule_id in set(base_rules) | set(head_rules):
        old_rule = base_rules.get(rule_id)
        new_rule = head_rules.get(rule_id)
        if old_rule == new_rule:
            continue
        if (old_rule and old_rule.get("full")) or (new_rule and new_rule.get("full")):
            return set(), f"manifest_full_rule_changed:{rule_id}"
        for rule in (old_rule, new_rule):
            if rule:
                selected.update(
                    name
                    for name in rule.get("test_sets", [])
                    if name in manifest.test_sets
                )
    return selected, None


def _create_manifest_union_plan(
    manifest: Manifest, root: Path, changed_paths: Sequence[str], base: str
) -> dict:
    """Plan against both manifest revisions so mapping edits do not force all tests."""
    manifest_path = DEFAULT_MANIFEST
    filtered_paths = [path for path in changed_paths if path != manifest_path]
    current_plan = create_plan(manifest, filtered_paths, root=root)
    if manifest_path not in changed_paths:
        return current_plan
    try:
        base_manifest, base_data = _manifest_at_revision(root, base)
        head_data = json.loads(
            (root / manifest_path).read_text(encoding="utf-8"),
            object_pairs_hook=_json_object_without_duplicates,
        )
    except (
        OSError,
        subprocess.CalledProcessError,
        UnicodeError,
        json.JSONDecodeError,
        ManifestError,
    ) as exc:
        return create_plan(
            manifest,
            changed_paths,
            root=root,
            discovery_error=f"manifest baseline unavailable: {exc}",
        )
    base_plan = create_plan(base_manifest, filtered_paths, root=root)
    if current_plan["mode"] == "full":
        return current_plan
    if base_plan["mode"] == "full":
        return create_plan(
            manifest,
            changed_paths,
            root=root,
            force_full_reason="manifest_baseline_full",
        )
    selected, full_reason = _manifest_change_selection(base_data, head_data, manifest)
    if full_reason:
        return create_plan(
            manifest, changed_paths, root=root, force_full_reason=full_reason
        )
    selected.update(current_plan["test_sets"])
    selected.update(base_plan["test_sets"])
    if not selected:
        return _plan_payload(
            manifest,
            mode="skip",
            reason="manifest_metadata_only",
            changed_paths=changed_paths,
            matches=current_plan["matches"],
            unmapped_paths=[],
            selected_test_sets=[],
        )
    return _plan_payload(
        manifest,
        mode="selected",
        reason="manifest_union",
        changed_paths=changed_paths,
        matches=current_plan["matches"],
        unmapped_paths=[],
        selected_test_sets=selected,
    )


def staged_paths(root: Path) -> list[str]:
    return _git_paths(root, "diff", "--cached", "--name-only", "-z", "--no-renames")


def _discover_test_files(root: Path, targets: Iterable[str]) -> set[str]:
    discovered: set[str] = set()
    for target in targets:
        path = root / target
        if path.is_dir():
            discovered.update(
                item.relative_to(root).as_posix()
                for item in path.rglob("test_*.py")
                if item.is_file()
            )
        elif path.is_file() and path.name.startswith("test_") and path.suffix == ".py":
            discovered.add(path.relative_to(root).as_posix())
    return discovered


def validate_manifest(
    manifest: Manifest,
    root: Path,
    *,
    repository_paths: Iterable[str] | None = None,
) -> list[str]:
    errors: list[str] = []
    configured_tests: dict[str, list[str]] = {}
    for name, spec in manifest.test_sets.items():
        for path in spec.tests:
            configured_tests.setdefault(path, []).append(name)
            if not (root / path).is_file():
                errors.append(f"test set {name!r} references missing test {path}")
        for path in spec.preflight_tests:
            if not (root / path).is_file():
                errors.append(f"test set {name!r} references missing preflight {path}")
    discovered_tests = _discover_test_files(root, manifest.full_test_targets)
    for path in sorted(discovered_tests - set(configured_tests)):
        errors.append(f"test file is not assigned to a test set: {path}")
    for path in sorted(set(configured_tests) - discovered_tests):
        errors.append(f"configured test is outside full_test_targets: {path}")

    paths = (
        list(repository_paths) if repository_paths is not None else tracked_paths(root)
    )
    for path in sorted(set(paths)):
        normalized = _normalize_changed_path(root, path)
        if normalized is None or normalized.lower().endswith(".md"):
            continue
        if not _matching_rules(manifest, normalized):
            errors.append(f"tracked non-Markdown file has no impact rule: {normalized}")

    for required_path in sorted(REQUIRED_FULL_PATHS):
        rules = _matching_rules(manifest, required_path)
        if not rules or not any(rule.full for rule in rules):
            errors.append(f"CI trust-boundary path must map to full: {required_path}")
    return errors


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in TRUTHY


def _read_changed_files_env() -> list[str] | None:
    value = os.environ.get("MATE_CI_CHANGED_FILES")
    if value is None:
        return None
    stripped = value.strip()
    if stripped.startswith("["):
        parsed = json.loads(stripped)
        if not isinstance(parsed, list) or any(
            not isinstance(item, str) for item in parsed
        ):
            raise ValueError("MATE_CI_CHANGED_FILES JSON value must be a string array")
        return parsed
    return [line for line in value.splitlines() if line]


def _resolve_base_from_environment(root: Path) -> str | None:
    for name in (
        "MATE_CI_BASE_SHA",
        "CI_MERGE_REQUEST_DIFF_BASE_SHA",
        "GITHUB_BASE_SHA",
    ):
        value = os.environ.get(name)
        if value:
            return value
    change_target = os.environ.get("CHANGE_TARGET")
    if not change_target:
        return None
    for candidate in (f"origin/{change_target}", change_target):
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--verify", candidate],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if result.returncode == 0:
            return candidate
    return None


def _create_plan_from_args(manifest: Manifest, root: Path, args) -> dict:
    if (
        args.full
        or _env_truthy("MATE_CI_FORCE_FULL")
        or os.environ.get("MATE_CI_MODE", "").lower() in {"full", "daily"}
    ):
        return create_plan(
            manifest,
            [],
            root=root,
            force_full_reason=args.reason or "forced_full",
        )
    if args.changed_file:
        return create_plan(manifest, args.changed_file, root=root)
    if args.files_from:
        try:
            changed = [
                line
                for line in Path(args.files_from)
                .read_text(encoding="utf-8")
                .splitlines()
                if line
            ]
        except OSError as exc:
            return create_plan(manifest, [], root=root, discovery_error=str(exc))
        return create_plan(manifest, changed, root=root)
    if args.staged:
        try:
            return create_plan(manifest, staged_paths(root), root=root)
        except (OSError, subprocess.CalledProcessError) as exc:
            return create_plan(manifest, [], root=root, discovery_error=str(exc))
    try:
        env_paths = _read_changed_files_env()
    except (ValueError, json.JSONDecodeError) as exc:
        return create_plan(manifest, [], root=root, discovery_error=str(exc))
    if env_paths is not None:
        return create_plan(manifest, env_paths, root=root)

    base = args.base or _resolve_base_from_environment(root)
    head = args.head or os.environ.get("MATE_CI_HEAD_SHA", "HEAD")
    if base is None:
        return create_plan(
            manifest,
            [],
            root=root,
            discovery_error="no base revision or changed-file list was provided",
        )
    try:
        changed = changed_paths_between(root, base, head)
    except (OSError, subprocess.CalledProcessError) as exc:
        return create_plan(manifest, [], root=root, discovery_error=str(exc))
    if base and DEFAULT_MANIFEST in changed:
        return _create_manifest_union_plan(manifest, root, changed, base)
    return create_plan(manifest, changed, root=root)


def _print_plan_summary(plan: dict) -> None:
    print(f"CI test plan: mode={plan['mode']} reason={plan['reason']}")
    if plan["changed_paths"]:
        print("Changed paths:")
        for path in plan["changed_paths"]:
            print(f"  - {path}")
    if plan["unmapped_paths"]:
        print("Unmapped paths:")
        for path in plan["unmapped_paths"]:
            print(f"  - {path}")
    if plan["test_sets"]:
        print("Test sets: " + ", ".join(plan["test_sets"]))
    if plan["required_ci_jobs"]:
        print("Required CI jobs: " + ", ".join(plan["required_ci_jobs"]))


def _write_plan(plan: dict, output: str | None) -> None:
    content = json.dumps(plan, indent=2, sort_keys=True) + "\n"
    if output:
        Path(output).write_text(content, encoding="utf-8")
    else:
        print(content, end="")


def _load_plan(path: Path, manifest: Manifest, root: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"plan root in {path} must be an object")
    if data.get("plan_version") != PLAN_VERSION:
        raise ValueError(f"unsupported plan version in {path}")
    if data.get("config_sha256") != manifest.config_sha256:
        raise ValueError("plan manifest hash does not match the current manifest")

    mode = data.get("mode")
    changed_paths = data.get("changed_paths")
    selected_test_sets = data.get("test_sets")
    if mode not in {"skip", "selected", "full"}:
        raise ValueError(f"invalid plan mode {mode!r}")
    if not isinstance(changed_paths, list) or any(
        not isinstance(item, str) for item in changed_paths
    ):
        raise ValueError("plan changed_paths must be a string list")
    if not isinstance(selected_test_sets, list) or any(
        not isinstance(item, str) for item in selected_test_sets
    ):
        raise ValueError("plan test_sets must be a string list")
    if len(selected_test_sets) != len(set(selected_test_sets)):
        raise ValueError("plan test_sets contains duplicates")
    unknown_sets = sorted(set(selected_test_sets) - set(manifest.test_sets))
    if unknown_sets:
        raise ValueError(
            "plan references unknown test sets: " + ", ".join(unknown_sets)
        )

    if mode == "full":
        expected_sets = set(manifest.test_sets)
    elif str(data.get("reason", "")).startswith("manifest_"):
        # Manifest-union plans intentionally include the base revision's impact
        # mapping, which cannot be reconstructed from changed paths alone.
        expected_sets = set(selected_test_sets)
    else:
        recomputed = create_plan(manifest, changed_paths, root=root)
        if recomputed["mode"] != mode:
            raise ValueError("plan mode does not match its changed paths")
        expected_sets = set(recomputed["test_sets"])
    if set(selected_test_sets) != expected_sets:
        raise ValueError("plan test sets do not match its mode and changed paths")

    expected_execution = _plan_payload(
        manifest,
        mode=mode,
        reason=str(data.get("reason", "")),
        changed_paths=changed_paths,
        matches=[],
        unmapped_paths=[],
        selected_test_sets=expected_sets,
    )
    for key in (
        "tests",
        "preflight_tests",
        "required_ci_jobs",
        "tests_by_ci_job",
        "preflight_tests_by_ci_job",
        "full_test_targets",
    ):
        if data.get(key) != expected_execution[key]:
            raise ValueError(f"plan execution field {key!r} is inconsistent")
    return data


def _run_command(command: list[str], *, root: Path, env: dict[str, str]) -> int:
    print("+ " + shlex.join(command), flush=True)
    return subprocess.run(command, cwd=root, env=env).returncode


def run_plan(plan: dict, manifest: Manifest, root: Path, ci_job: str) -> int:
    _print_plan_summary(plan)
    if plan["mode"] == "skip":
        print("No CI work is required for this change.")
        return 0
    if ci_job not in plan["required_ci_jobs"]:
        print(f"CI job {ci_job!r} has no selected tests; skipping it.")
        return 0

    base_env = os.environ.copy()
    # Test selection is already complete. Disable the legacy collection shard
    # so the single CI job runs every selected/full target exactly once.
    base_env["MATE_PYTEST_SHARD_TOTAL"] = "1"
    base_env["MATE_PYTEST_SHARD_INDEX"] = "0"
    preflight_tests = plan["preflight_tests_by_ci_job"].get(ci_job, [])
    if preflight_tests:
        preflight_env = base_env.copy()
        preflight_env["MATE_DRY_RUN"] = "1"
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-n",
            "auto",
            "-v",
            *preflight_tests,
            "--max-worker-restart",
            "0",
        ]
        return_code = _run_command(command, root=root, env=preflight_env)
        if return_code:
            return return_code

    test_env = base_env.copy()
    test_env.pop("MATE_DRY_RUN", None)
    if plan["mode"] == "selected":
        targets = plan["tests_by_ci_job"].get(ci_job, [])
    else:
        targets = plan["full_test_targets"]
    command = [sys.executable, "-m", "pytest", "-v", *targets]
    return _run_command(command, root=root, env=test_env)


def _add_plan_inputs(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--full", action="store_true", help="force the full suite")
    parser.add_argument("--reason", help="reason recorded for --full")
    parser.add_argument("--staged", action="store_true", help="use the staged diff")
    parser.add_argument("--base", help="base Git revision")
    parser.add_argument("--head", help="head Git revision (default: HEAD)")
    parser.add_argument(
        "--changed-file",
        action="append",
        default=[],
        help="explicit changed path; may be repeated",
    )
    parser.add_argument("--files-from", help="newline-delimited changed-path file")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=None, help="repository root")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("validate", help="validate manifest and repository coverage")
    subparsers.add_parser("pre-commit", help="validate and explain the staged plan")

    plan_parser = subparsers.add_parser("plan", help="create a machine-readable plan")
    _add_plan_inputs(plan_parser)
    plan_parser.add_argument("--output", help="write JSON to this path")

    explain_parser = subparsers.add_parser("explain", help="explain explicit paths")
    explain_parser.add_argument("paths", nargs="+")

    run_parser = subparsers.add_parser("run", help="run one static CI job lane")
    _add_plan_inputs(run_parser)
    run_parser.add_argument("--plan", help="use an existing plan JSON")
    run_parser.add_argument("--ci-job", required=True, help="CI job lane to run")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    default_root = Path(__file__).resolve().parents[1]
    root = Path(args.root).resolve() if args.root else default_root
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = root / manifest_path
    try:
        manifest = load_manifest(root, manifest_path)
    except (OSError, ManifestError) as exc:
        print(f"CI test manifest error: {exc}", file=sys.stderr)
        return 1

    if args.command in {"validate", "pre-commit"}:
        try:
            errors = validate_manifest(manifest, root)
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"Unable to validate repository coverage: {exc}", file=sys.stderr)
            return 1
        if errors:
            print("CI test manifest validation failed.", file=sys.stderr)
            for error in errors:
                print(f"- {error}", file=sys.stderr)
            return 1
        print(
            f"CI test manifest is valid: {len(manifest.test_sets)} test sets, "
            f"{len(manifest.rules)} impact rules."
        )
        if args.command == "validate":
            return 0
        try:
            paths = staged_paths(root)
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"Unable to inspect staged changes: {exc}", file=sys.stderr)
            return 1
        if not paths:
            print("No staged changes; repository-wide validation completed.")
            return 0
        plan = create_plan(manifest, paths, root=root)
        _print_plan_summary(plan)
        if plan["unmapped_paths"]:
            print(
                "Unmapped paths would force full CI; add an explicit impact rule.",
                file=sys.stderr,
            )
            return 1
        return 0

    if args.command == "explain":
        plan = create_plan(manifest, args.paths, root=root)
        _write_plan(plan, None)
        return 0
    if args.command == "plan":
        plan = _create_plan_from_args(manifest, root, args)
        _print_plan_summary(plan)
        _write_plan(plan, args.output)
        return 0
    if args.command == "run":
        try:
            plan = (
                _load_plan(Path(args.plan), manifest, root)
                if args.plan
                else _create_plan_from_args(manifest, root, args)
            )
            return run_plan(plan, manifest, root, args.ci_job)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"Unable to run CI test plan: {exc}", file=sys.stderr)
            return 1
    raise AssertionError(f"unhandled command {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
