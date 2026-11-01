from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml

from internal.release_tool.export_public_repo import (
    ExportError,
    INTERNAL_AGENT_BLOCK_END,
    INTERNAL_AGENT_BLOCK_START,
    INTERNAL_PRECOMMIT_BLOCK_END,
    INTERNAL_PRECOMMIT_BLOCK_START,
    _report_path_for,
    _scan_output_repo,
    export_public_repo,
    load_config,
)


def _git(
    repo: Path, *args: str, check: bool = True
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if check and result.returncode != 0:
        raise AssertionError(result.stderr or result.stdout)
    return result


def _commit(repo: Path, message: str = "test snapshot") -> str:
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD").stdout.strip()


def _init_repo(path: Path, files: dict[str, str]) -> tuple[Path, str]:
    path.mkdir(parents=True)
    _git(path, "init", "-q", "-b", "main")
    _git(path, "config", "user.name", "MATE Export Test")
    _git(path, "config", "user.email", "mate-export@example.invalid")
    for relative, content in files.items():
        target = path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return path, _commit(path, "initial")


@dataclass
class ExportCase:
    source: Path
    public: Path
    submodule: Path
    submodule_commit: str
    config: Path
    output: Path


def _write_config(
    path: Path,
    *,
    public: Path,
    submodule: Path,
    submodule_commit: str,
    drop_paths: list[str] | None = None,
    deny_patterns: list[str] | None = None,
    text_rewrites: list[dict[str, str]] | None = None,
    submodule_path: str = "3rdparty/mutlass",
) -> None:
    data: dict[str, Any] = {
        "public_repo": {"url": str(public), "branch": "main"},
        "commit": {
            "author_name": "MATE Export Test",
            "author_email": "mate-export@example.invalid",
            "message": "Export test snapshot",
        },
        "submodules": [
            {
                "path": submodule_path,
                "url": str(submodule),
                "branch": "main",
                "commit": submodule_commit,
            }
        ],
        "drop_paths": drop_paths or [],
        "text_rewrites": text_rewrites or [],
        "deny_patterns": deny_patterns or [],
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


@pytest.fixture
def export_case(tmp_path: Path) -> ExportCase:
    submodule, submodule_commit = _init_repo(
        tmp_path / "public-mutlass",
        {"README.md": "public MUTLASS\n"},
    )
    public, _ = _init_repo(
        tmp_path / "public-mate",
        {"README.md": "old public snapshot\n"},
    )
    source, _ = _init_repo(
        tmp_path / "internal-mate",
        {"README.md": "new source snapshot\n"},
    )
    config = tmp_path / "export.yaml"
    _write_config(
        config,
        public=public,
        submodule=submodule,
        submodule_commit=submodule_commit,
    )
    return ExportCase(
        source=source,
        public=public,
        submodule=submodule,
        submodule_commit=submodule_commit,
        config=config,
        output=tmp_path / "public-review",
    )


def _report(case: ExportCase) -> dict[str, Any]:
    return json.loads(_report_path_for(case.output).read_text(encoding="utf-8"))


def test_mandatory_drops_remove_source_and_public_sentinels(
    export_case: ExportCase,
) -> None:
    source = export_case.source
    (source / ".ciConfig.yaml").write_text("private CI\n", encoding="utf-8")
    (source / ".mthreads-ci.yml").write_text("private YAML CI\n", encoding="utf-8")
    (source / ".mthreads-ci-setup.yml").write_text(
        "private CI setup\n", encoding="utf-8"
    )
    (source / ".ci").mkdir()
    (source / ".ci" / "test_sets.json").write_text(
        '{"private": true}\n', encoding="utf-8"
    )
    (source / "scripts").mkdir()
    (source / "scripts" / "ci_test_selector.py").write_text(
        "# private CI selector\n", encoding="utf-8"
    )
    (source / "internal").mkdir()
    (source / "internal" / "tracked.txt").write_text(
        "tracked private data\n", encoding="utf-8"
    )
    (source / "3rdparty" / "asm_render").mkdir(parents=True)
    (source / "3rdparty" / "asm_render" / "tracked.txt").write_text(
        "private renderer\n", encoding="utf-8"
    )
    (source / ".gitignore").write_text("internal/forced.txt\n", encoding="utf-8")
    (source / "internal" / "forced.txt").write_text(
        "force-added private data\n", encoding="utf-8"
    )
    _git(source, "add", "-A")
    _git(source, "add", "-f", "internal/forced.txt")
    _git(source, "commit", "-m", "add private sentinels")
    (source / "internal" / "untracked.txt").write_text(
        "untracked private data\n", encoding="utf-8"
    )

    public = export_case.public
    (public / ".ciConfig.yaml").write_text("stale private CI\n", encoding="utf-8")
    (public / ".mthreads-ci.yml").write_text("stale YAML CI\n", encoding="utf-8")
    (public / ".mthreads-ci-setup.yml").write_text("stale CI setup\n", encoding="utf-8")
    (public / ".ci").mkdir()
    (public / ".ci" / "stale.json").write_text('{"stale": true}\n', encoding="utf-8")
    (public / "scripts").mkdir()
    (public / "scripts" / "ci_test_selector.py").write_text(
        "# stale private CI selector\n", encoding="utf-8"
    )
    (public / "internal").mkdir()
    (public / "internal" / "stale.txt").write_text(
        "stale private data\n", encoding="utf-8"
    )
    (public / "3rdparty" / "asm_render").mkdir(parents=True)
    (public / "3rdparty" / "asm_render" / "stale.txt").write_text(
        "private renderer\n", encoding="utf-8"
    )
    _commit(public, "add stale private paths")

    result = export_public_repo(
        source,
        export_case.config,
        export_case.output,
    )

    assert result["result_mode"] == "commit"
    assert not (export_case.output / "internal").exists()
    assert not (export_case.output / "3rdparty" / "asm_render").exists()
    assert not (export_case.output / ".ci").exists()
    assert not (export_case.output / ".ciConfig.yaml").exists()
    assert not (export_case.output / ".mthreads-ci.yml").exists()
    assert not (export_case.output / ".mthreads-ci-setup.yml").exists()
    assert not (export_case.output / "scripts/ci_test_selector.py").exists()
    tracked = set(_git(export_case.output, "ls-files").stdout.splitlines())
    assert not any(
        path == "internal" or path.startswith("internal/") for path in tracked
    )
    assert not any(
        path == "3rdparty/asm_render" or path.startswith("3rdparty/asm_render/")
        for path in tracked
    )
    assert not any(path == ".ci" or path.startswith(".ci/") for path in tracked)
    assert ".ciConfig.yaml" not in tracked
    assert ".mthreads-ci.yml" not in tracked
    assert ".mthreads-ci-setup.yml" not in tracked
    assert "scripts/ci_test_selector.py" not in tracked
    assert result["drop_policy"]["mandatory"] == [
        "internal/",
        "3rdparty/asm_render/",
        ".ci/",
        ".ciConfig.yaml",
        ".mthreads-ci.yml",
        ".mthreads-ci-setup.yml",
        "scripts/ci_test_selector.py",
    ]
    assert set(result["dropped_paths"]["mandatory"]) == {
        "internal",
        "3rdparty/asm_render",
        ".ci",
        ".ciConfig.yaml",
        ".mthreads-ci.yml",
        ".mthreads-ci-setup.yml",
        "scripts/ci_test_selector.py",
    }
    report = _report(export_case)
    assert "<redacted>" in report["drop_policy"]["mandatory"]
    assert report["status"] == "ok"


def test_dry_run_validates_without_creating_output(
    export_case: ExportCase,
) -> None:
    result = export_public_repo(
        export_case.source,
        export_case.config,
        export_case.output,
        dry_run=True,
    )

    assert result["result_mode"] == "dry-run"
    assert result["commit"] is None
    assert result["private_agent_block"] == {
        "path": "AGENTS.md",
        "removed": 0,
    }
    assert result["private_precommit_block"] == {
        "path": ".pre-commit-config.yaml",
        "removed": 0,
    }
    assert not export_case.output.exists()
    assert _report(export_case)["status"] == "ok"


def test_internal_agent_block_is_removed_and_public_skills_remain(
    export_case: ExportCase,
) -> None:
    source = export_case.source
    (source / "AGENTS.md").write_text(
        "# Public agent rules\n\n"
        "Use public skills.\n\n"
        f"{INTERNAL_AGENT_BLOCK_START}\n"
        "Read internal/AGENTS.md and internal/skills/private/SKILL.md.\n"
        f"{INTERNAL_AGENT_BLOCK_END}\n\n"
        "Run public tests.\n",
        encoding="utf-8",
    )
    public_skill = source / "skills" / "public-skill" / "SKILL.md"
    public_skill.parent.mkdir(parents=True)
    public_skill.write_text("public skill\n", encoding="utf-8")
    private_skill = source / "internal" / "skills" / "private" / "SKILL.md"
    private_skill.parent.mkdir(parents=True)
    private_skill.write_text("private skill\n", encoding="utf-8")
    _commit(source, "add public and private agent skills")

    result = export_public_repo(
        source,
        export_case.config,
        export_case.output,
    )

    exported_agents = (export_case.output / "AGENTS.md").read_text(encoding="utf-8")
    assert exported_agents == (
        "# Public agent rules\n\nUse public skills.\n\n\nRun public tests.\n"
    )
    assert (export_case.output / "skills/public-skill/SKILL.md").is_file()
    assert not (export_case.output / "internal").exists()
    assert result["private_agent_block"] == {
        "path": "AGENTS.md",
        "removed": 1,
    }


def test_internal_precommit_block_is_removed_and_public_hooks_remain(
    export_case: ExportCase,
) -> None:
    source = export_case.source
    (source / ".pre-commit-config.yaml").write_text(
        "repos:\n"
        "  - repo: local\n"
        "    hooks:\n"
        "      - id: public-before\n"
        f"      {INTERNAL_PRECOMMIT_BLOCK_START}\n"
        "      - id: check-ci-test-map\n"
        "        entry: python scripts/ci_test_selector.py pre-commit\n"
        "        language: system\n"
        f"      {INTERNAL_PRECOMMIT_BLOCK_END}\n"
        "      - id: public-after\n",
        encoding="utf-8",
    )
    (source / "scripts").mkdir()
    (source / "scripts" / "ci_test_selector.py").write_text(
        'manifest = ".ci/test_sets.json"\n', encoding="utf-8"
    )
    (source / ".ci").mkdir()
    (source / ".ci" / "test_sets.json").write_text("{}\n", encoding="utf-8")
    _commit(source, "add private pre-commit hook")

    result = export_public_repo(
        source,
        export_case.config,
        export_case.output,
    )

    exported_config = (export_case.output / ".pre-commit-config.yaml").read_text(
        encoding="utf-8"
    )
    parsed = yaml.safe_load(exported_config)
    hook_ids = [hook["id"] for hook in parsed["repos"][0]["hooks"]]
    assert hook_ids == ["public-before", "public-after"]
    assert "MATE_INTERNAL_ONLY" not in exported_config
    assert "ci_test_selector" not in exported_config
    assert not (export_case.output / "scripts/ci_test_selector.py").exists()
    assert result["private_precommit_block"] == {
        "path": ".pre-commit-config.yaml",
        "removed": 1,
    }


@pytest.mark.parametrize(
    "content",
    [
        f"public\n{INTERNAL_AGENT_BLOCK_START}\nprivate\n",
        f"public\n{INTERNAL_AGENT_BLOCK_END}\n",
        f"{INTERNAL_AGENT_BLOCK_END}\n{INTERNAL_AGENT_BLOCK_START}\n",
        (
            f"{INTERNAL_AGENT_BLOCK_START}\n"
            f"{INTERNAL_AGENT_BLOCK_START}\n"
            f"{INTERNAL_AGENT_BLOCK_END}\n"
            f"{INTERNAL_AGENT_BLOCK_END}\n"
        ),
        (f"prefix {INTERNAL_AGENT_BLOCK_START}\n{INTERNAL_AGENT_BLOCK_END}\n"),
    ],
)
def test_malformed_internal_agent_block_fails_closed(
    export_case: ExportCase,
    content: str,
) -> None:
    (export_case.source / "AGENTS.md").write_text(content, encoding="utf-8")
    _commit(export_case.source, "add malformed private agent block")

    with pytest.raises(ExportError, match="malformed private agent block"):
        export_public_repo(
            export_case.source,
            export_case.config,
            export_case.output,
        )

    assert not export_case.output.exists()


def test_malformed_internal_precommit_block_fails_closed(
    export_case: ExportCase,
) -> None:
    (export_case.source / ".pre-commit-config.yaml").write_text(
        f"repos: []\n{INTERNAL_PRECOMMIT_BLOCK_START}\n# missing private block end\n",
        encoding="utf-8",
    )
    _commit(export_case.source, "add malformed private pre-commit block")

    with pytest.raises(ExportError, match="malformed private pre-commit block"):
        export_public_repo(
            export_case.source,
            export_case.config,
            export_case.output,
        )

    assert not export_case.output.exists()


@pytest.mark.parametrize(
    "reference",
    [
        ".ci/README.md",
        r".ci\test_sets.json",
        "scripts/ci_test_selector.py",
        r"scripts\ci_test_selector.py",
    ],
)
def test_ci_reference_fails_scan(
    export_case: ExportCase,
    reference: str,
) -> None:
    (export_case.source / "README.md").write_text(
        f"Read {reference}.\n",
        encoding="utf-8",
    )
    _commit(export_case.source, "add leaked private CI reference")

    with pytest.raises(ExportError, match="Leak scan failed"):
        export_public_repo(
            export_case.source,
            export_case.config,
            export_case.output,
        )

    assert not export_case.output.exists()


@pytest.mark.parametrize(
    "reference",
    [
        "internal/skills/private/SKILL.md",
        r"internal\skills\private\SKILL.md",
        "internal/AGENTS.md",
    ],
)
def test_internal_skill_reference_outside_private_block_fails_scan(
    export_case: ExportCase,
    reference: str,
) -> None:
    (export_case.source / "AGENTS.md").write_text(
        f"Read {reference}.\n",
        encoding="utf-8",
    )
    _commit(export_case.source, "add leaked private skill reference")

    with pytest.raises(ExportError, match="Leak scan failed"):
        export_public_repo(
            export_case.source,
            export_case.config,
            export_case.output,
        )

    assert not export_case.output.exists()


def test_sensitive_text_fails_and_report_redacts_match(
    export_case: ExportCase,
) -> None:
    marker = "SENSITIVE-VALUE-123"
    (export_case.source / "public.txt").write_text(
        f"do not publish {marker}\n", encoding="utf-8"
    )
    _commit(export_case.source, "add accidental secret")
    _write_config(
        export_case.config,
        public=export_case.public,
        submodule=export_case.submodule,
        submodule_commit=export_case.submodule_commit,
        deny_patterns=[r"SENSITIVE-[A-Z0-9-]+"],
    )

    with pytest.raises(ExportError, match="Leak scan failed"):
        export_public_repo(
            export_case.source,
            export_case.config,
            export_case.output,
        )

    report_text = _report_path_for(export_case.output).read_text(encoding="utf-8")
    assert marker not in report_text
    assert '"match"' not in report_text
    assert not export_case.output.exists()


def test_sensitive_filename_fails_without_leaking_filename(
    export_case: ExportCase,
) -> None:
    marker = "SENSITIVE-NAME"
    sensitive_file = export_case.source / "docs" / f"{marker}.txt"
    sensitive_file.parent.mkdir()
    sensitive_file.write_text("ordinary contents\n", encoding="utf-8")
    _commit(export_case.source, "add sensitive filename")
    _write_config(
        export_case.config,
        public=export_case.public,
        submodule=export_case.submodule,
        submodule_commit=export_case.submodule_commit,
        deny_patterns=[marker],
    )

    with pytest.raises(ExportError, match="Leak scan failed"):
        export_public_repo(
            export_case.source,
            export_case.config,
            export_case.output,
        )

    report_text = _report_path_for(export_case.output).read_text(encoding="utf-8")
    assert marker not in report_text


@pytest.mark.parametrize(
    "unsafe_path",
    [
        "../outside",
        "/absolute/path",
        "safe/../../outside",
        r"C:\private",
    ],
)
def test_unsafe_drop_paths_are_rejected(
    export_case: ExportCase, unsafe_path: str
) -> None:
    _write_config(
        export_case.config,
        public=export_case.public,
        submodule=export_case.submodule,
        submodule_commit=export_case.submodule_commit,
        drop_paths=[unsafe_path],
    )

    with pytest.raises(ExportError, match="relative path|unsafe path"):
        load_config(export_case.config)


@pytest.mark.parametrize(
    "submodule_path",
    [
        "3rdparty/asm_render",
        "3rdparty/asm_render/nested",
        "3rdparty",
        "internal/mate_asm",
    ],
)
def test_private_submodule_paths_are_rejected(
    export_case: ExportCase, submodule_path: str
) -> None:
    _write_config(
        export_case.config,
        public=export_case.public,
        submodule=export_case.submodule,
        submodule_commit=export_case.submodule_commit,
        submodule_path=submodule_path,
    )

    with pytest.raises(ExportError, match="overlaps a mandatory drop path"):
        load_config(export_case.config)


def test_escaping_symlink_fails_closed_and_redacts_target(
    export_case: ExportCase,
) -> None:
    marker = "SENSITIVE-LINK-TARGET"
    link = export_case.source / "docs" / "outside"
    link.parent.mkdir()
    os.symlink(f"../../{marker}", link)
    _commit(export_case.source, "add unsafe symlink")
    _write_config(
        export_case.config,
        public=export_case.public,
        submodule=export_case.submodule,
        submodule_commit=export_case.submodule_commit,
        deny_patterns=[marker],
    )

    with pytest.raises(ExportError, match="Leak scan failed"):
        export_public_repo(
            export_case.source,
            export_case.config,
            export_case.output,
        )

    report_text = _report_path_for(export_case.output).read_text(encoding="utf-8")
    assert marker not in report_text
    assert "unsafe_symlink" in report_text


def test_internal_source_with_github_push_remote_is_rejected(
    export_case: ExportCase,
) -> None:
    _git(
        export_case.source,
        "remote",
        "add",
        "publish",
        "git@github.com:MooreThreads/mate.git",
    )

    with pytest.raises(ExportError, match="GitHub push URL"):
        export_public_repo(
            export_case.source,
            export_case.config,
            export_case.output,
        )

    assert not export_case.output.exists()


def test_remote_and_gitmodules_scans_do_not_return_match_text(
    tmp_path: Path,
) -> None:
    marker = "SENSITIVE-REMOTE"
    repo, _ = _init_repo(
        tmp_path / "scan-repo",
        {
            ".gitmodules": (
                '[submodule "sample"]\n'
                "\tpath = sample\n"
                f"\turl = https://example.invalid/{marker}.git\n"
            )
        },
    )
    _git(
        repo,
        "remote",
        "add",
        "origin",
        f"https://example.invalid/{marker}.git",
    )

    hits = _scan_output_repo(repo, [marker])

    assert {hit["kind"] for hit in hits} >= {"gitmodules", "remote"}
    assert marker not in json.dumps(hits)
    assert all("match" not in hit for hit in hits)
