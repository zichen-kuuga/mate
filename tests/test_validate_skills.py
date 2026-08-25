from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

VALIDATOR = Path(__file__).resolve().parents[1] / "scripts" / "validate_skills.py"


def _validate(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(VALIDATOR), "--repo-root", str(root)],
        check=False,
        capture_output=True,
        text=True,
    )


def _write_skill(
    root: Path,
    directory: str,
    *,
    name: str,
    body: str = "# Example\n\nFollow the workflow.\n",
    extra_frontmatter: str = "",
) -> Path:
    path = root / directory / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\n"
        f"name: {name}\n"
        "description: Use this skill for validator tests.\n"
        f"{extra_frontmatter}"
        "---\n"
        f"{body}",
        encoding="utf-8",
    )
    return path


def test_public_and_nested_skill_with_explicit_baseline(tmp_path: Path) -> None:
    _write_skill(tmp_path, "skills/build-mate", name="build-mate")
    _write_skill(
        tmp_path,
        "extensions/skills/build-mate-private",
        name="build-mate-private",
        body=(
            "# Build MATE Privately\n\n"
            "## Public Baseline\n\n"
            "Read [build-mate](../../../skills/build-mate/SKILL.md) first.\n\n"
            "## Internal Steps\n\n"
            "Apply the private additions.\n"
        ),
    )

    result = _validate(tmp_path)

    assert result.returncode == 0
    assert result.stdout == "Validated 2 repository skill(s).\n"


def test_duplicate_names_across_catalogs_fail(tmp_path: Path) -> None:
    _write_skill(tmp_path, "skills/build-mate", name="build-mate")
    _write_skill(tmp_path, "extensions/skills/build-mate", name="build-mate")

    result = _validate(tmp_path)

    assert result.returncode == 1
    assert "duplicate skill name 'build-mate'" in result.stderr


@pytest.mark.parametrize(
    ("directory", "name", "extra_frontmatter", "expected"),
    [
        ("skills/wrong-directory", "right-name", "", "directory name must match"),
        ("skills/UPPER", "UPPER", "", "lowercase kebab-case"),
        ("skills/extra", "extra", "version: 1\n", "only name and description"),
    ],
)
def test_invalid_skill_metadata_fails(
    tmp_path: Path,
    directory: str,
    name: str,
    extra_frontmatter: str,
    expected: str,
) -> None:
    _write_skill(
        tmp_path,
        directory,
        name=name,
        extra_frontmatter=extra_frontmatter,
    )

    result = _validate(tmp_path)

    assert result.returncode == 1
    assert expected in result.stderr


def test_broken_and_escaping_local_links_fail(tmp_path: Path) -> None:
    _write_skill(
        tmp_path,
        "skills/link-check",
        name="link-check",
        body=(
            "# Link Check\n\n"
            "Read [missing](references/missing.md).\n"
            "Read [outside](../../../outside.md).\n"
        ),
    )

    result = _validate(tmp_path)

    assert result.returncode == 1
    assert "does not exist" in result.stderr
    assert "escapes the repository" in result.stderr


def test_links_inside_fenced_code_are_not_resources(tmp_path: Path) -> None:
    _write_skill(
        tmp_path,
        "skills/code-example",
        name="code-example",
        body=(
            "# Code Example\n\n"
            "```markdown\n"
            "Read [placeholder](references/not-a-real-file.md).\n"
            "```\n"
        ),
    )

    result = _validate(tmp_path)

    assert result.returncode == 0


def test_public_skill_cannot_depend_on_nested_skill(tmp_path: Path) -> None:
    _write_skill(
        tmp_path,
        "skills/public-workflow",
        name="public-workflow",
        body=(
            "# Public Workflow\n\n"
            "## Public Baseline\n\n"
            "Read [nested](../../extensions/skills/nested-workflow/SKILL.md).\n"
        ),
    )
    _write_skill(
        tmp_path,
        "extensions/skills/nested-workflow",
        name="nested-workflow",
    )

    result = _validate(tmp_path)

    assert result.returncode == 1
    assert "cross-skill dependencies" in result.stderr


def test_public_baseline_must_be_first_level_two_section(tmp_path: Path) -> None:
    _write_skill(tmp_path, "skills/public-workflow", name="public-workflow")
    _write_skill(
        tmp_path,
        "extensions/skills/private-workflow",
        name="private-workflow",
        body=(
            "# Private Workflow\n\n"
            "## Preparation\n\n"
            "Prepare the environment.\n\n"
            "## Public Baseline\n\n"
            "Read [public](../../../skills/public-workflow/SKILL.md).\n"
        ),
    )

    result = _validate(tmp_path)

    assert result.returncode == 1
    assert "must be the first level-two section" in result.stderr


def test_skill_body_is_limited_to_500_lines(tmp_path: Path) -> None:
    body = "\n".join(["# Long Skill", *("Do work." for _ in range(500))])
    _write_skill(tmp_path, "skills/long-skill", name="long-skill", body=body)

    result = _validate(tmp_path)

    assert result.returncode == 1
    assert "maximum is 500" in result.stderr
