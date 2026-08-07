# Internal Agent Instructions

These instructions extend the root `AGENTS.md` for the private MATE workspace.
They must not appear in a generated public repository.

## Internal Skills

- Inspect the `name` and `description` frontmatter in
  `internal/skills/*/SKILL.md` together with the public catalog before planning
  a non-trivial task.
- Read a matching internal `SKILL.md` completely before acting, then load only
  the referenced resources needed for the task.
- Skill names are unique across the public and internal catalogs. Never shadow
  a public skill with an internal skill of the same name.
- If an internal skill contains a `Public Baseline` section, load each linked
  public skill in listed order before applying the internal instructions.
- Treat the public skill as the reusable baseline and the internal skill as a
  focused increment. Internal guidance may replace explicitly identified
  internal workflow steps, but it must not weaken repository-wide safety,
  testing, or release-isolation rules.

## Confidentiality

- Treat all files under `internal/` as private, even when they influence changes
  to public source files.
- Do not copy private instructions, endpoints, artifact names, credentials, or
  service details into public code, documentation, reports, or commit messages
  unless the user explicitly authorizes that disclosure.
- Generate public repositories only through
  `internal/release_tool/export_public_repo.py`; never push the private source
  repository directly to GitHub.
