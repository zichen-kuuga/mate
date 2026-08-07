# Internal Skill Authoring Rules

These rules extend both the root instructions and `internal/AGENTS.md` when
creating or editing skills under `internal/skills/`.

- Put each skill in `internal/skills/<skill-name>/SKILL.md` and follow the same
  structure, frontmatter, naming, and progressive-loading rules as public
  skills.
- Choose a name that is globally unique across `skills/` and
  `internal/skills/`; prefer a name that makes the private tool or workflow
  clear instead of reusing a public name.
- For an internal extension of a public workflow, make `Public Baseline` the
  first level-two section and link public skills directly, for example:

  ```markdown
  ## Public Baseline

  Read and apply
  [build-mate](../../../skills/build-mate/SKILL.md) before this skill.
  ```

- Do not create internal-to-internal skill dependencies. Put shared private
  details in the selected skill's own `references/` directory or keep the
  workflows independent.
- Keep secrets out of skills. Refer to environment variables or secret-store
  keys instead of embedding credential values.
- Run `python scripts/validate_skills.py` after every skill change.
