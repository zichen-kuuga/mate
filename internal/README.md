# MATE internal development and public export

This directory is intentionally tracked in the private MATE repository. It can
contain internal-only development configuration, release manifests, and tools,
but it must never be pushed from the private repository to GitHub.

Git ignore rules are not a security boundary for tracked files. Public releases
therefore use a separate generated Git repository:

```text
private MATE repository
        |
        | internal/release_tool/export_public_repo.py
        | archive + mandatory drops + rewrites + leak scans
        v
temporary public repository
        |
        | human review
        v
manual git push to GitHub
```

Do not add a GitHub push URL to the private source repository. The exporter
rejects that configuration, never pushes by itself, and always removes
`internal/`, `.ci/`, `.ciConfig.yaml`, the private CI selector, and the private
renderer submodule even if a release manifest omits them.

## Internal development image

The internal image branches directly from the shared, UID/GID-independent
`mate-dev-base`. The private compiler and assembler are installed once in
`mate-internal-base`; the same small user layer used by the public image is
then applied to produce `mate-internal:uid-<uid>-gid-<gid>`:

```text
mate-dev-base
    + private compiler/assembler = mate-internal-base
    + current UID/GID user       = mate-internal
```

Private archives stay outside the checkout. The Makefile deliberately has no
default artifact directory, so specify it explicitly when building the
internal base. For the current archive layout:

```bash
export MATE_INTERNAL_ARTIFACTS="$HOME/internal_artifact"
make -C internal build
make -C internal up
make -C internal shell
```

The public build context excludes all of `internal/`. The internal Docker
build uses `internal/` as its own context and mounts the explicitly selected
directory read-only as `internal_artifacts`; archive files are never copied
into either build context. Changing UID/GID rebuilds only the final user layer
and does not reinstall the private tools. Optional checksums can be supplied
before building:

```bash
export MATE_INTERNAL_MTCC_SHA256=<sha256>
export MATE_INTERNAL_MUSA_ASM_SHA256=<sha256>
make -C internal build
```

The default archive basenames match the current artifacts:

```text
mtcc-x86_64-linux-gnu-ubuntu.tar.gz
musa_asm.tar.gz
```

Set `MATE_INTERNAL_MTCC_ARCHIVE` or `MATE_INTERNAL_MUSA_ASM_ARCHIVE` when a
delivery uses different basenames. Directory components are rejected; select
the directory only through `MATE_INTERNAL_ARTIFACTS`.

Individual build targets are available as
`public-base-build`, `internal-base-build`, and `user-build`. An internal base
published to an access-controlled registry can be reused without rebuilding:

```bash
export MATE_INTERNAL_BASE_IMAGE=registry.internal.example/mate-internal-base:version
docker pull "${MATE_INTERNAL_BASE_IMAGE}"
export MATE_INTERNAL_BASE_CONTEXT="docker-image://${MATE_INTERNAL_BASE_IMAGE}"
make -C internal user-build
```

No Make target pushes an image automatically. A shared Docker daemon is a
cache boundary, not a confidentiality boundary; users with Docker access can
inspect private images and containers.

The public `compose.local.yaml.example` can also customize the internal
service. Set `MATE_COMPOSE_OVERRIDE=compose.local.yaml` when invoking the
internal Makefile; its override is applied after `internal/compose.override.yaml`.

Use `internal/.devcontainer/devcontainer.json` for the internal VS Code Dev
Container. Like the public configuration, it does not initialize submodules,
install MATE, or change Git hooks automatically.

## Public and internal agent skills

Public agent skills live in `skills/<skill-name>/SKILL.md` and remain available
in generated GitHub repositories. Private extensions live in
`internal/skills/<skill-name>/SKILL.md`. The root `AGENTS.md` discovers the
public catalog directly and contains a marked private routing block that adds
the internal catalog in private workspaces.

Skill names must be unique across both catalogs. An internal skill can extend a
public workflow by linking it from the first `Public Baseline` section; agents
apply the public baseline before the internal increment. Public skills cannot
depend on internal skills.

Validate both catalogs with:

```bash
python scripts/validate_skills.py
```

## Internal ASM artifact generation

MATE-owned ASM kernels and artifact generation live under
`internal/mate_asm/`. The private renderer is the `3rdparty/asm_render`
submodule; it supplies rendering infrastructure only. Use the
`mate-asm-workflow` internal skill for ASM source, generator, generation, and
upload changes. Use `mate-mubin-kernel-integration` for downstream runtime
dispatch, launcher ABI, artifact pin, packaging, and API integration.

From the MATE root:

```bash
python3 internal/mate_asm/gen.py --module <family> --verbose
python3 internal/mate_asm/upload_artifact.py --module <family> --dry-run
```

The generator and renderer are both excluded from public exports and release
packages.

The public exporter always drops `internal/`, the private renderer submodule,
`.ci/`, `.ciConfig.yaml`, and the private CI selector script. It removes marked
private blocks from the root `AGENTS.md` and `.pre-commit-config.yaml`.
Malformed markers, leaked internal skill references, or remaining private CI
references fail closed before a public repository is generated.

## Generate a public repository

Copy the example manifest, replace the public MUTLASS commit, and keep the
release-specific manifest under `internal/release_tool/`:

```bash
cp internal/release_tool/public_export.example.yaml \
  internal/release_tool/vNEXT.yaml
${EDITOR:-vi} internal/release_tool/vNEXT.yaml
```

Run a full validation without producing an output repository:

```bash
python internal/release_tool/export_public_repo.py \
  --config internal/release_tool/vNEXT.yaml \
  --output-dir ../mate-public-review \
  --source-ref HEAD \
  --dry-run
```

Then generate the review repository:

```bash
python internal/release_tool/export_public_repo.py \
  --config internal/release_tool/vNEXT.yaml \
  --output-dir ../mate-public-review \
  --source-ref HEAD
```

Review the generated report next to the output directory, inspect the complete
tree and commit, and only then push from the generated repository:

```bash
git -C ../mate-public-review status
git -C ../mate-public-review show --stat --oneline HEAD
git -C ../mate-public-review ls-files
git -C ../mate-public-review push origin main
```

The exporter scans file names, UTF-8 text, generated `.gitmodules`, Git
remotes, and symbolic-link targets. Unsafe relative paths and links that escape
the exported tree fail closed. Match text is omitted from JSON reports.

## CI credentials

Private CI test-impact selection is documented in
[`.ci/README.md`](../.ci/README.md).

Private CI credentials must be injected by the CI secret store at runtime.
Never commit webhook URLs, access tokens, or generated `.env` files. The
tracked `.ciConfig.yaml` intentionally contains an empty notification field
and is also a mandatory public-export drop.
