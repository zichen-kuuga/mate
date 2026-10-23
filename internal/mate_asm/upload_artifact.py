#!/usr/bin/env python3
"""Upload generated MATE-owned ASM artifacts to Artifactory."""

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from mate_mubin_gen.utils import get_base_dir, get_mate_root


MATE_MUBIN_UPLOAD_AUTH_METHOD_ENV = "MATE_MUBIN_UPLOAD_AUTH_METHOD"
MATE_MUBIN_TOKEN_ENV = "MATE_MUBIN_TOKEN"
MATE_MUBIN_USERNAME_ENV = "MATE_MUBIN_USERNAME"
MATE_MUBIN_PASSWORD_ENV = "MATE_MUBIN_PASSWORD"
ARTIFACT_DIR = "artifact"
UPLOAD_ARTIFACT_DIR = "upload"
KERNEL_MODULES = (
    "gemm",
    "flash_attention",
    "flash_attention_bwd",
    "flash_mla",
    "sage_attention",
)
VALID_MODULES = KERNEL_MODULES


@dataclass(frozen=True)
class ArtifactRepository:
    REPOSITORY_ENV = "MATE_MUBIN_REPOSITORY"
    BASE_URL_ENV = "MATE_MUBIN_REPOSITORY_BASE_URL"
    DEFAULT_REPOSITORY = "sw-compute-mate-mubin-generic-local"
    DEFAULT_BASE_URL = "https://sh-repo.mthreads.com/repo/repository"

    repository: str = DEFAULT_REPOSITORY
    base_url: str = DEFAULT_BASE_URL

    @classmethod
    def from_env(cls):
        return cls(
            repository=os.environ.get(cls.REPOSITORY_ENV, cls.DEFAULT_REPOSITORY),
            base_url=os.environ.get(cls.BASE_URL_ENV, cls.DEFAULT_BASE_URL),
        )

    @classmethod
    def resolve(cls, repository=None):
        if repository is None:
            return cls.from_env()
        if isinstance(repository, cls):
            return repository
        return cls(
            repository=str(repository),
            base_url=os.environ.get(cls.BASE_URL_ENV, cls.DEFAULT_BASE_URL),
        )

    def target_url(self, module, commit, target_subdir, file_name, dev):
        target_prefix = join_url(self.base_url, self.repository)
        if dev:
            target_prefix = join_url(target_prefix, "dev")
        target = join_url(target_prefix, module, commit)
        if target_subdir:
            target = join_url(target, target_subdir)
        return join_url(target, file_name)


def parse_modules(values):
    modules = []
    for value in values:
        for item in value.split(","):
            module = item.strip()
            if not module:
                continue
            if module == "all":
                modules.extend(VALID_MODULES)
                continue
            if module not in VALID_MODULES:
                valid = ", ".join(("all",) + VALID_MODULES)
                raise ValueError(f"Unknown module '{module}'. Valid choices: {valid}")
            modules.append(module)

    return list(dict.fromkeys(modules))


def validate_upload_id(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise argparse.ArgumentTypeError(
            "upload ID must start with a letter or digit and contain only "
            "letters, digits, '.', '_', or '-'"
        )
    return value


def current_commit(repo_root):
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "Unable to determine current commit with 'git rev-parse HEAD'."
        )
    return result.stdout.strip()


def ensure_clean_worktree(repo_root):
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo_root,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "Unable to determine worktree status with 'git status --porcelain'."
        )

    status = result.stdout.strip()
    if status:
        raise RuntimeError(
            "Refusing to upload from a dirty worktree. Commit or remove pending "
            "changes first:\n"
            f"{status}"
        )


def collect_generated_payloads(artifact_dir, modules):
    payloads = []
    missing = []

    for module in modules:
        module_dir = artifact_dir / module
        kernel_map = module_dir / "kernel_map.json"
        mubin_dir = module_dir / "mubin"

        if not kernel_map.is_file():
            missing.append(kernel_map)

        mubin_file_count = 0
        if mubin_dir.is_dir():
            mubin_file_count = sum(
                1 for path in mubin_dir.glob("*.o") if path.is_file()
            )
        if mubin_file_count == 0:
            missing.append(mubin_dir)

        if kernel_map.is_file() and mubin_file_count:
            payloads.append((module, kernel_map, mubin_dir, mubin_file_count))

    if missing:
        missing_text = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "Missing required runtime artifact payload files. Regenerate artifacts first:\n"
            f"{missing_text}"
        )
    if not payloads:
        module_text = ", ".join(modules)
        raise FileNotFoundError(
            f"No generated runtime artifact payloads found under {artifact_dir} "
            f"for modules: {module_text}"
        )
    return payloads


def copy_mubin_objects(src_dir, dst_dir):
    file_count = 0
    for src in sorted(src_dir.glob("*.o")):
        if not src.is_file():
            continue
        dst = dst_dir / src.name
        shutil.copy2(src, dst)
        file_count += 1
    return file_count


def prepare_kernel_upload_payloads(artifact_dir, generated_payloads):
    upload_root = artifact_dir / UPLOAD_ARTIFACT_DIR
    upload_root.mkdir(parents=True, exist_ok=True)

    uploads = []
    for (
        module,
        kernel_map,
        mubin_dir,
        mubin_file_count,
    ) in generated_payloads:
        module_upload_dir = upload_root / module
        if module_upload_dir.exists():
            shutil.rmtree(module_upload_dir)

        upload_mubin_dir = module_upload_dir / "mubin"
        upload_mubin_dir.mkdir(parents=True, exist_ok=True)
        upload_kernel_map = module_upload_dir / "kernel_map.json"

        shutil.copy2(kernel_map, upload_kernel_map)
        copied_mubin_count = copy_mubin_objects(mubin_dir, upload_mubin_dir)
        if copied_mubin_count != mubin_file_count:
            raise RuntimeError(
                f"Copied {copied_mubin_count} mubin files for {module}, "
                f"expected {mubin_file_count}"
            )

        uploads.append((module, "", upload_kernel_map, 1))
        uploads.append((module, "mubin", upload_mubin_dir, copied_mubin_count))

    return uploads


def prepare_upload_payloads(_repo_root, artifact_dir, modules):
    upload_root = artifact_dir / UPLOAD_ARTIFACT_DIR
    for stale_runtime_dir in (upload_root / "common", upload_root / "mate_mubin"):
        if stale_runtime_dir.exists():
            shutil.rmtree(stale_runtime_dir)
    for module in KERNEL_MODULES:
        module_upload_dir = upload_root / module
        stale_runtime_dir = module_upload_dir / "mate_mubin"
        if stale_runtime_dir.exists():
            shutil.rmtree(stale_runtime_dir)
        runtime_checksums = module_upload_dir / "checksums_runtime.txt"
        if runtime_checksums.exists():
            runtime_checksums.unlink()

    generated_payloads = collect_generated_payloads(artifact_dir, modules)
    return prepare_kernel_upload_payloads(artifact_dir, generated_payloads)


def _curl_config_quote(value):
    if "\n" in value or "\r" in value:
        raise ValueError("curl credential values must not contain newlines")
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _curl_username_auth_config():
    username = os.getenv(MATE_MUBIN_USERNAME_ENV)
    password = os.getenv(MATE_MUBIN_PASSWORD_ENV)
    if not username or not password:
        raise RuntimeError(
            f"Set {MATE_MUBIN_USERNAME_ENV} and {MATE_MUBIN_PASSWORD_ENV} "
            "before uploading artifacts."
        )
    credential = _curl_config_quote(f"{username}:{password}")
    return f'user = "{credential}"\n'


def _curl_token_auth_config():
    token = os.getenv(MATE_MUBIN_TOKEN_ENV)
    if not token:
        raise RuntimeError(f"Set {MATE_MUBIN_TOKEN_ENV} before uploading artifacts.")
    return f'header = "Authorization: Bearer {_curl_config_quote(token)}"\n'


def build_curl_config():
    method = os.getenv(MATE_MUBIN_UPLOAD_AUTH_METHOD_ENV, "username").strip().lower()
    if method == "username":
        return _curl_username_auth_config()
    if method == "token":
        return _curl_token_auth_config()
    raise RuntimeError(
        f"Unsupported MATE MUBIN auth method '{method}'. "
        "Valid choices: username, token."
    )


def join_url(*parts):
    return "/".join(str(part).strip("/") for part in parts if str(part).strip("/"))


def target_url_for(module, commit, target_subdir, file_name, dev, repository=None):
    return ArtifactRepository.resolve(repository).target_url(
        module, commit, target_subdir, file_name, dev
    )


def iter_upload_files(
    module, target_subdir, payload_path, commit, dev, repository=None
):
    if payload_path.is_dir():
        for source_path in sorted(payload_path.rglob("*")):
            if not source_path.is_file():
                continue
            file_name = source_path.relative_to(payload_path).as_posix()
            yield (
                source_path,
                target_url_for(
                    module, commit, target_subdir, file_name, dev, repository
                ),
            )
        return

    yield (
        payload_path,
        target_url_for(
            module, commit, target_subdir, payload_path.name, dev, repository
        ),
    )


def expand_upload_files(uploads, commit, dev, repository=None, arch=None):
    files = []
    for module, target_subdir, payload_path, _file_count in uploads:
        files.extend(
            iter_upload_files(
                f"{module}/{arch}" if arch else module,
                target_subdir,
                payload_path,
                commit,
                dev,
                repository,
            )
        )
    return files


def build_command(source_path, target_url):
    return [
        "curl",
        "--fail",
        "--silent",
        "--show-error",
        "--location",
        "--config",
        "-",
        "-T",
        source_path.as_posix(),
        target_url,
    ]


def format_command(command):
    return " ".join(shlex.quote(part) for part in command)


def run_command(command, curl_config, timeout, cwd, verbose=False):
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            input=curl_config,
            text=True,
            stdout=None if verbose else subprocess.PIPE,
            stderr=None if verbose else subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
        if result.returncode != 0:
            print(
                f"error: command failed with exit code {result.returncode}: "
                f"{format_command(command)}",
                file=sys.stderr,
            )
            if result.stdout:
                print(result.stdout, file=sys.stderr, end="")
            if result.stderr:
                print(result.stderr, file=sys.stderr, end="")
            return 1
    except subprocess.CalledProcessError as exc:
        print(
            f"error: command failed with exit code {exc.returncode}: "
            f"{format_command(command)}",
            file=sys.stderr,
        )
        return 1
    except subprocess.TimeoutExpired:
        print(
            f"error: command timed out after {timeout} seconds: "
            f"{format_command(command)}",
            file=sys.stderr,
        )
        return 1
    except FileNotFoundError:
        print(
            "error: failed to execute 'curl'. Ensure curl is installed "
            "and available on PATH.",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Upload generated MATE ASM artifact payloads with curl."
    )
    parser.add_argument(
        "--module",
        action="append",
        required=True,
        help=(
            "Module to upload: all, gemm, flash_attention, flash_attention_bwd, flash_mla, or "
            "sage_attention. May be comma-separated or repeated."
        ),
    )
    parser.add_argument(
        "--upload-id",
        type=validate_upload_id,
        help="Artifact path ID (default: current MATE Git commit ID). "
        "An explicit ID skips the clean-worktree check.",
    )
    parser.add_argument(
        "--dev", action="store_true", help="Upload under the dev path prefix."
    )
    parser.add_argument(
        "--arch",
        choices=("mp31",),
        help="Publish MP31 payloads under <family>/mp31/<upload-id> instead of legacy paths.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print curl upload commands instead of real uploads.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print curl commands and successful response bodies.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Timeout in seconds for each curl command.",
    )

    args = parser.parse_args(argv)
    source_root = Path(get_base_dir())
    repo_root = Path(get_mate_root())

    try:
        modules = parse_modules(args.module)
        commit = current_commit(repo_root)
        if not commit:
            raise ValueError("Current commit id is empty")
        upload_id = commit if args.upload_id is None else args.upload_id
        if args.upload_id is None:
            ensure_clean_worktree(repo_root)
        artifact_dir = source_root / ARTIFACT_DIR
        repository = ArtifactRepository.from_env()
        uploads = prepare_upload_payloads(repo_root, artifact_dir, modules)
        upload_files = expand_upload_files(
            uploads, upload_id, args.dev, repository, arch=args.arch
        )
        curl_config = None if args.dry_run else build_curl_config()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    mode_text = "DRY RUN" if args.dry_run else "REAL UPLOAD"
    print(f"Mode: {mode_text}")
    print(f"Repository: {repository.repository}")
    print(f"Commit: {commit}")
    print(f"Upload ID: {upload_id}")
    print(f"Modules: {', '.join(modules)}")
    print(f"Files included: {sum(file_count for *_, file_count in uploads)}")
    print(f"File uploads: {len(upload_files)}")

    for source_path, target_url in upload_files:
        command = build_command(source_path, target_url)
        if args.dry_run or args.verbose:
            print(format_command(command))
        if args.dry_run:
            continue
        result = run_command(
            command, curl_config, args.timeout, repo_root, verbose=args.verbose
        )
        if result != 0:
            return result

    if not args.dry_run:
        print(f"Uploaded {len(upload_files)} files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
