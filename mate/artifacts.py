from dataclasses import dataclass
from contextlib import contextmanager
import importlib
from hashlib import sha256
import os
import shutil
import time
import uuid
import requests  # type: ignore[import-untyped]
from pathlib import Path
from typing import ClassVar
from urllib.parse import urlparse

DEFAULT_MUBIN_CACHE_DIR = Path.home() / ".cache" / "mate" / "mubin"
MATE_MUBIN_DOWNLOAD_VERBOSE_ENV = "MATE_MUBIN_DOWNLOAD_VERBOSE"
MATE_MUBIN_MODULES = ("gemm", "flash_attention", "flash_mla", "sage_attention")
MATE_VERSION_CHECK_DISABLED_ENV = "MATE_DISABLE_VERSION_CHECK"


@dataclass(frozen=True)
class ArtifactRepository:
    """Repository or local directory that stores MATE MUBIN artifacts."""

    REPOSITORY_ENV: ClassVar[str] = "MATE_MUBIN_REPOSITORY"
    BASE_URL_ENV: ClassVar[str] = "MATE_MUBIN_REPOSITORY_BASE_URL"
    DEFAULT_REPOSITORY: ClassVar[str] = "sw-mate-public-generic"
    DEFAULT_BASE_URL: ClassVar[str] = "https://sh-repo.mthreads.com/repo/repository"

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

    def url(self, path):
        parsed = urlparse(str(self.repository))
        if parsed.scheme in ("http", "https", "file"):
            return join_artifact_path(self.repository, path)
        return join_artifact_path(
            join_artifact_path(self.base_url, self.repository), path
        )

    def source(self, path):
        parsed = urlparse(str(self.repository))
        if parsed.scheme in ("http", "https", "file"):
            return self.url(path)

        repository_path = Path(self.repository)
        if repository_path.exists():
            return repository_path / path

        return self.url(path)


@dataclass(frozen=True)
class ArtifactPath:
    """Artifactory paths for MATE MUBIN artifact families."""

    GEMM: str = "gemm/77beebfa7c62e7bc24de72bfb682510793b4cd02/"
    FLASH_ATTENTION: str = "flash_attention/77beebfa7c62e7bc24de72bfb682510793b4cd02/"
    FLASH_MLA: str = "flash_mla/77beebfa7c62e7bc24de72bfb682510793b4cd02/"
    SAGE_ATTENTION: str = "sage_attention/77beebfa7c62e7bc24de72bfb682510793b4cd02/"
    COMMON: str = "common/77beebfa7c62e7bc24de72bfb682510793b4cd02/"

    @classmethod
    def for_module(cls, module: str) -> str:
        if module == "gemm":
            return cls.GEMM
        if module == "flash_attention":
            return cls.FLASH_ATTENTION
        if module == "flash_mla":
            return cls.FLASH_MLA
        if module == "sage_attention":
            return cls.SAGE_ATTENTION
        valid = ", ".join(MATE_MUBIN_MODULES)
        raise ValueError(
            f"Unknown MATE MUBIN module '{module}'. Valid choices: {valid}"
        )

    @classmethod
    def iter_module_paths(cls):
        for module in MATE_MUBIN_MODULES:
            yield module, cls.for_module(module)


class CheckSumHash:
    """SHA256 hashes of MATE MUBIN checksum manifests."""

    CHECKSUMS_FILE: str = "checksums.txt"
    RUNTIME_CHECKSUMS_FILE: str = "checksums_runtime.txt"
    GEMM: str = "42184494defd4f17fb2aa116d4eed791858ff91d39e165b0ae1d3db63cf14528"
    FLASH_ATTENTION: str = (
        "cd76b92db3609a313e919bd23ba3cba0b71f26e1846121eeba3d08a0271774eb"
    )
    FLASH_MLA: str = "ddbb2c73925d488652f5d4395d4cb9e6db4cc5072e93db412cb3a50fa0251865"
    SAGE_ATTENTION: str = (
        "267c408a086e955cb34ae7de549d727cd4e6709ddab263adb2335f9efb761bef"
    )
    GEMM_RUNTIME: str = (
        "a8a237ff1dfa21285f2e97196b523984f01dee65ba671a0766a7b63bc7b70f2d"
    )
    FLASH_ATTENTION_RUNTIME: str = (
        "64381c3febdc60306e9f28725b12a7928597f50947967a064ead1160cbc617bf"
    )
    FLASH_MLA_RUNTIME: str = (
        "d4d34d1807d9879d19f164776e4da13f93b632a273bf03b49fca24150fca3136"
    )
    SAGE_ATTENTION_RUNTIME: str = (
        "36ac5b1326b8ef490d63966cc2a87a07d69957dbbf524c7c0b3de9de5850193d"
    )

    @classmethod
    def for_module(cls, module: str) -> str:
        if module == "gemm":
            return cls.GEMM
        if module == "flash_attention":
            return cls.FLASH_ATTENTION
        if module == "flash_mla":
            return cls.FLASH_MLA
        if module == "sage_attention":
            return cls.SAGE_ATTENTION
        valid = ", ".join(MATE_MUBIN_MODULES)
        raise ValueError(
            f"Unknown MATE MUBIN module '{module}'. Valid choices: {valid}"
        )

    @classmethod
    def runtime_for_module(cls, module: str) -> str:
        if module == "gemm":
            return cls.GEMM_RUNTIME
        if module == "flash_attention":
            return cls.FLASH_ATTENTION_RUNTIME
        if module == "flash_mla":
            return cls.FLASH_MLA_RUNTIME
        if module == "sage_attention":
            return cls.SAGE_ATTENTION_RUNTIME
        valid = ", ".join(MATE_MUBIN_MODULES)
        raise ValueError(
            f"Unknown MATE MUBIN module '{module}'. Valid choices: {valid}"
        )


class ArtifactRuntime:
    """Runtime Python package layout inside MATE MUBIN artifacts."""

    PACKAGE_DIR: str = "mate_mubin"
    COMMON_FILES: tuple[str, ...] = ("__init__.py", "common.py")
    GEMM_FILES: tuple[str, ...] = (
        "__init__.py",
        "dispatch.py",
        "gemm_api.py",
        "types.py",
    )
    FLASH_ATTENTION_FILES: tuple[str, ...] = (
        "__init__.py",
        "dispatch.py",
        "flash_attention_api.py",
        "types.py",
    )
    FLASH_MLA_FILES: tuple[str, ...] = (
        "__init__.py",
        "dispatch.py",
        "flash_mla_api.py",
        "types.py",
    )
    SAGE_ATTENTION_FILES: tuple[str, ...] = (
        "__init__.py",
        "dispatch.py",
        "sage_attention_api.py",
        "types.py",
    )

    @classmethod
    def for_module(cls, module: str) -> tuple[str, ...]:
        if module == "gemm":
            return cls.GEMM_FILES
        if module == "flash_attention":
            return cls.FLASH_ATTENTION_FILES
        if module == "flash_mla":
            return cls.FLASH_MLA_FILES
        if module == "sage_attention":
            return cls.SAGE_ATTENTION_FILES
        valid = ", ".join(MATE_MUBIN_MODULES)
        raise ValueError(
            f"Unknown MATE MUBIN module '{module}'. Valid choices: {valid}"
        )


def _get_mate_version():
    try:
        from ._build_meta import __version__ as mate_version

        return mate_version
    except Exception:
        pass

    try:
        from importlib.metadata import version as package_version

        return package_version("mate")
    except Exception:
        return "unknown"


def _check_mate_mubin_version(mate_mubin):
    mate_version = _get_mate_version()
    mate_mubin_version = getattr(mate_mubin, "__version__", "unknown")
    if (
        not os.getenv(MATE_VERSION_CHECK_DISABLED_ENV)
        and mate_version not in ("unknown", "0.0.0+unknown")
        and mate_version != mate_mubin_version
    ):
        raise RuntimeError(
            f"mate-mubin version ({mate_mubin_version}) does not match "
            f"mate version ({mate_version}). Please install the same version "
            f"of both packages. Set {MATE_VERSION_CHECK_DISABLED_ENV}=1 "
            "to bypass this check."
        )


def get_packaged_mubin_dir():
    try:
        mate_mubin = importlib.import_module("mate_mubin")
    except ModuleNotFoundError as exc:
        if exc.name == "mate_mubin":
            return None
        raise

    _check_mate_mubin_version(mate_mubin)
    get_mubin_dir = getattr(mate_mubin, "get_mubin_dir", None)
    if not callable(get_mubin_dir):
        raise RuntimeError("Installed mate-mubin package does not expose get_mubin_dir")
    return Path(get_mubin_dir())


def join_artifact_path(base, path):
    return f"{str(base).rstrip('/')}/{str(path).lstrip('/')}"


def join_repository_url(repository, path):
    return ArtifactRepository.resolve(repository).url(path)


def join_source(base, path):
    return ArtifactRepository.resolve(base).source(path)


def resolve_mubin_module_dir(output_dir, module, artifact_path=None):
    artifact_path = (
        ArtifactPath.for_module(module) if artifact_path is None else artifact_path
    )
    return Path(output_dir) / str(artifact_path).strip("/")


def resolve_mubin_runtime_package_dir(output_dir):
    return Path(output_dir) / str(ArtifactPath.COMMON).strip("/")


def resolve_mubin_module_runtime_package_dir(output_dir, module, artifact_path=None):
    artifact_path = (
        ArtifactPath.for_module(module) if artifact_path is None else artifact_path
    )
    return (
        Path(output_dir) / str(artifact_path).strip("/") / ArtifactRuntime.PACKAGE_DIR
    )


def resolve_mubin_artifact_root_from_module_dir(module, module_dir):
    root = Path(module_dir)
    for _part in Path(str(ArtifactPath.for_module(module)).strip("/")).parts:
        root = root.parent
    return root


def sha256_file(path):
    digest = sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_checksums(checksums_path):
    checksums = {}
    with open(checksums_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            digest, file_name = stripped.split(None, 1)
            checksums[file_name] = digest
    return checksums


def _validate_checksum_entry(file_name):
    path = Path(file_name)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != file_name:
        raise ValueError(f"Invalid MATE MUBIN checksum entry: {file_name}")
    return path


def _is_common_runtime_checksum_entry(file_name):
    path = _validate_checksum_entry(file_name)
    return (
        len(path.parts) == 2
        and path.parts[0] == "common"
        and path.name in ArtifactRuntime.COMMON_FILES
    )


def _is_module_runtime_checksum_entry(file_name, module=None):
    path = _validate_checksum_entry(file_name)
    if not (
        len(path.parts) == 2
        and path.parts[0] == ArtifactRuntime.PACKAGE_DIR
        and path.suffix == ".py"
    ):
        return False
    return module is None or path.name in ArtifactRuntime.for_module(module)


def _is_runtime_checksum_entry(file_name, module=None):
    return _is_common_runtime_checksum_entry(
        file_name
    ) or _is_module_runtime_checksum_entry(file_name, module)


def _has_runtime_checksum_entries(checksums, module):
    required_entries = {
        *(f"common/{file_name}" for file_name in ArtifactRuntime.COMMON_FILES),
        *(
            f"{ArtifactRuntime.PACKAGE_DIR}/{file_name}"
            for file_name in ArtifactRuntime.for_module(module)
        ),
    }
    return required_entries.issubset(checksums)


def _env_flag_enabled(name):
    value = os.getenv(name, "").strip().lower()
    return value not in ("", "0", "false", "no", "off")


@contextmanager
def _artifact_file_lock(lock_path):
    from tvm_ffi.utils import FileLock

    Path(lock_path).parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock_path)):
        yield


def download_file_with_requests(source, destination, timeout=300):
    destination = Path(destination)
    temp_path = destination.with_name(
        f".{destination.name}.{uuid.uuid4().hex}.download"
    )
    verbose = _env_flag_enabled(MATE_MUBIN_DOWNLOAD_VERBOSE_ENV)

    try:
        if verbose:
            print("Downloading MATE MUBIN artifact:")
            print(f"  GET {source}")
        with requests.get(str(source), timeout=timeout, stream=True) as response:
            response.raise_for_status()
            with open(temp_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)

        os.replace(temp_path, destination)
        if verbose:
            print("Downloaded MATE MUBIN artifact:")
            print(f"  {source}")
            print(f"  -> {destination}")
        return True
    except (OSError, requests.RequestException) as exc:
        if verbose:
            print("Failed to download MATE MUBIN artifact:")
            print(f"  {source}")
            print(f"  {exc}")
        return False
    finally:
        if temp_path.exists():
            temp_path.unlink()


def download_file(source, destination, retries=4, delay=5, timeout=300):
    """Copy local source or download an HTTPS repository source to destination."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_name(f"{destination.name}.{uuid.uuid4().hex}.tmp")
    parsed = urlparse(str(source))
    lock_path = destination.with_name(f"{destination.name}.lock")

    with _artifact_file_lock(lock_path):
        try:
            if parsed.scheme == "file":
                local_source = Path(parsed.path)
                try:
                    shutil.copyfile(local_source, temp_path)
                    os.replace(temp_path, destination)
                    return True
                except OSError:
                    return False

            if parsed.scheme in ("http", "https"):
                for attempt in range(retries):
                    if download_file_with_requests(
                        source, destination, timeout=timeout
                    ):
                        return True
                    if attempt == retries - 1:
                        return False
                    time.sleep(delay * (2**attempt))
                return False

            if parsed.scheme not in ("", "file"):
                return False

            local_source = Path(source)
            if local_source.exists():
                try:
                    shutil.copyfile(local_source, temp_path)
                    os.replace(temp_path, destination)
                    return True
                except OSError:
                    return False
            if isinstance(source, Path) or local_source.is_absolute():
                return False

            for attempt in range(retries):
                request_source = ArtifactRepository.from_env().url(source)
                if download_file_with_requests(
                    request_source, destination, timeout=timeout
                ):
                    return True
                if attempt == retries - 1:
                    return False
                time.sleep(delay * (2**attempt))
            return False
        finally:
            if temp_path.exists():
                temp_path.unlink()


def resolve_mubin_artifact_path(file_name):
    path = _validate_checksum_entry(file_name)
    if file_name == "kernel_map.json":
        return Path(file_name)
    if len(path.parts) == 1 and path.suffix == ".mu":
        return Path("mubin") / path.name
    if len(path.parts) == 2 and path.parts[0] == "mubin" and path.suffix == ".mu":
        return path
    raise ValueError(f"Unsupported MATE MUBIN checksum entry: {file_name}")


def resolve_mubin_checksum_source_path(module_artifact_path, file_name):
    return join_artifact_path(
        module_artifact_path,
        resolve_mubin_artifact_path(file_name).as_posix(),
    )


def resolve_mubin_checksum_destination(mubin_root, module, file_name):
    module_dir = resolve_mubin_module_dir(mubin_root, module)
    return module_dir / resolve_mubin_artifact_path(file_name)


def resolve_mubin_runtime_checksum_source_path(module_artifact_path, file_name):
    if _is_common_runtime_checksum_entry(file_name):
        return join_artifact_path(ArtifactPath.COMMON, Path(file_name).name)
    if _is_module_runtime_checksum_entry(file_name):
        return join_artifact_path(module_artifact_path, file_name)
    raise ValueError(f"Unsupported MATE MUBIN runtime checksum entry: {file_name}")


def resolve_mubin_runtime_checksum_destination(mubin_root, module, file_name):
    if _is_common_runtime_checksum_entry(file_name):
        return resolve_mubin_runtime_package_dir(mubin_root) / Path(file_name).name
    if _is_module_runtime_checksum_entry(file_name, module):
        return (
            resolve_mubin_module_runtime_package_dir(mubin_root, module)
            / Path(file_name).name
        )
    raise ValueError(f"Unsupported MATE MUBIN runtime checksum entry: {file_name}")


def _check_mubin_module(module):
    if module not in MATE_MUBIN_MODULES:
        valid = ", ".join(MATE_MUBIN_MODULES)
        raise ValueError(
            f"Unknown MATE MUBIN module '{module}'. Valid choices: {valid}"
        )


def resolve_mubin_output_dir(output_dir=None):
    if output_dir is not None:
        return Path(output_dir)
    env_mubin_dir = os.getenv("MATE_MUBIN_DIR")
    return Path(env_mubin_dir) if env_mubin_dir else DEFAULT_MUBIN_CACHE_DIR


def resolve_active_mubin_dir():
    packaged_mubin_dir = get_packaged_mubin_dir()
    if packaged_mubin_dir is not None:
        return packaged_mubin_dir, "mate-mubin package"

    output_dir = resolve_mubin_output_dir()
    if os.getenv("MATE_MUBIN_DIR"):
        source = "MATE_MUBIN_DIR"
    else:
        source = "default cache"
    return output_dir, source


def _download_mubin_checksum_manifests(
    module, output_dir, repository, artifact_path, checksums_sha256
):
    module_dir = resolve_mubin_module_dir(output_dir, module, artifact_path)
    checksums_dest = module_dir / CheckSumHash.CHECKSUMS_FILE
    runtime_checksums_dest = module_dir / CheckSumHash.RUNTIME_CHECKSUMS_FILE

    checksums_rel = join_artifact_path(artifact_path, CheckSumHash.CHECKSUMS_FILE)
    runtime_checksums_rel = join_artifact_path(
        artifact_path, CheckSumHash.RUNTIME_CHECKSUMS_FILE
    )

    if not download_file(join_source(repository, checksums_rel), checksums_dest):
        raise RuntimeError(f"Failed to download checksums for MATE MUBIN {module}")
    if not download_file(
        join_source(repository, runtime_checksums_rel), runtime_checksums_dest
    ):
        raise RuntimeError(
            f"Failed to download runtime checksums for MATE MUBIN {module}"
        )

    if not os.getenv("MATE_MUBIN_CHECKSUM_DISABLED"):
        if sha256_file(checksums_dest) != checksums_sha256:
            raise RuntimeError(f"Checksum manifest mismatch for MATE MUBIN {module}")
        if sha256_file(runtime_checksums_dest) != CheckSumHash.runtime_for_module(
            module
        ):
            raise RuntimeError(
                f"Runtime checksum manifest mismatch for MATE MUBIN {module}"
            )

    checksums = parse_checksums(checksums_dest)
    runtime_checksums = parse_checksums(runtime_checksums_dest)

    if not _has_runtime_checksum_entries(runtime_checksums, module):
        raise RuntimeError(
            f"Runtime checksum manifest for MATE MUBIN {module} is missing required "
            "runtime entries"
        )

    return checksums, runtime_checksums, [checksums_dest, runtime_checksums_dest]


def _download_mubin_runtime_artifacts(
    module, output_dir, repository, artifact_path, runtime_checksums
):
    downloaded = []
    for file_name, digest in sorted(runtime_checksums.items()):
        if not _is_runtime_checksum_entry(file_name, module):
            raise ValueError(
                f"Unsupported MATE MUBIN runtime checksum entry: {file_name}"
            )
        artifact_rel = resolve_mubin_runtime_checksum_source_path(
            artifact_path, file_name
        )
        destination = resolve_mubin_runtime_checksum_destination(
            output_dir, module, file_name
        )
        if not download_file(join_source(repository, artifact_rel), destination):
            raise RuntimeError(
                f"Failed to download MATE MUBIN runtime artifact: {file_name}"
            )
        if (
            not os.getenv("MATE_MUBIN_CHECKSUM_DISABLED")
            and sha256_file(destination) != digest
        ):
            raise RuntimeError(
                f"Checksum mismatch for MATE MUBIN runtime artifact: {file_name}"
            )
        downloaded.append(destination)
    return downloaded


def _load_verified_mubin_checksum_manifests(
    module, module_dir, checksums_sha256, checksum_disabled
):
    payload_checksums_path = module_dir / CheckSumHash.CHECKSUMS_FILE
    runtime_checksums_path = module_dir / CheckSumHash.RUNTIME_CHECKSUMS_FILE
    if not payload_checksums_path.is_file() or not runtime_checksums_path.is_file():
        return None

    if (
        not checksum_disabled
        and sha256_file(payload_checksums_path) != checksums_sha256
    ):
        return None
    expected_runtime_hash = CheckSumHash.runtime_for_module(module)
    if (
        not checksum_disabled
        and sha256_file(runtime_checksums_path) != expected_runtime_hash
    ):
        return None

    checksums = parse_checksums(payload_checksums_path)
    runtime_checksums = parse_checksums(runtime_checksums_path)
    if not _has_runtime_checksum_entries(runtime_checksums, module):
        return None

    return checksums, runtime_checksums


def _verify_mubin_runtime_artifacts(
    module, module_dir, runtime_checksums, checksum_disabled
):
    mubin_root = resolve_mubin_artifact_root_from_module_dir(module, module_dir)

    for file_name, digest in sorted(runtime_checksums.items()):
        if not _is_runtime_checksum_entry(file_name, module):
            return False
        artifact_path = resolve_mubin_runtime_checksum_destination(
            mubin_root, module, file_name
        )
        if not artifact_path.is_file():
            return False
        if not checksum_disabled and sha256_file(artifact_path) != digest:
            return False
    return True


def _download_mubin_module_artifacts(
    module,
    output_dir,
    repository=None,
    artifact_path=None,
    checksums_sha256=None,
    payload_filter=None,
):
    _check_mubin_module(module)

    repository = ArtifactRepository.resolve(repository)
    artifact_path = (
        ArtifactPath.for_module(module) if artifact_path is None else artifact_path
    )
    checksums_sha256 = (
        CheckSumHash.for_module(module)
        if checksums_sha256 is None
        else checksums_sha256
    )

    output_dir = Path(output_dir)
    module_dir = resolve_mubin_module_dir(output_dir, module, artifact_path)
    module_dir.mkdir(parents=True, exist_ok=True)

    checksums, runtime_checksums, downloaded = _download_mubin_checksum_manifests(
        module,
        output_dir,
        repository,
        artifact_path,
        checksums_sha256,
    )
    downloaded.extend(
        _download_mubin_runtime_artifacts(
            module,
            output_dir,
            repository,
            artifact_path,
            runtime_checksums,
        )
    )
    for file_name, digest in sorted(checksums.items()):
        if payload_filter is not None and not payload_filter(file_name):
            continue
        artifact_rel = resolve_mubin_checksum_source_path(artifact_path, file_name)
        destination = resolve_mubin_checksum_destination(output_dir, module, file_name)
        if not download_file(join_source(repository, artifact_rel), destination):
            raise RuntimeError(f"Failed to download MATE MUBIN artifact: {file_name}")
        if (
            not os.getenv("MATE_MUBIN_CHECKSUM_DISABLED")
            and sha256_file(destination) != digest
        ):
            raise RuntimeError(
                f"Checksum mismatch for MATE MUBIN artifact: {file_name}"
            )
        downloaded.append(destination)
    return downloaded


def download_mubin_module_artifacts(
    module,
    output_dir,
    repository=None,
    artifact_path=None,
    checksums_sha256=None,
):
    return _download_mubin_module_artifacts(
        module,
        output_dir,
        repository=repository,
        artifact_path=artifact_path,
        checksums_sha256=checksums_sha256,
    )


def download_mubin_module_runtime_artifacts(
    module,
    output_dir,
    repository=None,
    artifact_path=None,
    checksums_sha256=None,
):
    downloaded = _download_mubin_module_artifacts(
        module,
        output_dir,
        repository=repository,
        artifact_path=artifact_path,
        checksums_sha256=checksums_sha256,
        payload_filter=lambda file_name: file_name == "kernel_map.json",
    )
    if not any(path.name == "kernel_map.json" for path in downloaded):
        raise RuntimeError(f"Missing kernel_map.json checksum for MATE MUBIN {module}")
    return downloaded


def _verify_mubin_module_artifacts(
    module,
    module_dir,
    checksums_sha256=None,
    payload_filter=None,
):
    _check_mubin_module(module)
    module_dir = Path(module_dir)
    checksums_sha256 = (
        CheckSumHash.for_module(module)
        if checksums_sha256 is None
        else checksums_sha256
    )
    checksum_disabled = os.getenv("MATE_MUBIN_CHECKSUM_DISABLED")
    verified_checksums = _load_verified_mubin_checksum_manifests(
        module, module_dir, checksums_sha256, checksum_disabled
    )
    if verified_checksums is None:
        return False

    checksums, runtime_checksums = verified_checksums
    if not _verify_mubin_runtime_artifacts(
        module, module_dir, runtime_checksums, checksum_disabled
    ):
        return False

    matched_payload = False
    for file_name, digest in checksums.items():
        if payload_filter is not None and not payload_filter(file_name):
            continue
        matched_payload = True
        artifact_path = module_dir / resolve_mubin_artifact_path(file_name)
        if not artifact_path.is_file():
            return False
        if not checksum_disabled and sha256_file(artifact_path) != digest:
            return False
    if payload_filter is not None and not matched_payload:
        return False
    return True


def verify_mubin_module_artifacts(module, module_dir, checksums_sha256=None):
    return _verify_mubin_module_artifacts(
        module,
        module_dir,
        checksums_sha256=checksums_sha256,
    )


def verify_mubin_module_runtime_artifacts(module, module_dir, checksums_sha256=None):
    return _verify_mubin_module_artifacts(
        module,
        module_dir,
        checksums_sha256=checksums_sha256,
        payload_filter=lambda file_name: file_name == "kernel_map.json",
    )


def ensure_mubin_kernel_artifact(module, module_dir, kernel_file_name, repository=None):
    _check_mubin_module(module)

    path = Path(kernel_file_name)
    if path.is_absolute() or path.name != str(kernel_file_name) or ".." in path.parts:
        raise ValueError(f"Invalid MATE MUBIN kernel file name: {kernel_file_name}")
    file_name = str(kernel_file_name)
    if not file_name.endswith(".mu"):
        file_name = f"{file_name}.mu"

    module_dir = Path(module_dir)
    mubin_root = resolve_mubin_artifact_root_from_module_dir(module, module_dir)
    if not verify_mubin_module_runtime_artifacts(module, module_dir):
        if os.getenv("MATE_MUBIN_NO_DOWNLOAD"):
            raise RuntimeError(
                f"MATE MUBIN runtime artifacts for {module} are not available locally"
            )
        download_mubin_module_runtime_artifacts(
            module, mubin_root, repository=repository
        )
        if not verify_mubin_module_runtime_artifacts(module, module_dir):
            raise RuntimeError(
                f"Downloaded MATE MUBIN runtime artifacts for {module} failed "
                "verification"
            )

    checksums_path = module_dir / CheckSumHash.CHECKSUMS_FILE
    checksums = parse_checksums(checksums_path)
    digest = checksums.get(file_name)
    if digest is None:
        raise RuntimeError(f"Missing checksum for MATE MUBIN artifact: {file_name}")

    destination = module_dir / resolve_mubin_artifact_path(file_name)
    checksum_disabled = os.getenv("MATE_MUBIN_CHECKSUM_DISABLED")
    verbose = _env_flag_enabled(MATE_MUBIN_DOWNLOAD_VERBOSE_ENV)
    if destination.is_file():
        if checksum_disabled or sha256_file(destination) == digest:
            if verbose:
                print(f"Using local MATE MUBIN kernel for {module}: {destination}")
            return destination
        if verbose:
            print(f"Refreshing MATE MUBIN kernel for {module}: {destination}")

    if os.getenv("MATE_MUBIN_NO_DOWNLOAD"):
        raise RuntimeError(f"MATE MUBIN artifact is not available locally: {file_name}")

    if verbose:
        print(f"Downloading MATE MUBIN kernel for {module}: {file_name}")
    repository = ArtifactRepository.resolve(repository)
    artifact_rel = join_artifact_path(
        ArtifactPath.for_module(module), resolve_mubin_artifact_path(file_name)
    )
    if not download_file(join_source(repository, artifact_rel), destination):
        raise RuntimeError(f"Failed to download MATE MUBIN artifact: {file_name}")
    if not checksum_disabled and sha256_file(destination) != digest:
        raise RuntimeError(f"Checksum mismatch for MATE MUBIN artifact: {file_name}")
    return destination


def ensure_mubin_module_artifacts(module, cache_dir=None, repository=None):
    """Ensure runtime/bootstrap artifacts; kernels are downloaded lazily."""

    _check_mubin_module(module)

    verbose = _env_flag_enabled(MATE_MUBIN_DOWNLOAD_VERBOSE_ENV)
    packaged_mubin_dir = get_packaged_mubin_dir()
    if packaged_mubin_dir is not None:
        module_dir = resolve_mubin_module_dir(packaged_mubin_dir, module)
        if verify_mubin_module_artifacts(module, module_dir):
            if verbose:
                print(
                    f"Using installed mate-mubin artifacts for {module}: {module_dir}"
                )
            return module_dir
        if verbose:
            print(
                f"Installed mate-mubin artifacts for {module} failed verification: "
                f"{module_dir}"
            )
        raise RuntimeError(
            f"Installed mate-mubin artifacts for {module} are missing or failed "
            "verification"
        )

    cache_root = resolve_mubin_output_dir(cache_dir)
    module_dir = resolve_mubin_module_dir(cache_root, module)
    if verify_mubin_module_runtime_artifacts(module, module_dir):
        if verbose:
            print(
                f"Using local MATE MUBIN runtime artifacts for {module}: {module_dir}"
            )
        return module_dir

    if os.getenv("MATE_MUBIN_NO_DOWNLOAD"):
        if verbose:
            print(f"MATE MUBIN artifacts for {module} are not available locally")
        raise RuntimeError(
            f"MATE MUBIN artifacts for {module} are not available locally"
        )

    if verbose:
        print(
            f"Downloading MATE MUBIN runtime artifacts for {module} into {cache_root}"
        )
    download_mubin_module_runtime_artifacts(module, cache_root, repository=repository)
    if not verify_mubin_module_runtime_artifacts(module, module_dir):
        raise RuntimeError(
            f"Downloaded MATE MUBIN runtime artifacts for {module} failed verification"
        )
    if verbose:
        print(
            f"Using downloaded MATE MUBIN runtime artifacts for {module}: {module_dir}"
        )
    return module_dir


def download_mubin_artifacts(output_dir, modules=MATE_MUBIN_MODULES, repository=None):
    output_dir = resolve_mubin_output_dir(output_dir)
    downloaded = []
    for module in modules:
        downloaded.extend(
            download_mubin_module_artifacts(
                module,
                output_dir,
                repository=repository,
            )
        )
    return downloaded


def download_artifacts(output_dir=None, modules=MATE_MUBIN_MODULES, repository=None):
    return download_mubin_artifacts(output_dir, modules=modules, repository=repository)


def get_mubin_artifacts_status(output_dir=None, modules=MATE_MUBIN_MODULES):
    output_dir = resolve_mubin_output_dir(output_dir)
    statuses = []
    for module in modules:
        _check_mubin_module(module)
        module_dir = resolve_mubin_module_dir(output_dir, module)
        if verify_mubin_module_artifacts(module, module_dir):
            status = "Downloaded"
        elif verify_mubin_module_runtime_artifacts(module, module_dir):
            status = "Runtime only"
        elif module_dir.exists():
            status = "Incomplete"
        else:
            status = "Missing"
        statuses.append((module, status, module_dir))
    return tuple(statuses)


def get_active_mubin_artifacts_status(modules=MATE_MUBIN_MODULES):
    active_dir, source = resolve_active_mubin_dir()
    return active_dir, source, get_mubin_artifacts_status(active_dir, modules)


def clear_mubin_artifacts(output_dir=None):
    output_dir = resolve_mubin_output_dir(output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)
        return output_dir, True
    return output_dir, False
