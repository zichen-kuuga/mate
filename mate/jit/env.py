import pathlib

_package_root: pathlib.Path = pathlib.Path(__file__).resolve().parents[1]


MATE_DATA: pathlib.Path = _package_root / "data"
MATE_INCLUDE_DIR: pathlib.Path = _package_root / "data" / "include"
MUTLASS_INCLUDE_DIR: pathlib.Path = _package_root / "data" / "mutlass" / "include"
