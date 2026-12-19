"""Exact-name isolated Cython FFI loader. Top-level/installation are stdlib only.

Install only in a fresh admitted process, before its first dgl import. All DGL
Python sources and libdgl remain in their original installed locations. Never
switch FFI after live DGL objects exist; run ctypes/Cython A/B in fresh processes.
"""
import hashlib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import sys
import sysconfig

from thesisgnn.paths import ROOT, BUILD
DEFAULT_OVERLAY = BUILD / "dgl-cython-ffi"
FULLNAME = "dgl._ffi._cy3.core"
_ACTIVE = None


def _sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _read_manifest(overlay_path):
    path = Path(overlay_path) if overlay_path is not None else DEFAULT_OVERLAY
    if path.is_dir():
        path = path / "build-manifest.json"
    path = path.resolve(strict=True)
    if path.stat().st_size > 4 * 1024 * 1024:
        raise RuntimeError("Oversized isolated FFI manifest")
    manifest = json.loads(path.read_text())
    if (manifest.get("schema") != "dgl-custom09-isolated-cython-ffi-v1-build" or
            manifest.get("status") != "built-not-runtime-qualified"):
        raise RuntimeError("Unknown isolated Cython build manifest")
    return path, manifest


class _ExactCoreFinder(importlib.abc.MetaPathFinder):
    def __init__(self, path):
        self.path = Path(path)

    def find_spec(self, fullname, path=None, target=None):
        if fullname == FULLNAME:
            return importlib.util.spec_from_file_location(fullname, str(self.path))
        return None


def install(overlay_path=None):
    """Register only the built core before dgl import; perform no framework load."""
    global _ACTIVE
    if os.environ.get('THESISGNN_FFI', 'cython') == 'installed':
        return {'installed': False, 'mode': 'installed DGL FFI; different performance configuration'}
    manifest_path, manifest = _read_manifest(overlay_path)
    if _ACTIVE is not None:
        if _ACTIVE["manifest_path"] != str(manifest_path):
            raise RuntimeError("Do not change FFI overlays within one process")
        return {"installed": True, "already_installed": True, **_ACTIVE}
    if any(name == "dgl" or name.startswith("dgl.") for name in sys.modules):
        raise RuntimeError("Install isolated FFI before the first dgl import")
    if sys.version_info[:2] != (3, 9) or manifest["python"]["SOABI"] != sysconfig.get_config_var("SOABI"):
        raise RuntimeError("Built core Python ABI differs")
    spec = importlib.util.find_spec('dgl')
    if spec is None:
        raise RuntimeError('Install custom DGL before using the FFI')
    original_package = Path(spec.origin).parent.resolve(strict=True)
    if Path(manifest["original_package"]).resolve(strict=True) != original_package:
        raise RuntimeError("Only the original custom DGL package is supported")
    library = Path(manifest["original_library"]["path"]).resolve(strict=True)
    if library != original_package / "libdgl.so":
        raise RuntimeError("Unexpected original libdgl target")
    status = library.stat()
    for key, actual in (("size_bytes", status.st_size), ("device", status.st_dev), ("inode", status.st_ino)):
        if manifest["original_library"][key] != actual:
            raise RuntimeError("Original libdgl identity changed: " + key)
    core = Path(manifest["core_extension"]["path"]).resolve(strict=True)
    core.relative_to(manifest_path.parent)
    if (core.name != "core" + sysconfig.get_config_var("EXT_SUFFIX") or
            core.stat().st_size != manifest["core_extension"]["size_bytes"] or
            _sha(core) != manifest["core_extension"]["sha256"]):
        raise RuntimeError("Isolated core bytes/ABI changed")
    for relative, expected in manifest["source_sha256"].items():
        path = ROOT / relative
        if Path(relative).is_absolute() or ".." in Path(relative).parts or _sha(path) != expected:
            raise RuntimeError("Bound original/helper source changed: " + relative)
    finder = _ExactCoreFinder(core)
    sys.meta_path.insert(0, finder)
    # 'cython' propagates import failures instead of silently using ctypes.
    previous = {key: os.environ.get(key) for key in ("DGL_FFI", "DGL_LIBRARY_PATH")}
    os.environ["DGL_FFI"] = "cython"
    os.environ["DGL_LIBRARY_PATH"] = str(original_package)
    _ACTIVE = {
        "manifest_path": str(manifest_path), "manifest_sha256": _sha(manifest_path),
        "core_extension_path": str(core), "core_extension_sha256": manifest["core_extension"]["sha256"],
        "original_package": str(original_package), "original_library": manifest["original_library"],
        "previous_environment": previous,
        "mechanism": "exact-name MetaPathFinder; no installed package replacement",
    }
    return {"installed": True, "already_installed": False, **_ACTIVE}


def probe(*, strict=True, include_library_hash=False):
    """Observe already-loaded modules/library, without importing DGL itself.

    Use strict=False to record the original ctypes arm. Hashing the 50 MB
    original library is optional and belongs outside the timed training region.
    """
    dgl = sys.modules.get("dgl")
    base = sys.modules.get("dgl._ffi.base")
    function = sys.modules.get("dgl._ffi.function")
    core = sys.modules.get(FULLNAME)
    if dgl is None or base is None or function is None:
        raise RuntimeError("Probe only after an admitted actual dgl import")
    library = Path(base._LIB._name).resolve(strict=True)
    mapped = sorted({str(Path(line.split()[-1]).resolve())
                     for line in Path("/proc/self/maps").read_text().splitlines()
                     if len(line.split()) >= 6 and line.split()[-1].endswith("libdgl.so")})
    record = {
        "dgl_version": dgl.__version__, "dgl_module_path": str(Path(dgl.__file__).resolve()),
        "ffi_function_module_path": str(Path(function.__file__).resolve()),
        "ffi_base_module_path": str(Path(base.__file__).resolve()),
        "actual_function_base_module": function._FunctionBase.__module__,
        "actual_core_module_path": str(Path(core.__file__).resolve()) if core is not None else None,
        "actual_FFI_mode": base._FFI_MODE, "original_library_realpath": str(library),
        "mapped_libdgl_realpaths": mapped,
        "original_library_sha256": _sha(library) if include_library_hash else None,
        "library_hash_observed": bool(include_library_hash), "active_overlay": _ACTIVE,
        "runtime_numerical_or_performance_qualification": False,
    }
    if strict:
        if _ACTIVE is None:
            raise RuntimeError("No isolated overlay was installed")
        expected = _ACTIVE["original_library"]
        if (record["actual_function_base_module"] != FULLNAME or
                record["actual_core_module_path"] != _ACTIVE["core_extension_path"] or
                record["dgl_module_path"] != str(Path(_ACTIVE["original_package"]) / "__init__.py") or
                record["actual_FFI_mode"] != "cython" or str(library) != expected["path"] or
                mapped != [expected["path"]] or
                (include_library_hash and record["original_library_sha256"] != expected["sha256"])):
            raise RuntimeError("Actual Cython/package/shared-library identity differs from the build")
    return record
