"""Plan or build an isolated DGL Cython FFI without modifying the installed backend."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import sysconfig
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from thesisgnn.paths import BUILD
import importlib.util
package = importlib.util.find_spec('dgl')
if package is None:
    raise RuntimeError('Install the custom DGL package first')
INSTALLED = Path(package.origin).parent
LIBRARY = INSTALLED / 'libdgl.so'
CYTHON_SOURCE = ROOT / 'third_party/dgl_ffi/cython'
DEFAULT_OUTPUT = BUILD / 'dgl-cython-ffi'
SCHEMA = "dgl-custom09-isolated-cython-ffi-v1-build"
CYTHON_VERSION = "0.29.37"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_dependencies():
    files = [ROOT/'scripts/build_ffi.py', ROOT/'thesisgnn/utils/ffi.py']
    files += [p for p in (ROOT/'third_party/dgl_ffi').rglob('*') if p.is_file()]
    return tuple(str(p.relative_to(ROOT)) for p in files)


def _check_python():
    if sys.version_info[:2] != (3, 9):
        raise RuntimeError("Use Python 3.9 -B with the installed custom DGL")
    if any(name == "dgl" or name.startswith("dgl.") for name in sys.modules):
        raise RuntimeError("Do not import DGL in a build/metadata process")


def plan():
    _check_python()
    dependencies = source_dependencies()
    if len(dependencies) != len(set(dependencies)) or not all((ROOT / p).is_file() for p in dependencies):
        raise RuntimeError("Explicit build source/header closure is incomplete")
    tools = {}
    for name in ("Cython", "setuptools", "wheel"):
        try:
            tools[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            tools[name] = None
    status = LIBRARY.stat()
    return {
        "schema": SCHEMA + "-plan", "status": "planned-not-compiled",
        "python": {"executable": str(Path(sys.executable).resolve()),
                   "version": sys.version, "SOABI": sysconfig.get_config_var("SOABI"),
                   "extension_suffix": sysconfig.get_config_var("EXT_SUFFIX"),
                   "CC": sysconfig.get_config_var("CC"), "CXX": sysconfig.get_config_var("CXX")},
        "tool_versions": tools, "required_Cython_version": CYTHON_VERSION,
        "compiler_candidates": {name: shutil.which(name) for name in ("gcc", "g++", "readelf")},
        "Python_h": sysconfig.get_path("include") + "/Python.h",
        "extension_name": "dgl._ffi._cy3.core",
        "source_sha256": {name: sha(ROOT / name) for name in dependencies},
        "original_library": {"path": str(LIBRARY.resolve()), "size_bytes": status.st_size,
                             "device": status.st_dev, "inode": status.st_ino},
        "include_dirs": [str(ROOT / 'third_party/dgl_ffi/include')],
        "default_output": str(DEFAULT_OUTPUT),
        "original_environment_modified": False,
        "framework_imported": False, "GPU_or_NVCC_needed": False,
    }


def _extract_wheel(wheel, destination):
    wheel = Path(wheel).resolve(strict=True)
    with zipfile.ZipFile(wheel) as archive:
        members = archive.infolist()
        if sum(info.file_size for info in members) > 128 * 1024 * 1024:
            raise RuntimeError("Cython wheel exceeds bounded extraction allowance")
        for info in members:
            target = destination / info.filename
            if Path(info.filename).is_absolute() or ".." in Path(info.filename).parts:
                raise RuntimeError("Unsafe wheel member")
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                raise RuntimeError("Wheel symlinks are not accepted")
            target.resolve().relative_to(destination.resolve())
        archive.extractall(destination)
    return {"path": str(wheel), "sha256": sha(wheel), "members": len(members),
            "uncompressed_bytes": sum(info.file_size for info in members)}


def build(output, *, cython_wheel=None, tool_dir=None):
    started = time.perf_counter()
    before = plan()
    if bool(cython_wheel) == bool(tool_dir):
        raise ValueError("Supply exactly one isolated --cython-wheel or --tool-dir")
    output = Path(output).resolve()
    if output == INSTALLED or INSTALLED in output.parents or output == CYTHON_SOURCE or CYTHON_SOURCE in output.parents:
        raise RuntimeError("Build output must be independent of installed/external source trees")
    output.mkdir(parents=True, exist_ok=False)
    # All generated C++/objects/extension/manifest go into the fresh output.
    sys.dont_write_bytecode = True
    library_sha_before = sha(LIBRARY)
    wheel_receipt = None
    if cython_wheel:
        tools = output / "tools"
        tools.mkdir()
        wheel_receipt = _extract_wheel(cython_wheel, tools)
    else:
        tools = Path(tool_dir).resolve(strict=True)
    sys.path.insert(0, str(tools))
    import Cython
    from Cython.Build import cythonize
    if Cython.__version__ != CYTHON_VERSION:
        raise RuntimeError("Use isolated Cython " + CYTHON_VERSION)
    Path(Cython.__file__).resolve().relative_to(tools)
    from setuptools import Extension, Distribution
    from setuptools.command.build_ext import build_ext
    # Cython 0.29 emits C++ beside an absolute .pyx despite build_dir. Compile a
    # private source copy so generated files never contaminate third_party.
    generated_source = output / 'source'
    shutil.copytree(CYTHON_SOURCE, generated_source)
    extension = Extension(
        "dgl._ffi._cy3.core", [str(generated_source / "core.pyx")],
        include_dirs=before["include_dirs"], language="c++",
        # The actual installed binary is the only link input. RPATH precedes
        # LD_LIBRARY_PATH for this dependency; post-import /proc/maps is checked.
        extra_objects=[str(LIBRARY.resolve())],
        extra_link_args=["-Wl,-rpath," + str(INSTALLED.resolve()), "-Wl,--disable-new-dtags"],
    )
    extensions = cythonize([extension], include_path=[str(generated_source)],
        build_dir=str(output / "generated"), force=True,
        compiler_directives={"language_level": 2})
    distribution = Distribution({"name": "dgl-isolated-ffi", "ext_modules": extensions})
    command = build_ext(distribution)
    command.build_lib = str(output / "modules")
    command.build_temp = str(output / "objects")
    command.inplace = False
    command.force = True
    command.ensure_finalized()
    command.run()
    core = output / "modules/dgl/_ffi/_cy3" / ("core" + sysconfig.get_config_var("EXT_SUFFIX"))
    if not core.is_file() or core.stat().st_size == 0:
        raise RuntimeError("Expected Python 3.9 core extension was not produced")
    after = {name: sha(ROOT / name) for name in before["source_sha256"]}
    if after != before["source_sha256"] or sha(LIBRARY) != library_sha_before:
        raise RuntimeError("Original source/installed library bytes changed")
    library = dict(before["original_library"], sha256=library_sha_before)
    manifest = {
        "schema": SCHEMA, "status": "built-not-runtime-qualified",
        "original_package": str(INSTALLED.resolve()), "original_library": library,
        "python": before["python"], "source_sha256": after,
        "core_extension": {"path": str(core), "sha256": sha(core), "size_bytes": core.stat().st_size},
        "Cython": {"version": Cython.__version__, "path": str(Path(Cython.__file__).resolve()),
                   "wheel": wheel_receipt},
        "elapsed_CPU_build_wall_seconds": time.perf_counter() - started,
        "framework_imported": False, "original_source_and_library_unchanged": True,
        "runtime_FFI_identity_and_numerical_performance_qualification": False,
    }
    with (output / "build-manifest.json").open("x") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"status": manifest["status"], "manifest": str(output / "build-manifest.json"),
                      "manifest_sha256": sha(output / "build-manifest.json"), "core": str(core)}))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan", action="store_true")
    group.add_argument("--build", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    tools = parser.add_mutually_exclusive_group()
    tools.add_argument("--cython-wheel", type=Path)
    tools.add_argument("--tool-dir", type=Path)
    args = parser.parse_args()
    if args.plan:
        print(json.dumps(plan(), ensure_ascii=False, indent=2))
    else:
        from thesisgnn.utils.resource_lock import exclusive_resources
        with exclusive_resources('thesisgnn-build-ffi'):
            build(args.output, cython_wheel=args.cython_wheel, tool_dir=args.tool_dir)


if __name__ == "__main__":
    main()
