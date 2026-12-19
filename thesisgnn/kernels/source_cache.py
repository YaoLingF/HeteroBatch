"""Publish exact compiler inputs at paths independent of a source snapshot."""
import os
from pathlib import Path
import tempfile


def stage_sources(directory, files):
    """Keep content-addressed inputs unchanged, including mtimes and headers.

    Callers choose a directory keyed by all dependency bytes and build ABI.
    Existing different content is an error, not an invitation to mutate inputs
    that another compiler might be reading. A hard-link publishes a completely
    written temporary file without replacing an existing concurrent result.
    """
    directory = Path(directory).resolve()
    files = tuple(files)
    names = [name for name, _ in files]
    if not files or len(set(names)) != len(names):
        raise ValueError('Need nonempty compiler inputs with unique names')
    if any(not name or Path(name).name != name or name in ('.', '..') or '\\' in name for name in names):
        raise ValueError('Compiler input names must be local filenames')
    if any(not isinstance(data, bytes) for _, data in files):
        raise TypeError('Compiler inputs must be exact bytes')
    directory.mkdir(parents=True, exist_ok=True)
    result = {}
    for name, data in files:
        target = directory / name
        if not target.exists():
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=directory, prefix='.' + name + '.', delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(data)
                try:
                    os.link(str(temporary), str(target))
                except FileExistsError:
                    pass
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        if target.read_bytes() != data:
            raise RuntimeError('Different content in immutable compiler input: ' + str(target))
        result[name] = target
    return result
