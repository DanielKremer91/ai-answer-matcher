def fingerprint() -> tuple:
    """Name, size and modification time of every source file of this package.

    Taken once at import (`_fingerprint`). app.py compares it with the files on disk on every run: a
    hosted app re-runs the script after an update but keeps the imported modules, and would then call
    functions the old modules do not have.
    """
    from pathlib import Path

    root = Path(__file__).parent
    return tuple(sorted((str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*.py")))


_fingerprint = fingerprint()
