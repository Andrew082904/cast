import os
from pathlib import Path
from datetime import datetime

ALLOWED_READ_ROOTS = [
    Path.home(),
    Path("C:/Users/PC/OneDrive/Desktop/Stack"),
]

ALLOWED_WRITE_ROOTS = [
    Path("C:/Users/PC/OneDrive/Desktop/Stack"),
    Path.home() / "Documents",
    Path.home() / "Downloads",
]

BLOCKED_WRITE_EXTENSIONS = {
    ".exe", ".bat", ".cmd", ".ps1", ".sh", ".msi", ".dll",
    ".sys", ".reg", ".vbs", ".js", ".hta",
}


def _assert_allowed(path: Path, roots: list[Path], action: str) -> None:
    resolved = path.resolve()
    for root in roots:
        try:
            resolved.relative_to(root.resolve())
            return
        except ValueError:
            continue
    raise PermissionError(f"Security: {action} blocked outside allowed paths: {resolved}")


def read_file(path: str) -> str:
    p = Path(path)
    _assert_allowed(p, ALLOWED_READ_ROOTS, "read")
    return p.read_text(encoding="utf-8")


def write_file(path: str, content: str) -> dict:
    p = Path(path)
    if p.suffix.lower() in BLOCKED_WRITE_EXTENSIONS:
        raise PermissionError(f"Security: write blocked for extension {p.suffix}")
    _assert_allowed(p, ALLOWED_WRITE_ROOTS, "write")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return {"written": str(p), "bytes": len(content)}


def search_files(query: str, root: str = ".", extensions: list[str] = None) -> list[str]:
    matches = []
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            if extensions and not any(fname.endswith(e) for e in extensions):
                continue
            if query.lower() in fname.lower():
                matches.append(os.path.join(dirpath, fname))
    return matches


def get_recent_file_activity(root: str = ".", n: int = 10) -> list[dict]:
    files = []
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            full = os.path.join(dirpath, fname)
            try:
                mtime = os.path.getmtime(full)
                files.append({"path": full, "modified": datetime.fromtimestamp(mtime).isoformat()})
            except OSError:
                pass
    files.sort(key=lambda x: x["modified"], reverse=True)
    return files[:n]
