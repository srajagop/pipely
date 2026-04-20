"""Git clone + flatten-code helpers."""
from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


def _normalize_url(spec: str) -> str:
    s = spec.strip()
    if s.startswith(("http://", "https://", "git@")):
        return s if s.endswith(".git") else s + ".git"
    if "/" in s:
        return f"https://github.com/{s}.git"
    raise ValueError(f"unrecognized repo spec: {spec!r}")


def _default_dest(spec: str) -> str:
    s = spec.strip()
    if s.endswith(".git"):
        s = s[:-4]
    s = s.rstrip("/")
    parts = s.replace(":", "/").split("/")
    parts = [p for p in parts if p]
    return "_".join(parts[-2:]) if len(parts) >= 2 else parts[-1]


def clone_repo(
    *,
    repo: str | None,
    dest_root: Path,
    branch: str | None = None,
    depth: int = 1,
    dest_name: str | None = None,
    timeout_sec: int = 120,
) -> Path | None:
    if not repo:
        raise ValueError("github source requires `repo` (org/name or URL)")
    dest_root.mkdir(parents=True, exist_ok=True)
    name = dest_name or _default_dest(repo)
    dest = dest_root / name
    if dest.exists():
        logger.info("[skip] %s already at %s", repo, dest)
        return dest

    url = _normalize_url(repo)
    cmd = ["git", "clone", f"--depth={depth}"]
    if branch:
        cmd += ["--branch", branch]
    cmd += [url, str(dest)]
    logger.info("[clone] %s -> %s", url, dest)
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=timeout_sec)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        logger.error("clone failed for %s: %s", url, e)
        if dest.exists():
            shutil.rmtree(dest)
        return None
    return dest


def extract_code_from_repos(
    *,
    repos_dir: Path,
    out_dir: Path,
    extensions: tuple[str, ...],
    min_chars: int = 50,
) -> int:
    """Flatten matching files out of every top-level repo dir into `out_dir`."""
    if not repos_dir.is_dir():
        logger.warning("extract_code: repos_dir missing: %s", repos_dir)
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    count = 0
    for repo in sorted(repos_dir.iterdir()):
        if not repo.is_dir():
            continue
        for filepath in repo.rglob("*"):
            if not filepath.is_file() or filepath.suffix.lower() not in exts:
                continue
            try:
                content = filepath.read_text(encoding="utf-8", errors="ignore")
            except OSError as e:
                logger.warning("read failed %s: %s", filepath, e)
                continue
            if len(content.strip()) < min_chars:
                continue
            rel = filepath.relative_to(repo)
            safe = str(rel).replace("/", "__").replace("\\", "__")
            dest = out_dir / f"{repo.name}__{safe}"
            try:
                dest.write_text(content, encoding="utf-8")
                count += 1
            except OSError as e:
                logger.warning("write failed %s: %s", dest, e)
    logger.info("extract_code: %d files -> %s", count, out_dir)
    return count
