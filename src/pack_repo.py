from pathlib import Path

ROOT = Path(".").resolve()
OUTPUT = Path("project_bundle.txt")

EXCLUDE_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "env",
    "build",
    "dist",
    ".eggs",
    "node_modules",
}

INCLUDE_EXTS = {
    ".py",
    ".pyi",
    ".toml",
    ".yaml",
    ".yml",
    ".json",
    ".md",
    ".txt",
    ".ini",
    ".cfg",
    ".sql",
    ".sh",
}

MAX_FILE_BYTES = 200_000  # Skip huge generated/data files


def should_skip_dir(path: Path) -> bool:
    return path.name in EXCLUDE_DIRS or path.name.endswith(".egg-info")


def iter_files(root: Path):
    for p in sorted(root.rglob("*")):
        if any(should_skip_dir(parent) for parent in p.parents):
            continue
        if p.is_dir():
            continue
        if p.resolve() == OUTPUT.resolve():
            continue
        if p.suffix.lower() not in INCLUDE_EXTS and p.name != "Dockerfile":
            continue
        try:
            if p.stat().st_size > MAX_FILE_BYTES:
                continue
        except OSError:
            continue
        yield p


def build_tree(files: list[Path], root: Path) -> str:
    lines = ["DIRECTORY TREE", "=============="]
    seen_dirs: set[Path] = set()
    for f in files:
        rel = f.relative_to(root)
        for parent in reversed(rel.parents):
            if parent != Path(".") and parent not in seen_dirs:
                seen_dirs.add(parent)
                indent = "  " * (len(parent.parts) - 1)
                lines.append(f"{indent}{parent.name}/")
        indent = "  " * (len(rel.parts) - 1)
        lines.append(f"{indent}{rel.name}")
    return "\n".join(lines)


def main():
    files = list(iter_files(ROOT))
    parts = [build_tree(files, ROOT), ""]

    for f in files:
        rel = f.relative_to(ROOT).as_posix()
        try:
            content = f.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            content = f.read_text(encoding="utf-8", errors="replace")

        parts.append("=" * 80)
        parts.append(f"FILE: {rel}")
        parts.append("=" * 80)
        parts.append(content.rstrip())
        parts.append("")

    OUTPUT.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {len(files)} files to {OUTPUT} ({OUTPUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()