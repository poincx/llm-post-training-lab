"""Check that repository-relative Markdown links in reports/ are tracked by Git."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import urllib.parse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INLINE_LINK_RE = re.compile(
    r"!?\[[^\]]*\]\(\s*(<[^>]*>|[^)\s]+)(?:\s+[\"'][^)]*[\"'])?\s*\)"
)
REFERENCE_LINK_RE = re.compile(r"^\s*\[[^\]]+\]:\s*(<[^>]*>|\S+)", re.MULTILINE)
SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def _strip_fenced_code(text: str) -> str:
    lines: list[str] = []
    fence: str | None = None
    for line in text.splitlines():
        stripped = line.lstrip()
        if fence is None:
            if stripped.startswith(("```", "~~~")):
                fence = stripped[:3]
                lines.append("")
            else:
                lines.append(line)
        else:
            if stripped.startswith(fence):
                fence = None
            lines.append("")
    return "\n".join(lines)


def _iter_links(text: str):
    cleaned = _strip_fenced_code(text)
    for regex in (INLINE_LINK_RE, REFERENCE_LINK_RE):
        for match in regex.finditer(cleaned):
            raw = match.group(1).strip()
            if raw.startswith("<") and raw.endswith(">"):
                raw = raw[1:-1].strip()
            line_number = cleaned.count("\n", 0, match.start()) + 1
            yield line_number, raw


def _git_tracked_files(root: Path) -> set[str]:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-z"],
            capture_output=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"Cannot list tracked files with git: {exc}") from exc
    return {
        entry
        for entry in completed.stdout.decode("utf-8", errors="surrogateescape").split(
            "\0"
        )
        if entry
    }


def check_report_links(
    root: Path,
    *,
    reports_dir: Path | None = None,
    tracked_files: set[str] | None = None,
) -> list[str]:
    """Return error messages for broken or untracked report links."""
    root = Path(root).resolve()
    target_dir = (
        Path(reports_dir).resolve()
        if reports_dir is not None
        else root / "reports"
    )
    if not target_dir.is_dir():
        return [f"Reports directory not found: {target_dir}"]

    if tracked_files is None:
        try:
            tracked_files = _git_tracked_files(root)
        except RuntimeError as exc:
            return [str(exc)]

    errors: list[str] = []
    for markdown_file in sorted(target_dir.rglob("*.md")):
        try:
            text = markdown_file.read_text(encoding="utf-8")
        except OSError as exc:
            errors.append(f"{markdown_file}: cannot read file: {exc}")
            continue
        md_rel = markdown_file.resolve().relative_to(root).as_posix()
        for line_number, raw_target in _iter_links(text):
            if not raw_target or raw_target.startswith("#"):
                continue
            if raw_target.startswith("//") or SCHEME_RE.match(raw_target):
                continue

            target_part = urllib.parse.unquote(
                raw_target.split("#", 1)[0].split("?", 1)[0]
            )
            if not target_part:
                continue

            if target_part.startswith("/"):
                resolved = (root / target_part.lstrip("/")).resolve()
            else:
                resolved = (markdown_file.parent / target_part).resolve()

            location = f"{md_rel}:{line_number}"
            if not resolved.is_relative_to(root):
                errors.append(
                    f"{location}: link escapes the repository: {raw_target}"
                )
                continue
            if not resolved.exists():
                errors.append(f"{location}: broken link target: {raw_target}")
                continue

            rel_target = resolved.relative_to(root).as_posix()
            if resolved.is_dir():
                prefix = rel_target.rstrip("/") + "/"
                if not any(path.startswith(prefix) for path in tracked_files):
                    errors.append(
                        f"{location}: linked directory contains no Git-tracked files "
                        f"(dead on GitHub): {raw_target}"
                    )
            elif rel_target not in tracked_files:
                errors.append(
                    f"{location}: link target is not tracked by Git "
                    f"(dead on GitHub): {raw_target}"
                )

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check that Markdown links in reports/ point to tracked files."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=PROJECT_ROOT,
        help="Repository root (default: project root).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=None,
        help="Reports directory (default: <root>/reports).",
    )
    args = parser.parse_args(argv)

    errors = check_report_links(args.root, reports_dir=args.reports_dir)
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)

    if errors:
        print(
            f"Report link check failed with {len(errors)} error(s).",
            file=sys.stderr,
        )
        return 1

    print("Report links OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
