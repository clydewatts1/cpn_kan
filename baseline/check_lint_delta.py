#!/usr/bin/env python3
"""Fail only when golangci-lint reports issues on lines changed vs a base ref.

This script allows repositories with existing lint debt to enforce a strict
"no new warnings on touched lines" gate during phased refactors.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
LINT_RE = re.compile(r"^(.+?):(\d+):(\d+):\s+(.*)$")


@dataclass(frozen=True)
class LintIssue:
    path: str
    line: int
    col: int
    message: str


def run_cmd(args: list[str]) -> str:
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            "Command failed: "
            + " ".join(args)
            + "\n"
            + (result.stdout or "")
            + (result.stderr or "")
        )
    return result.stdout


def normalize_repo_path(path: str) -> str:
    # golangci-lint on Windows may emit backslashes; git diff uses slashes.
    p = path.replace("\\", "/")
    # Strip optional leading ./ for stable matching.
    if p.startswith("./"):
        p = p[2:]
    return p


def parse_changed_lines(unified_diff: str) -> dict[str, set[int]]:
    changed: dict[str, set[int]] = {}
    current_file: str | None = None
    new_line = 0

    for raw in unified_diff.splitlines():
        line = raw.rstrip("\n")
        if line.startswith("+++ b/"):
            current_file = normalize_repo_path(line[len("+++ b/") :])
            changed.setdefault(current_file, set())
            continue
        if line.startswith("@@ "):
            match = HUNK_RE.match(line)
            if not match:
                continue
            new_line = int(match.group(1))
            continue

        if current_file is None:
            continue

        if line.startswith("+") and not line.startswith("+++"):
            changed[current_file].add(new_line)
            new_line += 1
        elif line.startswith("-") and not line.startswith("---"):
            # Removed line from old file; does not advance new-file line.
            continue
        else:
            # Context line.
            new_line += 1

    return changed


def parse_lint_output(output: str) -> list[LintIssue]:
    issues: list[LintIssue] = []
    for raw in output.splitlines():
        line = raw.strip()
        match = LINT_RE.match(line)
        if not match:
            continue
        issues.append(
            LintIssue(
                path=normalize_repo_path(match.group(1)),
                line=int(match.group(2)),
                col=int(match.group(3)),
                message=match.group(4),
            )
        )
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check golangci-lint findings only on lines changed vs base ref."
    )
    parser.add_argument(
        "--base",
        default="main",
        help="Base ref to diff against (default: main)",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent

    try:
        diff = run_cmd(
            [
                "git",
                "-C",
                str(repo_root),
                "diff",
                "--unified=0",
                f"{args.base}...HEAD",
                "--",
                "*.go",
            ]
        )
    except RuntimeError as err:
        print(str(err), file=sys.stderr)
        return 2

    changed_lines = parse_changed_lines(diff)
    if not any(changed_lines.values()):
        print("No changed Go lines vs base; lint delta gate PASS")
        return 0

    lint_cmd = [
        "golangci-lint",
        "run",
        "--out-format",
        "line-number",
    ]
    lint_run = subprocess.run(
        lint_cmd,
        cwd=repo_root,
        capture_output=True,
        text=True,
    )

    lint_output = (lint_run.stdout or "") + (lint_run.stderr or "")
    issues = parse_lint_output(lint_output)

    delta_issues: list[LintIssue] = []
    for issue in issues:
        touched = changed_lines.get(issue.path)
        if not touched:
            continue
        if issue.line in touched:
            delta_issues.append(issue)

    if not delta_issues:
        print(
            "Lint delta gate PASS: no golangci-lint issues on changed lines "
            f"vs {args.base}"
        )
        return 0

    print(
        "Lint delta gate FAIL: golangci-lint issues found on changed lines "
        f"vs {args.base}"
    )
    for issue in delta_issues:
        print(f"{issue.path}:{issue.line}:{issue.col}: {issue.message}")

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
