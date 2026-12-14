"""Render ``docs/PARAMETER_AUDIT.md`` from ``weasellm.registry.capabilities``.

The capability registry is the single source of truth for which operator-parameter
values are implemented; the audit report is therefore *generated*, never hand-edited.

Usage::

    python scripts/render_parameter_audit.py            # write docs/PARAMETER_AUDIT.md
    python scripts/render_parameter_audit.py --check    # exit 1 when the file is stale
    python scripts/render_parameter_audit.py --stdout   # print without writing

``tests/test_capabilities.py::test_audit_report_is_generated_from_the_registry`` runs
the ``--check`` mode as part of the normal suite.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # allow `python scripts/render_parameter_audit.py`
    sys.path.insert(0, str(REPO_ROOT))

from weasellm.registry.capabilities import render_audit_markdown  # noqa: E402

DOC_PATH = REPO_ROOT / "docs" / "PARAMETER_AUDIT.md"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the file is up to date")
    parser.add_argument("--stdout", action="store_true", help="print instead of writing")
    args = parser.parse_args(argv)

    rendered = render_audit_markdown()
    if args.stdout:
        print(rendered)
        return 0
    if args.check:
        current = DOC_PATH.read_text(encoding="utf-8") if DOC_PATH.exists() else ""
        if current != rendered:
            print(
                f"docs/PARAMETER_AUDIT.md is out of date; run "
                f"`python {Path(__file__).as_posix()}`",
                file=sys.stderr,
            )
            return 1
        print(f"{DOC_PATH.relative_to(REPO_ROOT)} is up to date ({len(rendered)} bytes)")
        return 0
    DOC_PATH.parent.mkdir(parents=True, exist_ok=True)
    DOC_PATH.write_text(rendered, encoding="utf-8", newline="\n")
    print(f"wrote {DOC_PATH.relative_to(REPO_ROOT)} ({len(rendered)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
