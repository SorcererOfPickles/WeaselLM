"""Build the WeaselLM distribution packages and report their real sizes.

Three profiles, matching what a user actually needs:

``lite``   – Python runtime + DearPyGui + pydantic + the package. No PyTorch.
             Enough to EDIT, ANALYSE, EXPORT and RUN THE CLI. ~180 MB on disk.
``full``   – ``lite`` + the CPU PyTorch stack (torch, sympy, networkx, ...).
             Adds the Wind Tunnel and any in-process tensor work. ~700 MB.
``dev``    – Source tree only (pyproject/py requirements/tests/scripts/docs).
             No runtime, no dependencies. For people who bring their own venv.

Nothing here changes model math, compiler semantics, the Blueprint schema or the
checkpoint format: it is packaging only.

Usage
=====
    python scripts/make_dist.py --profile lite --out dist_pkgs
    python scripts/make_dist.py --profile full --out dist_pkgs
    python scripts/make_dist.py --profile dev  --out dist_pkgs
    python scripts/make_dist.py --profile lite --dry-run     # sizes only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

#: Directories that must never ship: dev scratch, VCS, caches, screenshots, big weights.
ALWAYS_EXCLUDE_DIRS = {
    ".git", ".pytest_cache", ".pipcache", "__pycache__", "build", "dist", "dist_pkgs",
    ".venv", ".venv-cuda", "weasellm.egg-info", "ui_check", "ui_bundle",
    "ui_amber", "ui_amber_v2", "ui_amber_v3", "ui_fix", "ui_fix2", "ui_fix3", "ui_fix4",
    "ui_topo", "ui_topo_v2", "ui_l0_edit", "ui_l0_stab", "ui_closure",
    "ui_viewport", "ui_viewport2", "ui_viewport3", "ui_viewport4", "ui_viewport5",
    "ui_viewport6", "ui_semantic", "ui_dogfood", "tour_round", "weasellm_export",
}
ALWAYS_EXCLUDE_SUFFIXES = (".pyc", ".pyo", ".pt", ".pth", ".ckpt", ".safetensors", ".zip")
ALWAYS_EXCLUDE_FILES = {"uv.lock", ".DS_Store", "Thumbs.db"}

#: Source files that are enough to run the product (plus the docs a user needs).
SOURCE_DIRS = ("weasellm",)
SOURCE_FILES = (
    "pyproject.toml", "requirements.txt", "README.md", "QUICKSTART.md",
    "KNOWN_LIMITATIONS.md", "RELEASE_NOTES.md", "LICENSE", "SPEC.md", "TESTING.md",
    "launch.bat", "install_local.bat", "diagnose.bat", "WeaselLM.vbs",
    ".gitignore",
)
DEV_EXTRA_DIRS = ("tests", "scripts", "examples", "docs", ".github")

#: Python packages required by the editor/compiler, i.e. the ``lite`` runtime.
LITE_DEPS = ("dearpygui", "pydantic", "pydantic_core", "annotated_types", "typing_extensions",
             "typing_inspection")
#: Extra packages needed by PyTorch on CPU (``full``).
TORCH_DEPS = ("torch", "torchgen", "sympy", "networkx", "mpmath", "jinja2", "filelock",
              "fsspec", "MarkupSafe", "typing_extensions")


@dataclass
class Profile:
    name: str
    include_runtime: bool
    include_torch: bool
    include_dev: bool
    note: str
    components: dict[str, float] = field(default_factory=dict)


PROFILES = {
    "lite": Profile("lite", True, False, False,
                    "Editor + compiler + export. No PyTorch (Wind Tunnel disabled)."),
    "full": Profile("full", True, True, False,
                    "Everything: editor, compiler, export, Wind Tunnel (CPU PyTorch)."),
    "dev": Profile("dev", False, False, True,
                   "Source tree only; bring your own virtualenv."),
}


def _size_of(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d not in ALWAYS_EXCLUDE_DIRS]
        for name in files:
            if name.endswith(ALWAYS_EXCLUDE_SUFFIXES) or name in ALWAYS_EXCLUDE_FILES:
                continue
            total += (Path(root) / name).stat().st_size
    return total


def _wanted(rel: Path, profile: Profile) -> bool:
    parts = rel.parts
    if not parts:
        return False
    if parts[0] in ALWAYS_EXCLUDE_DIRS:
        return False
    if rel.name.endswith(ALWAYS_EXCLUDE_SUFFIXES) or rel.name in ALWAYS_EXCLUDE_FILES:
        return False
    root = parts[0]
    if root in SOURCE_DIRS:
        return True
    if len(parts) == 1 and rel.name in SOURCE_FILES:
        return True
    if root in DEV_EXTRA_DIRS:
        # ``dev`` gets tests/scripts/examples/docs; ``lite``/``full`` get docs + examples
        # (they are small and are the product's documentation), but not tests/scripts.
        if profile.include_dev:
            return True
        return root in ("docs", "examples")
    return False


def collect(profile: Profile, runtime_dir: Path | None, deps_dir: Path | None) -> list[tuple[Path, Path]]:
    """Return ``(source_path, archive_path)`` pairs for one profile."""
    items: list[tuple[Path, Path]] = []
    for rel in sorted(REPO.rglob("*")):
        if rel.is_dir():
            continue
        try:
            rel_to_repo = rel.relative_to(REPO)
        except ValueError:
            continue
        if _wanted(rel_to_repo, profile):
            items.append((rel, rel_to_repo))

    if profile.include_runtime and runtime_dir and runtime_dir.exists():
        for rel in sorted(runtime_dir.rglob("*")):
            if rel.is_dir():
                continue
            sub = rel.relative_to(runtime_dir)
            if "__pycache__" in sub.parts or rel.suffix in (".pyc", ".pyo"):
                continue
            items.append((rel, Path("runtime") / sub))

    if profile.include_runtime and deps_dir and deps_dir.exists():
        wanted_lic = set(LITE_DEPS) | (set(TORCH_DEPS) if profile.include_torch else set())
        for entry in sorted(deps_dir.glob("*.dist-info")):
            dist = entry.name.split("-")[0].lower()
            if dist not in {w.lower() for w in wanted_lic}:
                continue
            for lic in sorted(entry.glob("LICENSE*")):
                if not lic.is_file():
                    # some wheels ship a ``licenses/`` directory next to a LICENSE file
                    continue
                items.append((lic, Path("THIRD_PARTY_LICENSES") / f"{entry.name}__{lic.name}"))
        wanted = set(LITE_DEPS) | (set(TORCH_DEPS) if profile.include_torch else set())
        for entry in sorted(deps_dir.iterdir()):
            if not entry.is_dir() or entry.name in ALWAYS_EXCLUDE_DIRS:
                continue
            dist_name = entry.name.split("-")[0].lower()
            if dist_name not in {w.lower() for w in wanted}:
                continue
            for rel in sorted(entry.rglob("*")):
                if rel.is_dir():
                    continue
                sub = rel.relative_to(deps_dir)
                if "__pycache__" in sub.parts and rel.suffix != ".pyc":
                    continue
                if rel.suffix == ".pyc":
                    continue
                items.append((rel, Path("deps") / sub))
        # Single-module distributions live as ``<name>.py`` next to the package dirs
        # (``typing_extensions`` is the one that breaks pydantic if it is missed).
        for mod in sorted(deps_dir.glob("*.py")):
            if mod.stem.lower() in {w.lower() for w in wanted}:
                items.append((mod, Path("deps") / mod.name))
    return items



def _notices_text(deps_dir: Path | None, names: set[str]) -> str:
    """Build THIRD_PARTY_NOTICES.md from installed distribution metadata.

    Most wheels in this environment ship no LICENSE file, so reading the metadata
    (``License-Expression`` / ``License`` / trove classifiers) is the only reliable way to
    state each dependency's licence. Attached licence files, when present, are shipped
    alongside under ``THIRD_PARTY_LICENSES/``.
    """
    import email.parser
    lines = [
        "# Third-Party Notices",
        "",
        "WeaselLM is distributed with the third-party Python packages listed below.",
        "Each entry is taken from that distribution's own metadata (PEP 621 / core metadata);",
        "the authoritative text is the upstream package. Full licence files, when the",
        "distribution ships one, are included under `THIRD_PARTY_LICENSES/`.",
        "",
        "| Package | Version | Licence (from metadata) |",
        "|---|---|---|",
    ]
    files: list[str] = []
    if deps_dir and deps_dir.exists():
        for entry in sorted(deps_dir.glob("*.dist-info")):
            dist = entry.name.split("-")[0].lower()
            if dist not in {n.lower() for n in names}:
                continue
            meta_path = entry / "METADATA"
            version = entry.name.split("-")[1].replace(".dist", "") if "-" in entry.name else "?"
            license_text = "UNKNOWN"
            if meta_path.is_file():
                try:
                    msg = email.parser.Parser().parsestr(meta_path.read_text(encoding="utf-8", errors="replace"))
                    license_text = (
                        msg.get("License-Expression")
                        or msg.get("License")
                        or next((c.split("::")[-1].strip() for c in msg.get_all("Classifier") or []
                                 if c.startswith("License ::")), "UNKNOWN")
                    )
                    license_text = " ".join(str(license_text).split())[:60]
                except Exception:  # noqa: BLE001
                    pass
            lines.append(f"| {dist} | {version} | {license_text} |")
            for lic in sorted(entry.rglob("LICENSE*")):
                if lic.is_file():
                    files.append(f"- `{entry.name}/{lic.relative_to(entry).as_posix()}`")
    lines += ["", "## Licence files included in this package", ""]
    lines += files or ["_None of the included distributions ship a standalone licence file; "
                       "see the table above and the upstream projects._"]
    lines += ["", "## WeaselLM itself", "",
              "WeaselLM is licensed under the terms in the repository `LICENSE` file, which is",
              "included at the root of this package.", ""]
    return "\n".join(lines)


def build(profile: Profile, out_dir: Path, runtime_dir: Path | None, deps_dir: Path | None,
          dry_run: bool = False) -> dict:
    items = collect(profile, runtime_dir, deps_dir)
    if profile.include_runtime:
        names = set(LITE_DEPS) | (set(TORCH_DEPS) if profile.include_torch else set())
        notices = _notices_text(deps_dir, names)
        tmp_notices = REPO / "build" / "_notices_tmp.md"
        tmp_notices.parent.mkdir(parents=True, exist_ok=True)
        tmp_notices.write_text(notices, encoding="utf-8")
        items.append((tmp_notices, Path("THIRD_PARTY_NOTICES.md")))
    raw = sum(src.stat().st_size for src, _ in items)
    by_component: dict[str, float] = {}
    for src, arc in items:
        top = arc.parts[0] if arc.parts else "(root)"
        by_component[top] = by_component.get(top, 0.0) + src.stat().st_size

    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d")
    zip_path = out_dir / f"WeaselLM-{profile.name}-{stamp}.zip"

    digest = hashlib.sha256()
    if not dry_run:
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for src, arc in items:
                zf.write(src, arc.as_posix())
                digest.update(arc.as_posix().encode("utf-8"))
                digest.update(src.read_bytes() if src.stat().st_size < 4 << 20 else
                              str(src.stat().st_size).encode("utf-8"))

    report = {
        "profile": profile.name,
        "note": profile.note,
        "files": len(items),
        "uncompressed_mb": round(raw / 2**20, 1),
        "compressed_mb": round(zip_path.stat().st_size / 2**20, 1) if not dry_run and zip_path.exists() else None,
        "by_component_mb": {k: round(v / 2**20, 1) for k, v in
                             sorted(by_component.items(), key=lambda kv: -kv[1])},
        "zip": str(zip_path) if not dry_run else None,
        "content_digest": digest.hexdigest() if not dry_run else None,
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=sorted(PROFILES), default="lite")
    ap.add_argument("--out", type=Path, default=REPO / "dist_pkgs")
    ap.add_argument("--runtime", type=Path,
                    default=Path(os.environ.get("WEASELLM_RUNTIME", r"C:\Users\Zian Xu\share\WeaselLM\.python")))
    ap.add_argument("--deps", type=Path,
                    default=Path(os.environ.get("WEASELLM_DEPS", r"C:\Users\Zian Xu\share\WeaselLM\.deps")))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    profile = PROFILES[args.profile]
    runtime = args.runtime if args.runtime.exists() else None
    deps = args.deps if args.deps.exists() else None
    if profile.include_runtime and runtime is None:
        print(f"! runtime dir not found: {args.runtime} — package will be source-only")
    if profile.include_runtime and deps is None:
        print(f"! deps dir not found: {args.deps} — package will be source-only")

    report = build(profile, args.out, runtime, deps, dry_run=args.dry_run)
    print(json.dumps(report, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
