"""Fetch a real TinyStories sample for the training acceptance run.

Why this script exists
======================
The Wind Tunnel's default corpus is ``roneneldan/TinyStories`` (see
``bench.py.tmpl --dataset``), but the CUDA venv has neither ``datasets`` nor
``transformers``, and ``bench.py``'s ``--dataset_file`` path wants a local ``.txt``.
So the acceptance run uses a *slice of the same file* the Hub serves, fetched with a
single HTTP Range request and cut at a story boundary.  Nothing is synthesised.

The sample is written to ``build/corpus/`` (git-ignored): 2 MB of raw training text is
a generated artifact, not source, and ``--out`` can point anywhere.

TLS note
--------
This host terminates TLS with a corporate proxy certificate that the token-carrying
venv does not trust, so ``--insecure`` is required here.  That only suppresses
verification of a public, read-only, unauthenticated artifact; the sidecar records the
source ETag and the SHA-256 of the bytes actually written, so the corpus is pinned.

Usage
=====
    python scripts/fetch_corpus.py
    python scripts/fetch_corpus.py --bytes 1000000 --out build/corpus/tiny.txt
    python scripts/fetch_corpus.py --insecure   # this host's proxy cert chain

Exit code 0 on success, 1 with a clear message otherwise.  No CUDA / torch needed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import ssl
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The exact file behind the Wind Tunnel default (`--dataset roneneldan/TinyStories`).
DEFAULT_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"
)
#: Story separator used by the raw file; the trainer splits documents on it.
DOC_SEP = "<|endoftext|>"
DEFAULT_OUT = REPO_ROOT / "build" / "corpus" / "tinystories_2mb.txt"


def _download(url: str, nbytes: int, insecure: bool, timeout: float = 120.0) -> tuple[bytes, dict]:
    ctx = ssl._create_unverified_context() if insecure else None
    # Ask for one extra byte so the cut-at-boundary step always has a candidate.
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{nbytes}"})
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        if resp.status not in (200, 206):
            raise RuntimeError(f"unexpected HTTP status {resp.status} for {url}")
        blob = resp.read()
        headers = {k.lower(): v for k, v in resp.headers.items()}
    return blob, headers


def _cut_at_story_boundary(blob: bytes, target: int) -> tuple[bytes, str]:
    """Keep whole documents only: cut at the last ``<|endoftext|>`` before ``target``."""
    marker = f"\n{DOC_SEP}\n".encode("utf-8")
    cut = blob.rfind(marker, 0, target)
    if cut < 0:
        # No complete story inside the window: keep the raw slice and say so.
        return blob[:target], "raw byte cut (no story boundary in window)"
    end = cut + len(marker)
    return blob[:end], "cut after a complete story (<|endoftext|> boundary)"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default=DEFAULT_URL, help="source text URL")
    parser.add_argument("--bytes", type=int, default=2_000_000,
                        help="approximate byte budget (default: 2,000,000)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="destination .txt path")
    parser.add_argument("--insecure", action="store_true",
                        help="skip TLS verification (needed behind this host's proxy)")
    args = parser.parse_args(argv)

    out = args.out if args.out.is_absolute() else (Path.cwd() / args.out)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # One extra byte: the Range end is inclusive, so request target+1 bytes and then cut.
    try:
        blob, headers = _download(args.url, args.bytes + 1, args.insecure)
    except Exception as exc:  # noqa: BLE001 - the message is the deliverable here
        print(f"fetch_corpus: download failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(
            "fetch_corpus: if this is a TLS certificate-chain error, re-run with --insecure; "
            "the corpus SHA-256 is recorded in the sidecar either way.",
            file=sys.stderr,
        )
        return 1

    text_blob, cut_reason = _cut_at_story_boundary(blob, args.bytes)
    out.write_bytes(text_blob)
    sha = hashlib.sha256(text_blob).hexdigest()
    n_docs = text_blob.count(DOC_SEP.encode("utf-8"))
    meta = {
        "source_url": args.url,
        "source_etag": headers.get("etag"),
        "source_bytes_total": (headers.get("content-range") or "").rpartition("/")[2] or None,
        "requested_bytes": args.bytes,
        "written_bytes": len(text_blob),
        "sha256": sha,
        "stories": n_docs,
        "cut": cut_reason,
        "document_separator": DOC_SEP,
        "fetched_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "tls_verification": "disabled (--insecure)" if args.insecure else "enabled",
        "note": (
            "Slice of the TinyStories training file, i.e. the Wind Tunnel's default dataset. "
            "build/corpus/ is git-ignored; re-run this script to reproduce the exact bytes."
        ),
    }
    sidecar = out.with_suffix(out.suffix + ".meta.json")
    sidecar.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"fetch_corpus: wrote {out} ({len(text_blob):,} bytes, {n_docs:,} stories)")
    print(f"fetch_corpus: sha256={sha}")
    print(f"fetch_corpus: cut={cut_reason}")
    print(f"fetch_corpus: metadata -> {sidecar}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
