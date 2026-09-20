#!/usr/bin/env python3
"""Mirror the audit log directories to a persistent location (a mounted Google Drive).

The official audit tools write hash-chained logs to ``./audit-logs`` with a flush per
line, and the dataset-access log grows by one line per file read -- a few million lines
over the two training stages. Writing that directly onto a Drive FUSE mount is slow and
the mount is not always there when a Colab session ends. So the logs are written to local
disk, where the chain is safe, and this module copies them across:

  * periodically, from a daemon thread inside the training process (``start_thread``);
  * once more after the process has exited, from the command line, to pick up the
    ``.log -> .log.csv`` rename the tools perform at exit.

Copies are append-only and incremental: a file that has only grown since the last pass
has just its new bytes appended to the copy, so each pass costs the new log lines, not
the whole log. Nothing on the source side is ever modified.

    python3 audit_mirror.py --src audit-logs console-logs --dst /content/drive/MyDrive/.../logs --delete
"""

from __future__ import annotations

import argparse
import shutil
import sys
import threading
import time
from pathlib import Path


def mirror_tree(src: Path, dst: Path, *, delete: bool = False) -> tuple[int, int]:
    """Bring ``dst`` up to date with ``src``. Returns (files touched, bytes copied)."""
    src, dst = Path(src), Path(dst)
    if not src.is_dir():
        return 0, 0
    dst.mkdir(parents=True, exist_ok=True)
    touched = copied = 0
    present: set[Path] = set()
    for source in sorted(p for p in src.rglob("*") if p.is_file()):
        relative = source.relative_to(src)
        present.add(relative)
        target = dst / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            size = source.stat().st_size
            have = target.stat().st_size if target.exists() else -1
            if have == size:
                continue
            if 0 <= have < size:
                # Grown in place: append the tail. Log files are append-only, so the
                # first ``have`` bytes are unchanged by construction.
                with source.open("rb") as reader, target.open("ab") as writer:
                    reader.seek(have)
                    shutil.copyfileobj(reader, writer, length=1 << 20)
                    copied += size - have
            else:
                shutil.copyfile(source, target)
                copied += size
            touched += 1
        except OSError as exc:  # a FUSE hiccup on one file must not stop the others
            print(f"audit_mirror: {relative}: {exc}", file=sys.stderr, flush=True)
    if delete:
        for target in sorted(p for p in dst.rglob("*") if p.is_file()):
            if target.relative_to(dst) not in present:
                try:
                    target.unlink()
                    touched += 1
                except OSError as exc:
                    print(f"audit_mirror: remove {target}: {exc}", file=sys.stderr, flush=True)
    return touched, copied


def mirror_all(pairs: list[tuple[Path, Path]], *, delete: bool = False) -> None:
    for src, dst in pairs:
        touched, copied = mirror_tree(src, dst, delete=delete)
        if touched:
            print(f"audit_mirror: {src} -> {dst}: {touched} file(s), {copied / 1e6:.1f} MB",
                  flush=True)


def start_thread(pairs: list[tuple[Path, Path]], interval: float = 120.0) -> threading.Thread:
    """Mirror ``pairs`` every ``interval`` seconds until the process exits."""

    def loop() -> None:
        while True:
            time.sleep(interval)
            try:
                mirror_all(pairs)
            except Exception as exc:  # noqa: BLE001 - never let the mirror kill training
                print(f"audit_mirror: {exc}", file=sys.stderr, flush=True)

    thread = threading.Thread(target=loop, name="audit-mirror", daemon=True)
    thread.start()
    return thread


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, nargs="+", required=True,
                        help="directories to mirror; each lands under --dst by its own name")
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--delete", action="store_true",
                        help="remove files under --dst that no longer exist under --src "
                             "(the .log copies once the tools have renamed them to .log.csv)")
    args = parser.parse_args()
    mirror_all([(src, args.dst / src.name) for src in args.src], delete=args.delete)


if __name__ == "__main__":
    main()
