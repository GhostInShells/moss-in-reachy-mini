#!/usr/bin/env python3
"""Standalone video import script — direct copy or WebM conversion with live progress.

Usage:
  # Direct import (no conversion, just copy to local-video storage)
  uv run import_videos.py --dir ~/Videos/

  # Convert to WebM first, then import
  uv run import_videos.py --dir ~/Videos/ --webm

  # Faster WebM encoding (good for testing, lower quality)
  uv run import_videos.py --dir ~/Videos/ --webm --fast

  # Dry run: scan only, don't import
  uv run import_videos.py --dir ~/Videos/ --dry-run

  # Convert a single file
  uv run import_videos.py --file ~/Videos/my_video.mp4 --webm

The script prints live progress including ffmpeg encoding status.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

# -- resolve workspace root ------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent


def _find_workspace_root() -> Path:
    """Walk up to find the directory containing .moss_ws."""
    d = _SCRIPT_DIR
    for _ in range(10):
        if (d / ".moss_ws").is_dir():
            return d
        parent = d.parent
        if parent == d:
            break
        d = parent
    # Fallback: assume we're running from repo root
    return Path.cwd()


def _assets_dir() -> Path:
    return _find_workspace_root() / ".moss_ws" / "assets" / "videos"


# -- helpers ---------------------------------------------------------------

_VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".avi", ".mkv", ".m4v", ".ogv"}


def scan_videos(directory: Path) -> list[Path]:
    """Scan a directory for supported video files (case-insensitive)."""
    files: list[Path] = []
    try:
        for p in sorted(directory.iterdir()):
            if p.is_file() and p.suffix.lower() in _VIDEO_EXTENSIONS:
                files.append(p)
    except PermissionError as e:
        print(f"  ⚠  Cannot read directory: {e}", file=sys.stderr)
    return files


def check_ffmpeg() -> bool:
    """Return True if ffmpeg is available on PATH."""
    return shutil.which("ffmpeg") is not None


def get_video_duration(path: Path) -> float | None:
    """Get video duration in seconds via ffprobe, or None on failure."""
    if not shutil.which("ffprobe"):
        return None
    try:
        r = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True, text=True, timeout=15,
        )
        if r.returncode == 0 and r.stdout.strip():
            return float(r.stdout.strip())
    except Exception:
        pass
    return None


def fmt_size(bytes_: int) -> str:
    """Human-readable file size."""
    for unit in ("B", "KB", "MB", "GB"):
        if bytes_ < 1024:
            return f"{bytes_:.1f} {unit}"
        bytes_ /= 1024
    return f"{bytes_:.1f} TB"


def fmt_duration(seconds: float) -> str:
    """Human-readable duration."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    m, s = divmod(int(seconds), 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m{s:02d}s"


# -- ffmpeg WebM encoding with live progress -------------------------------

def _parse_ffmpeg_time(line: str) -> float | None:
    """Try to extract 'time=HH:MM:SS.ms' from an ffmpeg stderr line."""
    m = re.search(r"time=(\d+):(\d+):(\d+)\.(\d+)", line)
    if m:
        h, mi, s, ms = int(m[1]), int(m[2]), int(m[3]), int(m[4])
        return h * 3600 + mi * 60 + s + ms / 100.0
    return None


def encode_to_webm(
    src: Path,
    dest: Path,
    fast: bool = False,
    crf: int = 30,
    timeout: int | None = None,
) -> bool:
    """Convert a video to WebM (VP9 + Opus) with live progress printed to stderr.

    Args:
        src: source video path
        dest: destination .webm path
        fast: use faster encoding preset (cpu-used=4, deadline=realtime)
        crf: quality level (0-63, lower=better, 30 is reasonable default)
        timeout: max seconds for ffmpeg (None = no timeout)

    Returns True on success.
    """
    cmd = [
        "ffmpeg", "-y",
        "-i", str(src),
        "-c:v", "libvpx-vp9",
        "-crf", str(crf),
        "-b:v", "0",               # CRF mode
        "-c:a", "libopus",
    ]
    if fast:
        # Much faster but larger file / lower quality
        cmd += ["-cpu-used", "4", "-deadline", "realtime"]
    else:
        # Balanced: decent speed, good compression
        cmd += ["-cpu-used", "2", "-deadline", "good"]
    cmd.append(str(dest))

    total_duration = get_video_duration(src)

    print(f"  Encoding: {src.name}", file=sys.stderr)
    if total_duration:
        print(f"  Duration: {fmt_duration(total_duration)}", file=sys.stderr)
    print(f"  Command:  {' '.join(cmd)}", file=sys.stderr)
    print(f"  Progress: ", end="", flush=True, file=sys.stderr)

    t_start = time.time()
    last_progress = t_start

    try:
        proc = subprocess.Popen(
            cmd,
            stderr=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            text=True,
            # stderr lines can be quite long; no buffering
            bufsize=1,
        )
    except FileNotFoundError:
        print(file=sys.stderr)
        print(f"  ❌ ffmpeg not found. Install it: brew install ffmpeg", file=sys.stderr)
        return False

    assert proc.stderr is not None
    current_time = 0.0

    try:
        for line in proc.stderr:
            t = _parse_ffmpeg_time(line)
            if t is not None:
                current_time = t
                now = time.time()
                # Update progress at most once per second
                if total_duration and now - last_progress >= 1.0:
                    pct = min(100, current_time / total_duration * 100)
                    elapsed = now - t_start
                    speed = current_time / elapsed if elapsed > 0 else 0
                    eta = (total_duration - current_time) / speed if speed > 0 else 0
                    print(f"\r  Progress: {pct:5.1f}%  "
                          f"speed={speed:.1f}x  "
                          f"ETA={fmt_duration(eta)}  ",
                          end="", flush=True, file=sys.stderr)
                    last_progress = now
                elif not total_duration:
                    # No duration known, show raw time
                    if now - last_progress >= 1.0:
                        elapsed = now - t_start
                        print(f"\r  Progress: encoded {fmt_duration(current_time)}  "
                              f"elapsed={fmt_duration(elapsed)}  ",
                              end="", flush=True, file=sys.stderr)
                        last_progress = now

        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        print(file=sys.stderr)
        print(f"  ❌ ffmpeg timed out after {timeout}s — killing", file=sys.stderr)
        proc.kill()
        proc.wait()
        return False
    except KeyboardInterrupt:
        print(file=sys.stderr)
        print(f"  ⚠  Interrupted — stopping ffmpeg", file=sys.stderr)
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        return False

    elapsed = time.time() - t_start
    print(file=sys.stderr)

    if proc.returncode != 0:
        print(f"  ❌ ffmpeg failed with exit code {proc.returncode}", file=sys.stderr)
        return False

    if not dest.exists() or dest.stat().st_size == 0:
        print(f"  ❌ Output file missing or empty: {dest}", file=sys.stderr)
        return False

    out_size = dest.stat().st_size
    in_size = src.stat().st_size
    ratio = out_size / in_size * 100 if in_size > 0 else 0
    print(f"  ✅ Encoded in {fmt_duration(elapsed)}  "
          f"{fmt_size(in_size)} → {fmt_size(out_size)} ({ratio:.0f}%)  "
          f"speed={current_time/elapsed:.1f}x" if elapsed > 0 else "",
          file=sys.stderr)
    return True


# -- import logic ----------------------------------------------------------

def import_videos_sync(
    storage,
    video_paths: list[Path],
    webm_mode: bool = False,
    fast_encode: bool = False,
    dry_run: bool = False,
) -> dict:
    """Import videos into storage. Synchronous version with live progress.

    Returns {imported, skipped, errors}.
    """
    stats = {"imported": 0, "skipped": 0, "errors": 0}

    # Load existing index
    existing_names: set[str] = set()
    try:
        import asyncio
        loop = asyncio.new_event_loop()
        all_infos = loop.run_until_complete(storage.list_infos(limit=-1))
        loop.close()
        existing_names = {m.file_name for m in all_infos}
    except Exception:
        pass  # No index yet, fine

    total = len(video_paths)
    for i, vid_path in enumerate(video_paths):
        name = vid_path.name
        stem = vid_path.stem
        size_str = fmt_size(vid_path.stat().st_size)
        header = f"[{i+1}/{total}] {name} ({size_str})"

        if name in existing_names:
            print(f"  ⏭  {header} — skipped (already exists)")
            stats["skipped"] += 1
            continue

        if dry_run:
            action = "convert→WebM" if webm_mode else "copy"
            print(f"  🔍 {header} — would {action} [dry-run]")
            stats["imported"] += 1
            continue

        try:
            if webm_mode:
                # -- WebM path: encode to WebM then import into LocalWebmStorage --
                # Determine output path
                webm_name = f"{stem}.webm"
                # Place in same dir as source for temp encoding
                tmp_dest = vid_path.parent / webm_name
                temp_file = False

                if tmp_dest == vid_path:
                    # Source is already .webm — skip conversion
                    print(f"  ⏭  {header} — already WebM, skipping encode")
                else:
                    # Encode to a temp location in assets dir
                    tmp_dest = storage._files_dir / webm_name
                    temp_file = True
                    print(f"  🎬 {header}")
                    if not encode_to_webm(vid_path, tmp_dest, fast=fast_encode):
                        print(f"  ❌ {header} — encode failed")
                        stats["errors"] += 1
                        continue

                # Import the WebM
                from ghoshell_moss.core.resources.local_video import (
                    LocalWebmInfo, LocalWebmItem,
                )
                meta = LocalWebmInfo(
                    path=stem,
                    description=stem.replace("_", " ").replace("-", " "),
                    file_name=webm_name,
                )
                item = LocalWebmItem(meta, tmp_dest)

            else:
                # -- Direct copy path --
                from ghoshell_moss.core.resources.local_video import (
                    LocalVideoInfo, LocalVideoItem,
                )
                print(f"  📋 {header}")
                meta = LocalVideoInfo(
                    path=name,
                    description=stem.replace("_", " ").replace("-", " "),
                )
                item = LocalVideoItem(meta, vid_path)

            # Put into storage
            import asyncio
            loop = asyncio.new_event_loop()
            locator = loop.run_until_complete(storage.put(item))
            loop.close()

            existing_names.add(name)
            stats["imported"] += 1
            print(f"  ✅ {header} → {locator}")

        except Exception as exc:
            stats["errors"] += 1
            print(f"  ❌ {header} — {exc}")

    return stats


# -- main ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Import videos into MOSS local-video resource storage.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--dir", type=str, help="Directory containing video files")
    src_group.add_argument("--file", type=str, help="Single video file to import")

    parser.add_argument(
        "--webm", action="store_true",
        help="Convert to WebM (VP9+Opus) before importing",
    )
    parser.add_argument(
        "--fast", action="store_true",
        help="Faster WebM encoding (cpu-used=4, deadline=realtime) — lower quality, much faster",
    )
    parser.add_argument(
        "--host", type=str, default="workspace-assets",
        help="Storage host name (default: workspace-assets)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Scan and report only, don't import",
    )
    parser.add_argument(
        "--timeout", type=int, default=None,
        help="Max seconds per ffmpeg encode (default: no timeout)",
    )

    args = parser.parse_args()

    # -- resolve source paths --
    if args.dir:
        directory = Path(args.dir).expanduser().resolve()
        if not directory.is_dir():
            print(f"❌ Not a directory: {directory}", file=sys.stderr)
            sys.exit(1)
        video_paths = scan_videos(directory)
    else:
        filepath = Path(args.file).expanduser().resolve()
        if not filepath.is_file():
            print(f"❌ File not found: {filepath}", file=sys.stderr)
            sys.exit(1)
        if filepath.suffix.lower() not in _VIDEO_EXTENSIONS:
            print(f"⚠  Unsupported format: {filepath.suffix}. Supported: "
                  f"{', '.join(sorted(_VIDEO_EXTENSIONS))}", file=sys.stderr)
            sys.exit(1)
        video_paths = [filepath]

    if not video_paths:
        print(f"❌ No supported video files found.", file=sys.stderr)
        print(f"   Supported: {', '.join(sorted(_VIDEO_EXTENSIONS))}", file=sys.stderr)
        sys.exit(1)

    # -- pre-flight checks --
    if args.webm:
        if not check_ffmpeg():
            print("❌ ffmpeg not found on PATH. Install it:", file=sys.stderr)
            print("     brew install ffmpeg", file=sys.stderr)
            print("   Or run without --webm to import without conversion.", file=sys.stderr)
            sys.exit(1)
        print(f"✅ ffmpeg: {shutil.which('ffmpeg')}")

    # -- resolve storage --
    assets_dir = _assets_dir()
    print(f"📁 Assets:  {assets_dir}")
    print(f"📁 Source:  {len(video_paths)} video(s) found")
    print()

    # -- create storage --
    if args.webm:
        from ghoshell_moss.core.resources.local_video import LocalWebmStorage
        storage = LocalWebmStorage(assets_dir, host=args.host)
        print(f"📦 Storage: local-webm (WebM/VP9)")
    else:
        from ghoshell_moss.core.resources.local_video import LocalVideoStorage
        storage = LocalVideoStorage(assets_dir, host=args.host)
        print(f"📦 Storage: local-video (direct copy)")

    if args.fast and args.webm:
        print(f"⚡ Encode:  fast preset (cpu-used=4, deadline=realtime)")
    elif args.webm:
        print(f"🎯 Encode:  balanced preset (cpu-used=2, deadline=good)")

    if args.dry_run:
        print(f"🔍 Mode:    DRY RUN (no actual import)")
    print()

    # -- run --
    t_start = time.time()
    stats = import_videos_sync(
        storage,
        video_paths,
        webm_mode=args.webm,
        fast_encode=args.fast,
        dry_run=args.dry_run,
    )
    elapsed = time.time() - t_start

    # -- summary --
    print()
    print(f"{'='*60}")
    print(f"Done in {fmt_duration(elapsed)}")
    print(f"  Imported: {stats['imported']}")
    print(f"  Skipped:  {stats['skipped']}")
    print(f"  Errors:   {stats['errors']}")
    if not args.dry_run and stats["imported"] > 0:
        print(f"  Storage:  {storage._files_dir}")
        print(f"  Index:    {storage._index_path}")

    if stats["errors"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
