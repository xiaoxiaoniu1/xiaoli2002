#!/usr/bin/env python3
"""
Background Obsidian -> GitHub Pages auto-sync daemon worker for macOS launchd.

How it works:
  1. Invoked every 60s by launchd (`io.github.xiaoxiaoniu1.xiaoli2002-sync`).
  2. Scans mtimes of `/Users/xx/学习内容/学习资料` in ~15ms (read-only).
  3. If edits are detected, waits until the vault has been quiet (no saves) for
     `--debounce` seconds (default 180s = 3 minutes) so active writing sessions
     are coalesced into a single clean commit.
  4. Runs incremental `sync_all_four_sections()`, commits changes under `content/`,
     and pushes to `origin/main` (triggering GitHub Actions Pages deployment).

Manual usage:
  python3 auto_sync.py --now      # Sync & push immediately without waiting 3 min
  python3 auto_sync.py --status   # Show current auto-sync state & recent logs
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

from build import ASSET_EXTS, ROOT
from sync_obsidian import DEFAULT_VAULT, is_blocked_path, sync_all_four_sections

LOCK_FILE = ROOT / ".autosync.lock"
STATE_FILE = ROOT / ".autosync_state.json"
LOG_FILE = ROOT / ".autosync.log"

GIT_ENV = {
    **os.environ,
    "PATH": "/opt/homebrew/Caskroom/miniconda/base/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
    "HOME": str(Path.home()),
    "LANG": "en_US.UTF-8",
}


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    try:
        existing = LOG_FILE.read_text(encoding="utf-8").splitlines() if LOG_FILE.is_file() else []
        existing.append(line)
        LOG_FILE.write_text("\n".join(existing[-400:]) + "\n", encoding="utf-8")
    except Exception:
        pass


def scan_vault_fingerprint(vault: Path) -> tuple[str, float, int]:
    """Return (sha256_fingerprint, latest_mtime, tracked_file_count) in ~15ms."""
    h = hashlib.sha256()
    latest_mtime = 0.0
    count = 0

    for dirpath, dirnames, filenames in os.walk(vault):
        rel_dir = Path(dirpath).relative_to(vault)
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and "99-资料归档" not in d and "_归档" not in d
        )
        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            ext = os.path.splitext(fname)[1].lower()
            if ext != ".md" and ext not in ASSET_EXTS:
                continue
            rel_file = rel_dir / fname if str(rel_dir) != "." else Path(fname)
            if ext == ".md" and is_blocked_path(rel_file):
                continue
            full_path = os.path.join(dirpath, fname)
            try:
                st = os.stat(full_path)
            except OSError:
                continue
            mtime_ns = st.st_mtime_ns
            if st.st_mtime > latest_mtime:
                latest_mtime = st.st_mtime
            h.update(f"{rel_file.as_posix()}|{st.st_size}|{mtime_ns}\n".encode("utf-8"))
            count += 1

    return h.hexdigest(), latest_mtime, count


def load_state() -> dict:
    if STATE_FILE.is_file():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_state(data: dict) -> None:
    STATE_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def run_git(args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=ROOT,
        env=GIT_ENV,
        text=True,
        capture_output=True,
        check=check,
    )


def has_unpushed_commits() -> bool:
    res = run_git(["rev-list", "--count", "origin/main..HEAD"])
    return int(res.stdout.strip()) > 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--vault", type=Path, default=DEFAULT_VAULT)
    parser.add_argument("--debounce", type=int, default=180, help="Quiet seconds after last Obsidian save before syncing (default 180)")
    parser.add_argument("--now", action="store_true", help="Bypass debounce timer and sync/push immediately")
    parser.add_argument("--init-baseline", action="store_true", help="Record current vault fingerprint as already synced")
    parser.add_argument("--status", action="store_true", help="Print current sync status and recent log lines")
    args = parser.parse_args()

    vault = args.vault.expanduser().resolve()
    if not vault.is_dir():
        raise SystemExit(f"Obsidian vault not found: {vault}")

    if args.status:
        st = load_state()
        fp, latest, cnt = scan_vault_fingerprint(vault)
        print(f"Vault: {vault} ({cnt} tracked files)")
        print(f"Latest vault edit: {datetime.fromtimestamp(latest).strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"In sync with last push: {fp == st.get('last_synced_fingerprint')}")
        print(f"Last synced at: {st.get('last_synced_at', 'never')}")
        if LOG_FILE.is_file():
            print("\nRecent logs:")
            for ln in LOG_FILE.read_text(encoding="utf-8").splitlines()[-10:]:
                print(" ", ln)
        return

    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_FILE, "w", encoding="utf-8") as lock_fp:
        try:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return

        fp, latest_mtime, file_cnt = scan_vault_fingerprint(vault)
        state = load_state()

        if args.init_baseline:
            save_state({
                "last_synced_fingerprint": fp,
                "last_synced_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "tracked_files": file_cnt,
            })
            log(f"Initialized baseline fingerprint ({file_cnt} vault files).")
            return

        if run_git(["branch", "--show-current"]).stdout.strip() != "main":
            log("Auto-sync paused outside main.")
            return
        unpushed = has_unpushed_commits()
        if fp == state.get("last_synced_fingerprint") and not unpushed and not args.now:
            return

        quiet_secs = time.time() - latest_mtime
        if not args.now and fp != state.get("last_synced_fingerprint") and quiet_secs < args.debounce:
            if state.get("pending_fingerprint") != fp:
                log(f"Detected Obsidian edit; waiting for {args.debounce}s quiet window (currently quiet {int(quiet_secs)}s).")
                state["pending_fingerprint"] = fp
                save_state(state)
            return

        log("Starting incremental Obsidian -> xiaoli2002 sync...")
        notes_cnt, figs_cnt = sync_all_four_sections(vault, dry_run=False)

        status_res = run_git(["status", "--porcelain", "content/"], check=True)
        if status_res.stdout.strip():
            run_git(["add", "content/"], check=True)
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
            commit_res = run_git(
                ["commit", "-m", f"docs(sync): auto-sync Obsidian vault ({stamp})", "--", "content/"],
                check=False,
            )
            if commit_res.returncode != 0:
                log(f"git commit failed (will retry next cycle): {commit_res.stderr.strip()[:200]}")
                return
            log(f"Committed updated content ({notes_cnt} notes, {figs_cnt} figures).")

        if has_unpushed_commits():
            push_res = run_git(["push", "origin", "main"], check=False)
            if push_res.returncode != 0:
                log(f"git push failed (will retry next cycle): {push_res.stderr.strip()[:200]}")
                return
            log("Successfully pushed to origin/main (GitHub Pages deploy triggered).")

        save_state({
            "last_synced_fingerprint": fp,
            "last_synced_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "tracked_files": file_cnt,
        })


if __name__ == "__main__":
    main()
