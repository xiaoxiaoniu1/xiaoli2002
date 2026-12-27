import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import auto_sync
import build
import sync_obsidian as sync


class SyncTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.vault = root / "vault"
        self.vault.mkdir()
        self.content = root / "content"
        self.content.mkdir()
        for module in (build, sync):
            self.use(module, "CONTENT_DIR", self.content)
        for name in ("LOCK_FILE", "LOG_FILE", "STATE_FILE"):
            self.use(auto_sync, name, root / name)

    def use(self, module, name, value):
        override = patch.object(module, name, value)
        override.start()
        self.addCleanup(override.stop)

    def note(self, name, marker, project="OpsGuard-Agent"):
        p = self.vault / "02-项目实战笔记" / project / f"{name}.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(marker + name * 50, encoding="utf-8")
        return p

    def test_private_notes(self):
        self.note("yes", "")
        for name, header in [("draft", "draft: true"), ("comment", "publish: false # local"),
                             ("bom", "publish: false"), ("quoted", "draft: 'true' # local")]:
            raw = ("\ufeff" if name == "bom" else "") + f"---\n{header}\n---\n"
            self.note(name, raw + "![img](private.svg)\n")
            manual = self.content / "manual" / (name + ".md")
            manual.parent.mkdir(exist_ok=True)
            manual.write_text(raw + "do not publish", encoding="utf-8")
        self.assertFalse(build.load_vault()[1].by_id)
        (self.vault / "private.svg").write_text("<svg/>")
        sync.sync_all_four_sections(self.vault)
        self.assertEqual(len(list(self.content.rglob("*.md"))), 1 + len(sync.SUPPLEMENTAL_NOTES))
        self.assertFalse(list(self.content.rglob("*.svg")))

    def test_empty_vault_keeps_content(self):
        old = self.content / "keep.md"
        old.write_text("previous")
        for empty in (True, False):
            if not empty:
                self.note("draft", "---\ndraft: true\n---\n")
            with self.assertRaises(RuntimeError):
                sync.sync_all_four_sections(self.vault)
            self.assertEqual(old.read_text(), "previous")

    def test_distinct_competition_files(self):
        for name in ("a", "b"):
            self.note(name, "", "WSDM-2027")
        sync.sync_all_four_sections(self.vault)
        paths = list((self.content / "02-项目笔记/04-Agent算法与系统赛事").glob("*.md"))
        self.assertEqual({p.read_text().strip() for p in paths}, {"a"*50, "b"*50})

    def test_slug_collision(self):
        folder = self.content / "chapter"
        folder.mkdir()
        for i, slug in enumerate(["x", "x", "x-2", "x"]):
            (folder / f"{i}.md").write_text(f"---\nslug: {slug}\n---\ntext")
        self.assertEqual(len(build.load_vault()[1].by_id), 4)

    def test_failed_commit_retries_without_recording_success(self):
        self.note("example", "")
        calls = []
        def git(args, check=True):
            calls.append(args)
            result = {"status": "M content/example.md", "branch": "main", "rev-list": "0"}
            return SimpleNamespace(returncode=int(args[0] == "commit"), stdout=result.get(args[0], ""), stderr="failed")
        with patch.object(auto_sync, "run_git", git), patch.object(auto_sync, "sync_all_four_sections", return_value=(1, 0)), \
                patch.object(sys, "argv", ["sync", "--vault", str(self.vault), "--debounce", "0"]):
            auto_sync.main()
            auto_sync.main()
        self.assertEqual(sum(c[0] == "commit" for c in calls), 2)
        self.assertFalse(auto_sync.load_state().get("last_synced_fingerprint"))
        self.assertFalse(any(c[0] == "push" for c in calls))


if __name__ == "__main__":
    unittest.main()
