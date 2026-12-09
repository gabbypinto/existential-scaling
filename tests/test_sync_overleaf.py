"""
scripts/sync_overleaf.sh against a local bare git repo standing in for the Overleaf project.

Run: python -m unittest discover -s tests -v
"""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "sync_overleaf.sh"
ENV = {**os.environ, "GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "test@example.com",
       "GIT_COMMITTER_NAME": "test", "GIT_COMMITTER_EMAIL": "test@example.com"}


def git(*args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd, env=ENV, check=True, capture_output=True, text=True).stdout


class TestSyncOverleaf(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.remote, self.clone = t / "overleaf.git", t / "clone"
        git("init", "--quiet", "--bare", "-b", "master", str(self.remote))
        self.seed = t / "seed"
        git("init", "--quiet", "-b", "master", str(self.seed))
        (self.seed / "main.tex").write_text("prose\n")
        (self.seed / "data" / "appendix").mkdir(parents=True)
        (self.seed / "data" / "appendix" / "stale.tex").write_text("old\n")
        git("add", "-A", cwd=self.seed)
        git("commit", "--quiet", "-m", "seed", cwd=self.seed)
        git("push", "--quiet", "-u", str(self.remote), "master", cwd=self.seed)

    def tearDown(self):
        self.tmp.cleanup()

    def sync(self, *extra):
        cmd = ["bash", str(SCRIPT), "--url", f"file://{self.remote}", "--clone-dir", str(self.clone), *extra]
        return subprocess.run(cmd, env=ENV, capture_output=True, text=True)

    def generate(self):
        """What the paper scripts do: write into the clone's data/ folder."""
        (self.clone / "data" / "tables").mkdir(parents=True, exist_ok=True)
        (self.clone / "data" / "tables" / "table.tex").write_text("table v1\n")
        (self.clone / "data" / "appendix" / "stale.tex").unlink()

    def remote_files(self) -> dict:
        check = Path(self.tmp.name) / f"check{len(os.listdir(self.tmp.name))}"
        git("clone", "--quiet", str(self.remote), str(check))
        return {str(p.relative_to(check)): p.read_text() for p in check.rglob("*")
                if p.is_file() and ".git" not in p.parts}

    def test_pull_then_sync_commits_only_dest(self):
        r = self.sync("--pull")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.generate()
        (self.clone / "notes.tex").write_text("not under data/\n")
        r = self.sync()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.remote_files(), {"main.tex": "prose\n", "data/tables/table.tex": "table v1\n"})
        r = self.sync()
        self.assertIn("Nothing to sync", r.stdout)

    def test_dry_run_pushes_nothing_and_keeps_files(self):
        self.sync("--pull")
        self.generate()
        r = self.sync("--dry-run")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("data/tables/table.tex", r.stdout)
        self.assertEqual(self.remote_files(), {"main.tex": "prose\n", "data/appendix/stale.tex": "old\n"})
        self.assertTrue((self.clone / "data" / "tables" / "table.tex").exists())
        r = self.sync()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("data/tables/table.tex", self.remote_files())

    def test_rebases_onto_overleaf_edits(self):
        self.sync("--pull")
        (self.seed / "main.tex").write_text("prose edited in Overleaf\n")   # someone edits the prose meanwhile
        git("commit", "--quiet", "-am", "edit", cwd=self.seed)
        git("push", "--quiet", cwd=self.seed)
        self.generate()
        r = self.sync()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.remote_files(), {"main.tex": "prose edited in Overleaf\n",
                                               "data/tables/table.tex": "table v1\n"})

    def test_needs_a_clone(self):
        r = self.sync()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--pull", r.stdout)
        self.clone.mkdir()   # e.g. files generated before cloning
        r = self.sync("--pull")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("not a git clone", r.stdout)

    def test_refuses_project_root_as_dest(self):
        for dest in (".", "", "../x", "/abs"):
            r = self.sync("--pull", "--dest", dest)
            self.assertNotEqual(r.returncode, 0, dest)
            self.assertIn("ERROR", r.stdout)
        self.assertFalse(self.clone.exists())


if __name__ == "__main__":
    unittest.main()
