import unittest
from pathlib import Path

from manager import cli


class ManagerTests(unittest.TestCase):
    def test_parser_accepts_documented_update_command(self):
        args = cli.build_parser().parse_args(["update", "--remote", "origin", "--branch", "main", "--dry-run"])
        self.assertEqual(args.command, "update")
        self.assertEqual(args.remote, "origin")
        self.assertEqual(args.branch, "main")
        self.assertTrue(args.dry_run)

    def test_manager_resolves_repository_root(self):
        self.assertTrue((cli.ROOT / "backend" / "app.py").is_file())
        self.assertTrue((cli.ROOT / "frontend" / "package.json").is_file())
        self.assertEqual(cli.ROOT, Path(__file__).resolve().parents[1])

    def test_command_text_is_verbose_and_copyable(self):
        self.assertEqual(cli.command_text(["git", "merge", "--ff-only", "origin/main"]), "git merge --ff-only origin/main")


if __name__ == "__main__":
    unittest.main()
