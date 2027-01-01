import unittest
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from unittest.mock import patch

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

    def test_find_node_bin_uses_nvm_bin_when_non_login_path_has_no_npm(self):
        with TemporaryDirectory() as temporary:
            node_bin = Path(temporary)
            (node_bin / "node").write_text("node", encoding="utf-8")
            (node_bin / "npm").write_text("npm", encoding="utf-8")
            previous = os.environ.get("NVM_BIN")
            os.environ["NVM_BIN"] = str(node_bin)
            try:
                self.assertEqual(cli.find_node_bin(), node_bin)
            finally:
                if previous is None:
                    os.environ.pop("NVM_BIN", None)
                else:
                    os.environ["NVM_BIN"] = previous

    def test_reconcile_supervisor_config_migrates_both_creative_port_references(self):
        with TemporaryDirectory() as temporary:
            conf_dir = Path(temporary)
            rewriter = conf_dir / "h3-prompt-rewriter.conf"
            studio = conf_dir / "h3-studio.conf"
            rewriter.write_text(
                "[program:h3-creative-expander]\ncommand=llama-server --port 8002 --ctx-size 4096\n",
                encoding="utf-8",
            )
            studio.write_text(
                'environment=H3_CREATIVE_LLM_BASE_URL="http://127.0.0.1:8002/v1"\n',
                encoding="utf-8",
            )

            changed = cli.reconcile_supervisor_config(conf_dir)

            self.assertEqual(changed, [rewriter, studio])
            self.assertIn("--port 8012 ", rewriter.read_text(encoding="utf-8"))
            self.assertIn("http://127.0.0.1:8012/v1", studio.read_text(encoding="utf-8"))
            self.assertTrue(rewriter.with_suffix(".conf.pre-creative-8012").is_file())
            self.assertTrue(studio.with_suffix(".conf.pre-creative-8012").is_file())

            self.assertEqual(cli.reconcile_supervisor_config(conf_dir), [])

    def test_ensure_arm64_torchaudio_skips_x86_64(self):
        with patch.object(cli.platform, "machine", return_value="x86_64"), patch.object(
            cli.subprocess, "run"
        ) as probe_mock, patch.object(cli, "run") as run_mock:
            self.assertFalse(cli.ensure_arm64_torchaudio())
        probe_mock.assert_not_called()
        run_mock.assert_not_called()

    def test_ensure_arm64_torchaudio_installs_via_plain_pip_when_missing(self):
        failed_probe = type("Res", (), {"returncode": 1})()
        with patch.object(cli.platform, "machine", return_value="aarch64"), patch.object(
            cli.subprocess, "run", return_value=failed_probe
        ), patch.object(cli, "run") as run_mock:
            self.assertTrue(cli.ensure_arm64_torchaudio())
        run_mock.assert_called_once_with(
            [cli.sys.executable, "-m", "pip", "install", "--no-cache-dir", "torchaudio"]
        )


if __name__ == "__main__":
    unittest.main()
