import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app as appmod  # noqa: E402


def test_find_llama_server_discovers_runtime_archive():
    with tempfile.TemporaryDirectory() as td:
        rewriter = Path(td)
        nested = rewriter / "runtime" / "b13572" / "llama-b13572" / "llama-server"
        nested.parent.mkdir(parents=True, exist_ok=True)
        nested.write_text("#!/bin/sh\n", encoding="utf-8")
        nested.chmod(0o755)
        with patch.dict("os.environ", {"H3_LLAMA_SERVER": ""}, clear=False):
            found = appmod._find_llama_server(rewriter)
            assert found == nested


def test_switch_creative_falls_through_when_supervisor_conf_lacks_program():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        rewriter = root / "h3-rewriter"
        model_dir = rewriter / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        model_file = model_dir / "gemma-3-4b-it-Q4_K_M.gguf"
        model_file.write_bytes(b"0" * (2 * 1024 * 1024))

        llama_bin = rewriter / "runtime" / "b13572" / "llama-b13572" / "llama-server"
        llama_bin.parent.mkdir(parents=True, exist_ok=True)
        llama_bin.write_text("#!/bin/sh\n", encoding="utf-8")
        llama_bin.chmod(0o755)

        fake_proc = MagicMock(pid=4242)
        with patch.dict(
            "os.environ",
            {
                "H3_REWRITER_DIR": str(rewriter),
                "H3_CREATIVE_MODEL_DIR": str(model_dir),
                "H3_LLAMA_SERVER": "",
                "H3_CREATIVE_MANAGED": "",
                "H3_CREATIVE_PID_FILE": str(root / "creative.pid"),
                "FACADE_WORKSPACE": str(root / "ws"),
            },
            clear=False,
        ), \
             patch.object(appmod.subprocess, "Popen", return_value=fake_proc) as popen_mock:
            downloaded, restarted = appmod._switch_creative_expander_model("standard")
            assert not downloaded
            assert restarted
            assert popen_mock.call_count == 1
            args, kwargs = popen_mock.call_args
            assert args[0][0] == str(llama_bin)
            assert str(llama_bin.parent) in kwargs["env"]["LD_LIBRARY_PATH"]
            assert "/usr/local/cuda/lib64" in kwargs["env"]["LD_LIBRARY_PATH"]
            assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "0"
