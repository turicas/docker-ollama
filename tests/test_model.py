import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]


class ModelScriptTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.sandbox = Path(self.temp_dir.name)
        self.host = self.sandbox / "host"
        self.container = self.sandbox / "container"
        self.calls = self.sandbox / "calls.jsonl"
        self.mounts = {}
        compose = (REPO_DIR / "compose.yml").read_text()
        for source, target in re.findall(r"^\s+- \./([^:]+):(/[^:]+):(?:rw|ro)$", compose, re.MULTILINE):
            host_dir = self.host / source
            host_dir.mkdir(parents=True, exist_ok=True)
            container_dir = self.container / target.lstrip("/")
            container_dir.parent.mkdir(parents=True, exist_ok=True)
            container_dir.symlink_to(host_dir, target_is_directory=True)
            self.mounts[target] = host_dir

        self.ollama = self.sandbox / "ollama"
        self.ollama.write_text(
            "#!/usr/bin/env python3\n"
            "import json, sys\n"
            "from pathlib import Path\n"
            f"calls = Path({str(self.calls)!r})\n"
            "with calls.open('a') as output:\n"
            "    output.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            "if sys.argv[1] == 'create':\n"
            "    modelfile = Path(sys.argv[sys.argv.index('-f') + 1])\n"
            "    content = modelfile.read_text()\n"
            "    for line in content.splitlines():\n"
            "        if line.startswith('DRAFT ') and not Path(line[6:]).is_file():\n"
            "            sys.exit('missing draft: ' + line[6:])\n"
            "elif sys.argv[1] == 'show':\n"
            "    print('FROM fixture\\nPARAMETER num_ctx 32768')\n"
        )
        self.ollama.chmod(0o755)
        self.downloads = self.sandbox / "downloads.jsonl"
        self.bin_dir = self.sandbox / "bin"
        self.bin_dir.mkdir()
        wget = self.bin_dir / "wget"
        wget.write_text(
            "#!/usr/bin/env python3\n"
            "import json, sys\n"
            "from pathlib import Path\n"
            f"with Path({str(self.downloads)!r}).open('a') as output:\n"
            "    output.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            "target = Path(sys.argv[sys.argv.index('-O') + 1])\n"
            "target.write_bytes(b'GGUF fixture')\n"
        )
        wget.chmod(0o755)

        # Mirror container paths without Docker; only the Compose bind mounts persist on the simulated host.
        self.scripts = self.mounts["/root/scripts"]
        for script in (REPO_DIR / "scripts").glob("create-model*.sh"):
            content = script.read_text().replace("/usr/bin/ollama", str(self.ollama))
            for prefix in ("/models", "/data", "/root"):
                content = content.replace(prefix, str(self.container / prefix.lstrip("/")))
            destination = self.scripts / script.name
            destination.write_text(content)
            destination.chmod(0o755)

    def run_script(self, name, *args):
        return subprocess.run(
            [
                "bash",
                "-c",
                'PATH="$1:$PATH"; shift; exec "$@"',
                "bash",
                str(self.bin_dir),
                str(self.scripts / name),
                *args,
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )

    def read_calls(self):
        return [json.loads(line) for line in self.calls.read_text().splitlines()]

    def test_create_uses_persisted_modelfile_and_draft(self):
        draft_dir = self.mounts["/models/drafts"]
        (draft_dir / "drafter.gguf").write_bytes(b"GGUF fixture")
        self.run_script(
            "create-model.sh",
            "fixture:32k",
            "fixture-base",
            "--draft",
            "drafter.gguf",
            "--ctx",
            "32768",
            "--batch",
            "1120",
            "--draft-tokens",
            "3",
            "--renderer",
            "qwen3.5",
            "--parser",
            "qwen3.5",
            "--param",
            "presence_penalty=1.5",
            "--system",
            "A system prompt",
            "--alias",
            "fixture:latest",
            "--alias",
            "fixture:default",
        )
        modelfile = self.mounts["/models/modelfiles"] / "fixture_32k.Modelfile"
        content = modelfile.read_text()
        for line in (
            "FROM fixture-base",
            f"DRAFT {self.container}/models/drafts/drafter.gguf",
            "PARAMETER num_ctx 32768",
            "PARAMETER num_batch 1120",
            "PARAMETER draft_num_predict 3",
            "RENDERER qwen3.5",
            "PARSER qwen3.5",
            "PARAMETER presence_penalty 1.5",
            'SYSTEM """A system prompt"""',
        ):
            self.assertIn(line, content.splitlines())
        calls = self.read_calls()
        self.assertEqual(
            calls[0], ["create", "fixture:32k", "-f", str(self.container / "models/modelfiles/fixture_32k.Modelfile")]
        )
        self.assertEqual(
            calls[1:3], [["cp", "fixture:32k", "fixture:latest"], ["cp", "fixture:32k", "fixture:default"]]
        )
        self.assertEqual(calls[3], ["show", "fixture:32k", "--modelfile"])

    def test_dry_run_persists_modelfile_without_calling_ollama(self):
        self.run_script("create-model.sh", "fixture:32k", "fixture-base", "--ctx", "32768", "--dry-run")
        self.assertTrue((self.mounts["/models/modelfiles"] / "fixture_32k.Modelfile").is_file())
        self.assertFalse(self.calls.exists())

    def test_missing_draft_stops_before_creating_model(self):
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.run_script("create-model.sh", "fixture:32k", "fixture-base", "--draft", "missing.gguf")
        self.assertIn("missing.gguf not found", error.exception.stderr)
        self.assertFalse(self.calls.exists())

    def test_failed_download_removes_partial_file_and_stops(self):
        wget = self.bin_dir / "wget"
        content = wget.read_text()
        wget.write_text(content + "sys.exit(1)\n")
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_script("create-models.sh")
        self.assertFalse((self.mounts["/models/drafts"] / "mtp-gemma-4-12B-it.gguf").exists())
        self.assertFalse(self.calls.exists())
        wget.write_text(content)
        self.run_script("create-models.sh")
        self.assertTrue((self.mounts["/models/drafts"] / "mtp-gemma-4-12B-it.gguf").is_file())

    def test_catalog_downloads_draft_to_persistent_mount_and_can_run_again(self):
        self.run_script("create-models.sh")
        self.assertTrue((self.mounts["/models/drafts"] / "mtp-gemma-4-12B-it.gguf").is_file())
        calls = self.read_calls()
        created_names = [call[1] for call in calls if call[0] == "create"]
        self.assertEqual(
            created_names,
            [
                "gemma4:12b-q4-32k",
                "gemma4:12b-q4-128k",
                "gemma4:12b-q8-32k",
                "qwen3.8:27b-q3-32k",
                "qwen3.8:27b-q4-32k",
                "lfm2.5:8b-a1b-q5-32k",
                "ornith1.5:9b-q8-32k",
                "s5-nano:4b-q8-32k",
                "s5-nano:4b-q8-64k",
                "s5-nano:4b-q8-128k",
                "s5-nano:4b-q8-256k",
            ],
        )
        self.assertEqual(len(list(self.mounts["/models/modelfiles"].glob("*.Modelfile"))), len(created_names))
        self.assertEqual(calls[-1], ["list"])
        self.assertEqual(len(self.downloads.read_text().splitlines()), 1)
        self.run_script("create-models.sh")
        self.assertEqual(len(self.downloads.read_text().splitlines()), 1)
        self.assertEqual(sum(call[0] == "create" for call in self.read_calls()), 2 * len(created_names))


if __name__ == "__main__":
    unittest.main()
