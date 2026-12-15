"""Offline tests for the private release verifier. No recordings or credentials."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from verify_release import REPOS, REVISIONS, check_files, check_metrics, check_snapshot, verify


def metrics(kind):
    return {
        "base_revision": REVISIONS[kind], "seed": 42, "beams": 5, "best_epoch": 2,
        "train_clips": 392, "val_clips": 42, "test_clips": 46,
        "test_calls": 7, "reference_words": 1728,
        "scores": {name: {"wer": 0.3, "cer": 0.2, "wer_ci": [0.2, 0.4], "cer_ci": [0.1, 0.3]}
                   for name in ("base", "finetuned")},
    }


class TestRelease(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.revision = "a" * 40
        self.digest = hashlib.sha256(b"fixture").hexdigest()
        (self.folder / "model.safetensors").write_bytes(b"fixture")
        (self.folder / "README.md").write_text(self.digest)
        for name in ("tokenizer_config.json", "processor_config.json", "tokenizer.json"):
            (self.folder / name).write_text("{}")
        self.model("small")

    def model(self, kind):
        config = {"model_type": "whisper", "d_model": 768 if kind == "small" else 1280}
        (self.folder / "config.json").write_text(json.dumps(config))
        (self.folder / "metrics.json").write_text(json.dumps(metrics(kind)))

    def test_file_boundaries(self):
        names = {f.name for f in self.folder.iterdir()}
        check_files(names)
        check_files(names | {".gitattributes"})
        for item in ("audio.wav", "hyp.txt", "train.csv", "run.json", ".env", "per_call.json"):
            with self.assertRaises(ValueError):
                check_files(names | {item})
        for item in names:
            with self.assertRaises(ValueError):
                check_files(names - {item})

    def test_metrics(self):
        for kind in REPOS:
            check_metrics(kind, metrics(kind))
        bad = metrics("small")
        bad["scores"]["base"]["hyp"] = "fixture"
        with self.assertRaises(ValueError):
            check_metrics("small", bad)
        for value in ([0, "abc"], [-1, 0], [0, float("nan")], [0.2, 0.1], [0], [True, 1]):
            data = metrics("turbo")
            data["scores"]["finetuned"]["wer_ci"] = value
            with self.assertRaises(ValueError):
                check_metrics("turbo", data)
        with self.assertRaises(ValueError):
            check_metrics("small", metrics("turbo"))

    def test_snapshot(self):
        for kind in REPOS:
            self.model(kind)
            check_snapshot(self.folder, kind, self.digest)
            with self.assertRaises(ValueError):
                check_snapshot(self.folder, kind, "0" * 64)
        with self.assertRaises(ValueError):
            check_snapshot(self.folder, "small", self.digest)
        (self.folder / "README.md").write_text("mismatch")
        with self.assertRaises(ValueError):
            check_snapshot(self.folder, "turbo", self.digest)

    def test_pinned_download_and_inference(self):
        info = SimpleNamespace(private=True, sha=self.revision, siblings=[
            SimpleNamespace(rfilename=f.name, size=500_000_000) for f in self.folder.iterdir()
        ])
        with patch.dict("sys.modules", {"huggingface_hub": unittest.mock.MagicMock()}) as modules:
            hub = modules["huggingface_hub"]
            hub.HfApi.return_value.model_info.return_value = info
            hub.snapshot_download.return_value = self.folder
            with patch("verify_release.check_inference") as infer, patch("builtins.print"):
                for kind in REPOS:
                    self.model(kind)
                    verify(kind, self.revision, self.digest, Path("test.wav"))
                    self.assertEqual(hub.snapshot_download.call_args.args[0], REPOS[kind])
                    self.assertEqual(hub.snapshot_download.call_args.kwargs["revision"], self.revision)
                self.assertEqual(infer.call_count, 2)
            hub.snapshot_download.reset_mock()
            for private, rev in ((False, self.revision), (True, "b" * 40)):
                info.private, info.sha = private, rev
                with self.assertRaises(ValueError):
                    verify("small", self.revision, self.digest)
            hub.snapshot_download.assert_not_called()


if __name__ == "__main__":
    unittest.main()
