import json
import os
import tempfile
import unittest
from pathlib import Path

from enter_core.cli import main as cli_main
from enter_core.governance import (
    LockfileError,
    PathEscapeError,
    dumps_strict,
    pin_lockfile,
    resolve_confined,
    verify_from_config,
)


class TestFailClosedGovernance(unittest.TestCase):
    def _setup_workspace(self, tmp: Path) -> tuple[Path, Path, Path]:
        data_root = tmp / "data"
        data_root.mkdir()
        (data_root / "a.txt").write_text("alpha", encoding="utf-8")
        sub = data_root / "dir1"
        sub.mkdir()
        (sub / "f1.txt").write_text("one", encoding="utf-8")

        cfg = {
            "study_id": "TEST_STUDY",
            "sidecar_cache": ".sidecar.json",
            "caches": {
                "cache_a": {"path": "a.txt", "kind": "file", "live_check": "nonempty_file"},
                "cache_dir": {"path": "dir1", "kind": "directory", "declared_files": ["f1.txt"]},
                "cache_ext": {"path": "ext.bin", "kind": "file", "expected_external": True},
            },
        }
        cfg_path = tmp / "caches.json"
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        lock_path = tmp / "cache.lock.json"
        return data_root, cfg_path, lock_path

    def test_all_fail_open_cases_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            data_root, cfg_path, lock_path = self._setup_workspace(tmp)

            # 1. Missing lockfile -> fail closed (exit 1)
            self.assertEqual(
                cli_main(["verify", "--config", str(cfg_path), "--data-root", str(data_root), "--lock", str(lock_path)]),
                1,
            )

            # 2. Pin succeeds, then verify passes (including never-pinned PENDING_EXTERNAL)
            self.assertEqual(
                cli_main(["pin", "--config", str(cfg_path), "--data-root", str(data_root), "--lock", str(lock_path)]),
                0,
            )
            self.assertEqual(
                cli_main(["verify", "--config", str(cfg_path), "--data-root", str(data_root), "--lock", str(lock_path)]),
                0,
            )

            # 3. Overwrite pin without --force fails closed
            self.assertEqual(
                cli_main(["pin", "--config", str(cfg_path), "--data-root", str(data_root), "--lock", str(lock_path)]),
                1,
            )

            # 4. Pin with --force archives old lock
            self.assertEqual(
                cli_main(["pin", "--config", str(cfg_path), "--data-root", str(data_root), "--lock", str(lock_path), "--force"]),
                0,
            )
            self.assertTrue(any(p.name.startswith("lock.") for p in tmp.iterdir()))

            # 5. Unlisted file in directory fails closed
            (data_root / "dir1" / "rogue.txt").write_text("rogue", encoding="utf-8")
            _, _, fails = verify_from_config(cfg_path, data_root=data_root, lock_path=lock_path, strict=True)
            self.assertTrue(any(f.reason == "UNLISTED_FILES" for f in fails))
            (data_root / "dir1" / "rogue.txt").unlink()

            # 6. Edited sidecar cache is ignored in strict mode (still hashes real file and catches tamper)
            (data_root / ".sidecar.json").write_text(json.dumps({"a.txt": {"size": 5, "mtime_ns": 0, "sha256": "fake"}}))
            (data_root / "a.txt").write_text("tampr", encoding="utf-8")
            _, _, fails_tamper = verify_from_config(cfg_path, data_root=data_root, lock_path=lock_path, strict=True)
            self.assertTrue(any(f.reason == "DIGEST_MISMATCH" for f in fails_tamper))
            (data_root / "a.txt").write_text("alpha", encoding="utf-8")

            # 7. Config drift fails closed
            cfg_obj = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg_obj["study_id"] = "DRIFTED"
            cfg_path.write_text(json.dumps(cfg_obj), encoding="utf-8")
            _, _, fails_drift = verify_from_config(cfg_path, data_root=data_root, lock_path=lock_path, strict=True)
            self.assertTrue(any(f.reason == "CONFIG_DRIFT" for f in fails_drift))

            # 8. Unknown live check fails closed
            cfg_obj["caches"]["cache_a"]["live_check"] = "nonexistent_check"
            cfg_path.write_text(json.dumps(cfg_obj), encoding="utf-8")
            _, _, fails_chk = verify_from_config(cfg_path, data_root=data_root, lock_path=lock_path, strict=True)
            self.assertTrue(any(f.reason == "LIVE_CHECK_FAILED" and "UNKNOWN_CHECK" in f.detail for f in fails_chk))

            # 9. Path traversal & symlink escape rejected
            with self.assertRaises(PathEscapeError):
                resolve_confined(data_root, "../escape.txt")
            with self.assertRaises(PathEscapeError):
                resolve_confined(data_root, "/etc/passwd")
            outside = tmp / "secret.txt"
            outside.write_text("secret", encoding="utf-8")
            link = data_root / "evil_link.txt"
            os.symlink(outside, link)
            with self.assertRaises(PathEscapeError):
                resolve_confined(data_root, "evil_link.txt")

            # 10. Strict JSON rejects NaN and Inf
            with self.assertRaises(ValueError):
                dumps_strict({"x": float("nan")})
            with self.assertRaises(ValueError):
                dumps_strict({"x": float("inf")})


if __name__ == "__main__":
    unittest.main()
