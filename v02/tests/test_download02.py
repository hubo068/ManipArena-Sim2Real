"""Offline regression checks for the pinned simulation downloader."""

from contextlib import redirect_stdout
import importlib.util
from io import BytesIO, StringIO
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request


V02 = Path(__file__).resolve().parents[1]
TASKS = ("put_blocks_to_color", "pick_fruits_into_basket", "press_button_in_order")
META = f"sim/{TASKS[0]}/meta/info.json"
BODY = b'{"test":true}'


class DownloadTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        for sub in ("configs", "src", "data"):
            (root / sub).mkdir()
        # Import an isolated copy because the CLI reads its index at import time.
        cfg = json.loads((V02 / "configs/v02.json").read_text(encoding="utf-8"))
        (root / "configs/v02.json").write_text(json.dumps(cfg), encoding="utf-8")
        index = {"sha": cfg["new"], "tasks": {}}
        (root / "data/official_index.json").write_text(json.dumps(index), encoding="utf-8")
        path = root / "src/download02.py"
        shutil.copyfile(V02 / "src/download02.py", path)
        spec = importlib.util.spec_from_file_location("isolated_download02", path)
        self.d = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.d)
        self.assertEqual(self.d.base, root / "raw" / cfg["new"])
        self.d.args = SimpleNamespace(check=False, probe=False)
        self.d.token = "hf_" + "offline_fixture"
        self.d.auth = Mock(side_effect=AssertionError("unexpected credential lookup"))
        self.d.ask_local = Mock(side_effect=AssertionError("unexpected dialog"))
        self.net = Mock()
        self.d.build_opener = Mock(return_value=self.net)
        self.net.open.return_value = BytesIO(BODY)
        self.item = (META, len(BODY), self.d.oid(BODY))
        self.target = self.d.base / META

    def fake_index(self):
        # Satisfy the production manifest size check using filenames only.
        for task, n in zip(TASKS, (501, 501, 660)):
            files = [f"meta/{f}" for f in ("info.json", "episodes.jsonl",
                                         "episodes_stats.jsonl", "tasks.jsonl")]
            for i in range(n):
                files.append(f"data/chunk-000/episode_{i:06d}.parquet")
                files.extend(f"videos/chunk-000/observation.images.{camera}Img/"
                             f"episode_{i:06d}.mp4" for camera in ("face", "left", "right"))
            self.d.index["tasks"][task] = [
                (f"sim/{task}/{name}", *self.item[1:]) for name in files
            ]

    def test_authorized_origin_and_cross_site_redirect(self):
        self.assertEqual(self.d.fetch(self.item), "verified_new")
        request = self.net.open.call_args.args[0]
        self.assertEqual(request.full_url, "https://huggingface.co/datasets/"
                         f"ManipArena/maniparena-dataset/resolve/{self.d.rev}/{META}")
        self.assertEqual(request.get_header("Authorization"), "Bearer " + self.d.token)
        handler = self.d.build_opener.call_args.args[0]
        self.assertIsInstance(handler, self.d.SafeRedirect)
        # Cover both urllib's unredirected headers and an ordinary header.
        ordinary = Request(request.full_url, headers={"Authorization": "Bearer unit-test"})
        for original in (request, ordinary):
            for host in ("cdn.example.org", "huggingface.co.example.org", "huggingface.co:8443"):
                with self.subTest(host=host):
                    redirected = handler.redirect_request(
                        original, None, 302, "Found", {}, f"https://{host}/object"
                    )
                    self.assertFalse(redirected.has_header("Authorization"))

    def test_keep_auth_only_between_official_urls(self):
        redirect = self.d.SafeRedirect().redirect_request
        req = Request(self.d.host + META)
        req.add_unredirected_header("Authorization", "Bearer " + self.d.token)
        local = redirect(req, None, 307, "Next", {}, "https://huggingface.co/api/resolve-cache/item")
        self.assertEqual(local.get_header("Authorization"), req.get_header("Authorization"))
        other = redirect(local, None, 302, "Found", {}, "https://storage.example.org/file")
        back = redirect(other, None, 302, "Found", {}, "https://huggingface.co/return")
        self.assertFalse(other.has_header("Authorization") or back.has_header("Authorization"))

    def test_storage_denial_retries_from_origin(self):
        error = HTTPError("https://storage.example.org/file", 403, "expired", {}, BytesIO())
        self.net.open.side_effect = [error, BytesIO(BODY)]
        with patch.object(self.d.stop, "wait", return_value=False):
            self.assertEqual(self.d.fetch(self.item), "verified_new")
        self.assertEqual([c.args[0].full_url for c in self.net.open.call_args_list],
                         [self.d.host + META] * 2)

    def test_cooldown_shared_across_workers(self):
        with patch.object(self.d.time, "monotonic", return_value=10):
            self.d.throttle("35", 2)
            self.d.throttle("2", 2)
            self.assertEqual(self.d.resume_at, 45)
        with patch.object(self.d.time, "monotonic", return_value=48):
            self.assertTrue(self.d.ready())

    def test_upload_rejects_unlisted_entries(self):
        self.assertEqual(self.d.fetch(self.item), "verified_new")
        self.d.check_transfer_tree([self.item])
        (self.target.parent / "partial.part").write_bytes(b"interrupted")
        with self.assertRaises(SystemExit):
            self.d.check_transfer_tree([self.item])

    def test_reject_http_downgrade(self):
        request = Request("https://huggingface.co/start")
        with self.assertRaises(ValueError):
            self.d.SafeRedirect().redirect_request(
                request, None, 302, "Found", {}, "http://huggingface.co/next"
            )

    def test_auth_denial_stops_remaining_downloads(self):
        for code in (401, 403):
            with self.subTest(code=code):
                self.d.stop.clear()
                self.net.open.reset_mock()
                self.net.open.side_effect = HTTPError(
                    "https://huggingface.co/", code, "denied", {}, BytesIO()
                )
                self.assertEqual(self.d.fetch(self.item), f"HTTP_{code}")
                self.assertTrue(self.d.stop.is_set())
                self.assertEqual(self.d.fetch(self.item), "skipped")
                self.net.open.assert_called_once()
                self.assertFalse(self.target.exists())

    def test_corrupt_and_oversize_responses_are_not_saved(self):
        for content in (b"x" * len(BODY), BODY + b"x"):
            with self.subTest(length=len(content)):
                self.net.open.return_value = BytesIO(content)
                self.assertEqual(self.d.fetch(self.item), "invalid_response")
                self.assertEqual(list(self.d.base.rglob("*")), [])

    def test_verified_content_is_reused_without_redownload(self):
        self.assertEqual(self.d.fetch(self.item), "verified_new")
        self.assertEqual(self.target.read_bytes(), BODY)
        self.assertEqual(self.d.fetch(self.item), "verified_existing")
        self.net.open.assert_called_once()
        self.assertEqual(list(self.target.parent.iterdir()), [self.target])

    def test_unverified_existing_file_is_not_overwritten(self):
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(b"do not replace")
        self.assertEqual(self.d.fetch(self.item), "invalid_existing")
        self.assertEqual(self.target.read_bytes(), b"do not replace")
        self.net.open.assert_not_called()

    def test_real_and_traversal_paths_rejected_before_login(self):
        self.fake_index()
        for rel in ("real/execution_reasoning/put_blocks_to_color/data/chunk-000/"
                    "episode_000000.parquet", "sim/put_blocks_to_color/meta/../../real/info.json",
                    "/sim/put_blocks_to_color/meta/info.json", "sim/other/meta/info.json"):
            with self.subTest(rel=rel), patch.object(sys, "argv", ["download02", "--dialog"]):
                self.assertFalse(self.d.in_scope(rel))
                self.d.index["tasks"][TASKS[0]][0] = (rel, *self.item[1:])
                with self.assertRaisesRegex(ValueError, "invalid manifest"):
                    self.d.main()
        self.d.ask_local.assert_not_called()
        self.d.auth.assert_not_called()
        self.net.open.assert_not_called()

    def test_preflight_state_never_logs_credentials_or_signed_urls(self):
        self.fake_index()
        original = self.d.token
        self.d.auth = Mock(return_value=original)
        self.net.open.side_effect = HTTPError(
            "https://huggingface.co/path?secret=fixture", 403, "denied", {}, BytesIO())
        output = StringIO()
        with patch.object(sys, "argv", ["download02"]), redirect_stdout(output):
            with self.assertRaisesRegex(SystemExit, "Preflight: HTTP_403"):
                self.d.main()
        log = (self.d.root / "data/transfer_status.json").read_text()
        self.assertEqual(json.loads(log)["phase"], "stopped")
        self.assertEqual(json.loads(log)["code"], "HTTP_403")
        self.assertNotIn(original, output.getvalue() + log)
        self.assertNotIn("secret=fixture", output.getvalue() + log)

    def test_missing_and_malformed_input_stop_before_connection(self):
        self.fake_index()
        for answer, code in [("", "missing_login"), ("invalid value", "invalid_format")]:
            self.d.auth = Mock(return_value=answer)
            with patch.object(sys, "argv", ["download02"]), self.assertRaises(SystemExit):
                self.d.main()
            log = (self.d.root / "data/transfer_status.json").read_text()
            self.assertEqual(json.loads(log)["code"], code)
        self.net.open.assert_not_called()

    def test_probe_does_not_log_credentials(self):
        self.fake_index()
        dummy = self.d.token
        self.d.auth = Mock(return_value=dummy)
        self.net.open.side_effect = lambda *a, **kw: BytesIO(BODY)
        output = StringIO()
        with patch.object(sys, "argv", ["download02", "--probe", "--workers", "1"]), \
                redirect_stdout(output):
            self.d.main()
        self.assertEqual(self.net.open.call_count, 3)
        log = (self.d.root / "data/probe.json").read_text(encoding="utf-8")
        self.assertEqual(json.loads(log)["counts"], {"verified_new": 3})
        self.assertNotIn(dummy, output.getvalue() + log)
        self.assertIsNone(self.d.token)


if __name__ == "__main__":
    unittest.main()
