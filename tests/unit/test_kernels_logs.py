# coding=utf-8
import unittest
from unittest.mock import patch, MagicMock, call
import io
import json
import os
import tempfile
import sys
import builtins

import requests

sys.path.insert(0, "../..")

from kaggle.api.kaggle_api_extended import KaggleApi


def _sse_lines(events):
    """Encode a list of event payloads as SSE `data:` lines."""
    out = []
    for evt in events:
        payload = evt if isinstance(evt, str) else json.dumps(evt, ensure_ascii=False)
        out.append(f"data: {payload}".encode("utf-8"))
        out.append(b"")  # SSE event terminator
    return out


class TestKernelsLogs(unittest.TestCase):
    """Tests for the kernels_logs / kernels_logs_stream / kernels_logs_cli methods."""

    def setUp(self):
        self.api = KaggleApi.__new__(KaggleApi)
        self.api.config_values = {"username": "testuser"}

    @patch("kaggle.api.kaggle_api_extended.requests.get")
    @patch.object(KaggleApi, "build_kaggle_client")
    def test_kernels_output_file_pattern_searches_all_pages(self, mock_client, mock_get):
        """Test output download applies file_pattern across all paged results."""
        first_response = MagicMock()
        first_response.files = [MagicMock(file_name="first.txt", url="https://example.com/first.txt")]
        first_response.next_page_token = "page-2"
        first_response.log = None

        second_response = MagicMock()
        second_response.files = [MagicMock(file_name="result.png", url="https://example.com/result.png")]
        second_response.next_page_token = ""
        second_response.log = None

        mock_kaggle = MagicMock()
        mock_kaggle.kernels.kernels_api_client.list_kernel_session_output.side_effect = [
            first_response,
            second_response,
        ]
        mock_client.return_value.__enter__ = MagicMock(return_value=mock_kaggle)
        mock_client.return_value.__exit__ = MagicMock(return_value=False)
        mock_get.return_value = MagicMock(content=b"png")
        self.api.download_needed = MagicMock(return_value=True)  # type: ignore[method-assign]
        self.api.download_file = MagicMock()  # type: ignore[method-assign]

        with tempfile.TemporaryDirectory() as temp_dir:
            outfiles, token = self.api.kernels_output(
                "owner/kernel-slug", temp_dir, file_pattern=r".*\.png$", quiet=True, page_size=1
            )

        self.assertEqual(token, "")
        self.assertEqual(len(outfiles), 1)
        self.assertTrue(outfiles[0].endswith("result.png"))
        mock_get.assert_called_once_with("https://example.com/result.png", stream=True, timeout=300)
        self.assertEqual(mock_kaggle.kernels.kernels_api_client.list_kernel_session_output.call_count, 2)
        second_request = mock_kaggle.kernels.kernels_api_client.list_kernel_session_output.call_args_list[1][0][0]
        self.assertEqual(second_request.page_token, "page-2")
        self.assertEqual(second_request.page_size, 1)

    @patch("kaggle.api.kaggle_api_extended.requests.get")
    @patch.object(KaggleApi, "build_kaggle_client")
    def test_kernels_output_page_token_downloads_specific_page(self, mock_client, mock_get):
        """Test output download uses a supplied page token for one page only."""
        response = MagicMock()
        response.files = [MagicMock(file_name="page-file.csv", url="https://example.com/page-file.csv")]
        response.next_page_token = "page-3"
        response.log = None

        mock_kaggle = MagicMock()
        mock_kaggle.kernels.kernels_api_client.list_kernel_session_output.return_value = response
        mock_client.return_value.__enter__ = MagicMock(return_value=mock_kaggle)
        mock_client.return_value.__exit__ = MagicMock(return_value=False)
        mock_get.return_value = MagicMock(content=b"csv")
        self.api.download_needed = MagicMock(return_value=True)  # type: ignore[method-assign]
        self.api.download_file = MagicMock()  # type: ignore[method-assign]

        with tempfile.TemporaryDirectory() as temp_dir:
            outfiles, token = self.api.kernels_output(
                "owner/kernel-slug", temp_dir, quiet=True, page_token="page-2", page_size=50
            )

        self.assertEqual(token, "page-3")
        self.assertEqual(len(outfiles), 1)
        self.assertTrue(outfiles[0].endswith("page-file.csv"))
        mock_kaggle.kernels.kernels_api_client.list_kernel_session_output.assert_called_once()
        request = mock_kaggle.kernels.kernels_api_client.list_kernel_session_output.call_args[0][0]
        self.assertEqual(request.page_token, "page-2")
        self.assertEqual(request.page_size, 50)

    @patch("kaggle.api.kaggle_api_extended.requests.get")
    @patch.object(KaggleApi, "build_kaggle_client")
    def test_kernels_output_failed_download_is_not_written(self, mock_client, mock_get):
        """Test a failed file download raises instead of saving the error body."""
        import requests as _requests

        response = MagicMock()
        response.files = [MagicMock(file_name="submission.csv", url="https://example.com/submission.csv")]
        response.next_page_token = ""
        response.log = None

        mock_kaggle = MagicMock()
        mock_kaggle.kernels.kernels_api_client.list_kernel_session_output.return_value = response
        mock_client.return_value.__enter__ = MagicMock(return_value=mock_kaggle)
        mock_client.return_value.__exit__ = MagicMock(return_value=False)

        error_body = b"<Error><Code>AccessDenied</Code></Error>"
        failed = MagicMock(status_code=403, content=error_body, headers={"Content-Length": str(len(error_body))})
        failed.raise_for_status.side_effect = _requests.exceptions.HTTPError("403 Client Error", response=failed)
        mock_get.return_value = failed

        captured = io.StringIO()
        sys.stdout = captured
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                with self.assertRaises(_requests.exceptions.HTTPError):
                    self.api.kernels_output("owner/kernel-slug", temp_dir, quiet=False)
                self.assertFalse(os.path.exists(os.path.join(temp_dir, "submission.csv")))
        finally:
            sys.stdout = sys.__stdout__
        self.assertNotIn("Output file downloaded", captured.getvalue())

    @patch.object(KaggleApi, "kernels_output")
    def test_kernels_output_cli_passes_page_size(self, mock_output):
        """Test CLI wrapper passes page_size to kernels_output."""
        mock_output.return_value = ([], "")

        self.api.kernels_output_cli("owner/kernel-slug", page_size=75)

        mock_output.assert_called_once_with(
            "owner/kernel-slug", None, None, False, False, page_token=None, page_size=75
        )

    @patch.object(KaggleApi, "build_kaggle_client")
    @patch.object(KaggleApi, "validate_kernel_string")
    def test_kernels_logs_returns_log_string(self, mock_validate, mock_client):
        mock_response = MagicMock()
        mock_response.log = "Line 1\nLine 2\nLine 3"
        mock_kaggle = MagicMock()
        mock_kaggle.kernels.kernels_api_client.list_kernel_session_output.return_value = mock_response
        mock_client.return_value.__enter__ = MagicMock(return_value=mock_kaggle)
        mock_client.return_value.__exit__ = MagicMock(return_value=False)

        result = self.api.kernels_logs("owner/kernel-slug")
        self.assertEqual(result, "Line 1\nLine 2\nLine 3")

    @patch.object(KaggleApi, "build_kaggle_client")
    @patch.object(KaggleApi, "validate_kernel_string")
    def test_kernels_logs_returns_empty_string_when_no_log(self, mock_validate, mock_client):
        mock_response = MagicMock()
        mock_response.log = None
        mock_kaggle = MagicMock()
        mock_kaggle.kernels.kernels_api_client.list_kernel_session_output.return_value = mock_response
        mock_client.return_value.__enter__ = MagicMock(return_value=mock_kaggle)
        mock_client.return_value.__exit__ = MagicMock(return_value=False)

        result = self.api.kernels_logs("owner/kernel-slug")
        self.assertEqual(result, "")

    def test_kernels_logs_raises_when_kernel_none(self):
        with self.assertRaises(ValueError):
            self.api.kernels_logs(None)

    @patch.object(KaggleApi, "build_kaggle_client")
    @patch.object(KaggleApi, "get_config_value", return_value="defaultuser")
    def test_kernels_logs_uses_default_user_for_bare_slug(self, mock_config, mock_client):
        mock_response = MagicMock()
        mock_response.log = "some log"
        mock_kaggle = MagicMock()
        mock_kaggle.kernels.kernels_api_client.list_kernel_session_output.return_value = mock_response
        mock_client.return_value.__enter__ = MagicMock(return_value=mock_kaggle)
        mock_client.return_value.__exit__ = MagicMock(return_value=False)

        result = self.api.kernels_logs("my-kernel")
        self.assertEqual(result, "some log")

        call_args = mock_kaggle.kernels.kernels_api_client.list_kernel_session_output.call_args
        request = call_args[0][0]
        self.assertEqual(request.user_name, "defaultuser")
        self.assertEqual(request.kernel_slug, "my-kernel")

    # ------------------------------------------------------------------
    # kernels_logs_stream (live SSE)
    # ------------------------------------------------------------------

    def _make_streaming_kaggle_client(self, response_mock):
        http_session = MagicMock()
        http_session.headers = {"User-Agent": "test", "Content-Type": "application/json"}
        http_session.auth = None
        http_session.get.return_value = response_mock

        http_client = MagicMock()
        http_client._session = http_session
        http_client._endpoint = "http://localhost"
        # Force the non-PROD code path so we exercise the `/api` prefix.
        http_client._env = MagicMock(name="LOCAL")

        kaggle = MagicMock()
        kaggle._http_client = http_client

        cm = MagicMock()
        cm.__enter__ = MagicMock(return_value=kaggle)
        cm.__exit__ = MagicMock(return_value=False)
        return cm, http_session

    @staticmethod
    def _sse_response(events):
        response = MagicMock()
        response.headers = {"Content-Type": "text/event-stream"}
        response.iter_lines.return_value = iter(_sse_lines(events))
        response.raise_for_status = MagicMock()
        return response

    @staticmethod
    def _blob_response(events, content_type="application/json"):
        # The midtier serves completed-session logs as a JSON array of
        # {stream_name, time, data} objects — same shape as live SSE events.
        response = MagicMock()
        response.headers = {"Content-Type": content_type}
        response.text = json.dumps(events)
        response.raise_for_status = MagicMock()
        return response

    @staticmethod
    def _raw_blob_response(body, content_type="text/plain"):
        response = MagicMock()
        response.headers = {"Content-Type": content_type}
        response.text = body
        response.raise_for_status = MagicMock()
        return response

    @patch.object(KaggleApi, "build_kaggle_client")
    @patch.object(KaggleApi, "validate_kernel_string")
    def test_kernels_logs_stream_yields_events_and_stops_on_sentinel(self, _validate, mock_client):
        events = [
            {"stream_name": "stdout", "time": "t1", "data": "hello"},
            {"stream_name": "stderr", "time": "t2", "data": "warn"},
            "END_OF_LOG",
            # Anything after the sentinel must be ignored.
            {"stream_name": "stdout", "time": "t3", "data": "ignored"},
        ]
        response = self._sse_response(events)

        cm, http_session = self._make_streaming_kaggle_client(response)
        # Force PROD path off
        with patch("kaggle.api.kaggle_api_extended.KaggleEnv") as mock_env:
            mock_env.PROD = "PROD"
            cm.__enter__.return_value._http_client._env = "LOCAL"
            mock_client.return_value = cm

            result = list(self.api.kernels_logs_stream("owner/kernel-slug"))

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["data"], "hello")
        self.assertEqual(result[1]["data"], "warn")

        # Verify URL and Accept header (advertise SSE but accept anything for blob fallback).
        call_args = http_session.get.call_args
        url = call_args[0][0]
        self.assertEqual(url, "http://localhost/api/v1/kernels/logs/stream/owner/kernel-slug")
        self.assertEqual(call_args.kwargs["headers"]["Accept"], "text/event-stream, */*")
        self.assertNotIn("Content-Type", call_args.kwargs["headers"])
        self.assertTrue(call_args.kwargs["stream"])
        response.close.assert_called_once()

    @patch.object(KaggleApi, "build_kaggle_client")
    @patch.object(KaggleApi, "validate_kernel_string")
    def test_kernels_logs_stream_handles_non_json_payload(self, _validate, mock_client):
        response = MagicMock()
        response.headers = {"Content-Type": "text/event-stream"}
        response.iter_lines.return_value = iter(_sse_lines(["not-json", "END_OF_LOG"]))
        response.raise_for_status = MagicMock()

        cm, _ = self._make_streaming_kaggle_client(response)
        with patch("kaggle.api.kaggle_api_extended.KaggleEnv") as mock_env:
            mock_env.PROD = "PROD"
            cm.__enter__.return_value._http_client._env = "LOCAL"
            mock_client.return_value = cm
            result = list(self.api.kernels_logs_stream("owner/kernel-slug"))

        self.assertEqual(result, [{"data": "not-json"}])

    @patch.object(KaggleApi, "build_kaggle_client")
    @patch.object(KaggleApi, "validate_kernel_string")
    def test_kernels_logs_stream_reads_live_log_as_utf8(self, _validate, mock_client):
        events = [
            {"stream_name": "stdout", "time": 1.0, "data": "Đã xong — 100%|████|\n"},
            # In UTF-8 "✅" and "х" contain the byte 0x85, which is a line break in Latin-1.
            {"stream_name": "stdout", "time": 2.0, "data": "settings ✅ хорошо\n"},
            # str.splitlines() breaks at both of these characters.
            {"stream_name": "stdout", "time": 3.0, "data": "one\u0085two\u2028three\n"},
        ]
        # A real Response, because `requests` picks the wrong charset for this content type.
        response = requests.Response()
        response.status_code = 200
        response.headers["Content-Type"] = "text/event-stream"
        response.encoding = requests.utils.get_encoding_from_headers(response.headers)
        response.raw = io.BytesIO(b"\n".join(_sse_lines([*events, "END_OF_LOG"])))

        cm, _ = self._make_streaming_kaggle_client(response)
        with patch("kaggle.api.kaggle_api_extended.KaggleEnv") as mock_env:
            mock_env.PROD = "PROD"
            cm.__enter__.return_value._http_client._env = "LOCAL"
            mock_client.return_value = cm
            result = list(self.api.kernels_logs_stream("owner/kernel-slug"))

        self.assertEqual(result, events)

    @patch.object(KaggleApi, "build_kaggle_client")
    @patch.object(KaggleApi, "validate_kernel_string")
    def test_kernels_logs_stream_falls_back_to_blob_for_completed_session(self, _validate, mock_client):
        # When the session is done the midtier returns the persisted GCS blob
        # as a JSON array of {stream_name, time, data} objects — same shape
        # as live SSE events. Yield them as-is so the CLI renders them
        # identically to a live stream.
        response = self._blob_response(
            [
                {"stream_name": "stdout", "time": 1.0, "data": "line one\n"},
                {"stream_name": "stderr", "time": 2.0, "data": "line two\n"},
                {"stream_name": "stdout", "time": 3.0, "data": "line three\n"},
            ]
        )

        cm, _ = self._make_streaming_kaggle_client(response)
        with patch("kaggle.api.kaggle_api_extended.KaggleEnv") as mock_env:
            mock_env.PROD = "PROD"
            cm.__enter__.return_value._http_client._env = "LOCAL"
            mock_client.return_value = cm
            result = list(self.api.kernels_logs_stream("owner/kernel-slug"))

        self.assertEqual(
            [event["data"] for event in result],
            ["line one\n", "line two\n", "line three\n"],
        )
        self.assertEqual(result[1]["stream_name"], "stderr")
        response.close.assert_called_once()

    @patch.object(KaggleApi, "build_kaggle_client")
    @patch.object(KaggleApi, "validate_kernel_string")
    def test_kernels_logs_stream_blob_fallback_with_octet_stream(self, _validate, mock_client):
        # GCS blobs may come back as application/octet-stream; same JSON
        # handling applies.
        response = self._blob_response(
            [{"stream_name": "stdout", "time": 1.0, "data": "only-line\n"}],
            content_type="application/octet-stream",
        )

        cm, _ = self._make_streaming_kaggle_client(response)
        with patch("kaggle.api.kaggle_api_extended.KaggleEnv") as mock_env:
            mock_env.PROD = "PROD"
            cm.__enter__.return_value._http_client._env = "LOCAL"
            mock_client.return_value = cm
            result = list(self.api.kernels_logs_stream("owner/kernel-slug"))

        self.assertEqual([event["data"] for event in result], ["only-line\n"])

    @patch.object(KaggleApi, "build_kaggle_client")
    @patch.object(KaggleApi, "validate_kernel_string")
    def test_kernels_logs_stream_blob_fallback_handles_non_json(self, _validate, mock_client):
        # If the blob isn't JSON (legacy or unexpected format), still yield
        # something readable line-by-line.
        response = self._raw_blob_response("plain line one\nplain line two\n")

        cm, _ = self._make_streaming_kaggle_client(response)
        with patch("kaggle.api.kaggle_api_extended.KaggleEnv") as mock_env:
            mock_env.PROD = "PROD"
            cm.__enter__.return_value._http_client._env = "LOCAL"
            mock_client.return_value = cm
            result = list(self.api.kernels_logs_stream("owner/kernel-slug"))

        self.assertEqual(result, [{"data": "plain line one"}, {"data": "plain line two"}])

    def test_kernels_logs_stream_raises_when_kernel_none(self):
        with self.assertRaises(ValueError):
            list(self.api.kernels_logs_stream(None))

    # ------------------------------------------------------------------
    # kernels_logs_cli
    # ------------------------------------------------------------------

    @patch.object(KaggleApi, "kernels_logs")
    def test_kernels_logs_cli_oneshot(self, mock_logs):
        mock_logs.return_value = "Line 1\nLine 2\nDone"
        captured = io.StringIO()
        sys.stdout = captured
        try:
            self.api.kernels_logs_cli("owner/kernel-slug")
        finally:
            sys.stdout = sys.__stdout__
        self.assertEqual(captured.getvalue(), "Line 1\nLine 2\nDone\n")
        mock_logs.assert_called_once_with("owner/kernel-slug")

    @patch.object(KaggleApi, "kernels_logs")
    def test_kernels_logs_cli_uses_kernel_opt(self, mock_logs):
        mock_logs.return_value = "log output"
        captured = io.StringIO()
        sys.stdout = captured
        try:
            self.api.kernels_logs_cli(None, kernel_opt="owner/kernel-slug")
        finally:
            sys.stdout = sys.__stdout__
        mock_logs.assert_called_once_with("owner/kernel-slug")

    @patch.object(KaggleApi, "kernels_logs_stream")
    def test_kernels_logs_cli_follow_streams_events(self, mock_stream):
        mock_stream.return_value = iter(
            [
                {"stream_name": "stdout", "time": "t1", "data": "hello"},
                {"stream_name": "stderr", "time": "t2", "data": "warn\n"},
                {"stream_name": "stdout", "time": "t3", "data": "bye"},
            ]
        )
        captured = io.StringIO()
        sys.stdout = captured
        try:
            self.api.kernels_logs_cli("owner/kernel-slug", follow=True)
        finally:
            sys.stdout = sys.__stdout__

        # Each event's data is printed; lines without trailing newline get one.
        self.assertEqual(captured.getvalue(), "hello\nwarn\nbye\n")
        mock_stream.assert_called_once_with("owner/kernel-slug")

    @patch.object(KaggleApi, "kernels_logs_stream")
    def test_kernels_logs_cli_follow_skips_events_without_data(self, mock_stream):
        mock_stream.return_value = iter(
            [
                {"stream_name": "stdout", "time": "t1"},
                {"stream_name": "stdout", "time": "t2", "data": "only-line"},
            ]
        )
        captured = io.StringIO()
        sys.stdout = captured
        try:
            self.api.kernels_logs_cli("owner/kernel-slug", follow=True)
        finally:
            sys.stdout = sys.__stdout__
        self.assertEqual(captured.getvalue(), "only-line\n")

    @patch.object(KaggleApi, "kernels_logs")
    def test_kernels_logs_cli_log_has_no_hint(self, mock_logs):
        mock_logs.return_value = "Line 1"
        out, err = io.StringIO(), io.StringIO()
        sys.stdout, sys.stderr = out, err
        try:
            self.api.kernels_logs_cli("owner/kernel-slug")
        finally:
            sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
        self.assertEqual(out.getvalue(), "Line 1\n")
        self.assertEqual(err.getvalue(), "")

    @patch.object(KaggleApi, "kernels_logs")
    def test_kernels_logs_cli_empty_log(self, mock_logs):
        mock_logs.return_value = ""
        out, err = io.StringIO(), io.StringIO()
        sys.stdout, sys.stderr = out, err
        try:
            self.api.kernels_logs_cli("owner/kernel-slug")
        finally:
            sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
        self.assertEqual(out.getvalue(), "\n")  # stdout unchanged for scripts
        self.assertIn("kaggle kernels logs owner/kernel-slug -f", err.getvalue())

    @patch.object(KaggleApi, "kernels_logs_stream")
    @patch.object(KaggleApi, "kernels_logs")
    def test_kernels_logs_cli_interval_is_ignored(self, mock_logs, mock_stream):
        # `interval` is retained for backwards compatibility but no longer used.
        mock_stream.return_value = iter([])
        self.api.kernels_logs_cli("owner/kernel-slug", follow=True, interval=42)
        mock_logs.assert_not_called()

    @patch("kaggle.api.kaggle_api_extended.time.sleep")
    @patch.object(KaggleApi, "kernels_logs_stream")
    def test_kernels_logs_cli_follow_reconnects_and_dedupes(self, mock_stream, mock_sleep):
        """On a mid-stream drop the CLI reconnects and skips replayed events."""
        import requests as _requests

        def first_attempt():
            yield {"stream_name": "stdout", "time": "t1", "data": "one"}
            yield {"stream_name": "stdout", "time": "t2", "data": "two"}
            raise _requests.exceptions.ChunkedEncodingError("dropped")

        def second_attempt():
            # Server replays from the beginning on reconnect.
            yield {"stream_name": "stdout", "time": "t1", "data": "one"}
            yield {"stream_name": "stdout", "time": "t2", "data": "two"}
            yield {"stream_name": "stdout", "time": "t3", "data": "three"}

        mock_stream.side_effect = [first_attempt(), second_attempt()]

        captured_out = io.StringIO()
        captured_err = io.StringIO()
        sys.stdout = captured_out
        sys.stderr = captured_err
        try:
            self.api.kernels_logs_cli("owner/kernel-slug", follow=True)
        finally:
            sys.stdout = sys.__stdout__
            sys.stderr = sys.__stderr__

        self.assertEqual(captured_out.getvalue(), "one\ntwo\nthree\n")
        # The first reconnect after a successful read stays silent — the LB
        # cuts idle SSE connections routinely, so reporting it would be noise.
        self.assertEqual(captured_err.getvalue(), "")
        self.assertEqual(mock_stream.call_count, 2)
        mock_sleep.assert_called_once()

    @patch("kaggle.api.kaggle_api_extended.time.sleep")
    @patch.object(KaggleApi, "kernels_logs_stream")
    def test_kernels_logs_cli_follow_reports_only_repeat_failures(self, mock_stream, mock_sleep):
        """A second consecutive failure with no new data surfaces the warning."""
        import requests as _requests

        def fail_immediately():
            if False:
                yield
            raise _requests.exceptions.ConnectionError("nope")

        def succeed():
            yield {"stream_name": "stdout", "time": "t1", "data": "done"}

        # Two back-to-back failures (no progress), then a clean stream.
        mock_stream.side_effect = [fail_immediately(), fail_immediately(), succeed()]

        captured_out = io.StringIO()
        captured_err = io.StringIO()
        sys.stdout = captured_out
        sys.stderr = captured_err
        try:
            self.api.kernels_logs_cli("owner/kernel-slug", follow=True)
        finally:
            sys.stdout = sys.__stdout__
            sys.stderr = sys.__stderr__

        self.assertEqual(captured_out.getvalue(), "done\n")
        # Exactly one "reconnecting" message — printed on the second failure
        # (the first stays silent).
        self.assertEqual(captured_err.getvalue().count("reconnecting"), 1)

    @patch("kaggle.api.kaggle_api_extended.time.sleep")
    @patch.object(KaggleApi, "kernels_logs_stream")
    def test_kernels_logs_cli_follow_gives_up_after_max_failures(self, mock_stream, mock_sleep):
        """After repeated failures with no new data the CLI exits gracefully."""
        import requests as _requests

        def always_fails():
            if False:
                yield  # generator that never yields, then raises
            raise _requests.exceptions.ConnectionError("nope")

        # Five consecutive failures with no progress should trigger giveup.
        mock_stream.side_effect = [always_fails() for _ in range(5)]

        captured_err = io.StringIO()
        sys.stderr = captured_err
        try:
            self.api.kernels_logs_cli("owner/kernel-slug", follow=True)
        finally:
            sys.stderr = sys.__stderr__

        self.assertIn("giving up", captured_err.getvalue())
        self.assertEqual(mock_stream.call_count, 5)

    @patch("kaggle.api.kaggle_api_extended.requests.get")
    @patch.object(KaggleApi, "build_kaggle_client")
    def test_kernels_output_writes_non_ascii_log(self, mock_client, mock_get):
        """Test the kernel log is written as UTF-8 regardless of locale encoding."""
        log_text = "Installing packages\n\u2588\u2588\u2588\u2588 100%\n\u25b6 done\n"

        response = MagicMock()
        response.files = []
        response.next_page_token = ""
        response.log = log_text

        mock_kaggle = MagicMock()
        mock_kaggle.kernels.kernels_api_client.list_kernel_session_output.return_value = response
        mock_client.return_value.__enter__ = MagicMock(return_value=mock_kaggle)
        mock_client.return_value.__exit__ = MagicMock(return_value=False)

        real_open = builtins.open

        def _windows_open(file, mode="r", *args, **kwargs):
            if "b" not in mode and kwargs.get("encoding") is None:
                kwargs["encoding"] = "cp1252"
            return real_open(file, mode, *args, **kwargs)

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("builtins.open", _windows_open):
                outfiles, _ = self.api.kernels_output("owner/kernel-slug", temp_dir, quiet=True)

            self.assertEqual(len(outfiles), 1)
            self.assertTrue(outfiles[0].endswith("kernel-slug.log"))
            with real_open(outfiles[0], encoding="utf-8") as f:
                self.assertEqual(f.read(), log_text)


if __name__ == "__main__":
    unittest.main()
