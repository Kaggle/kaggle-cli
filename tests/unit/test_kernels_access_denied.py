# coding=utf-8
"""The error raised when the API denies a kernel request (401/403).

The API answers 403 both for a slug that does not exist and for a notebook the caller may not see, so the
message must name the kernel as resolved and the account the request was made as, and must not read as a
benchmarks-only problem.
"""

import sys
import unittest
from unittest.mock import MagicMock, patch

from requests.exceptions import HTTPError

sys.path.insert(0, "../..")

from kaggle.api.kaggle_api_extended import KaggleApi


def _denied(status=403):
    response = MagicMock(status_code=status)
    return HTTPError(f"{status} Client Error", response=response)


def _client_raising(method_name, status=403):
    kaggle = MagicMock()
    getattr(kaggle.kernels.kernels_api_client, method_name).side_effect = _denied(status)
    cm = MagicMock()
    cm.__enter__ = MagicMock(return_value=kaggle)
    cm.__exit__ = MagicMock(return_value=False)
    return cm


class TestKernelAccessDenied(unittest.TestCase):

    def setUp(self):
        self.api = KaggleApi.__new__(KaggleApi)
        self.api.config_values = {"username": "alice"}

    def assert_helpful(self, message, kernel_ref, account="'alice'"):
        self.assertIn(f"kernel '{kernel_ref}'", message)
        self.assertIn("Permission 'kernels.get' was denied", message)
        self.assertIn("no notebook has this slug", message)
        self.assertIn("kaggle.com/code/OWNER/KERNEL-SLUG", message)
        self.assertIn(account, message)

    @patch.object(KaggleApi, "build_kaggle_client")
    def test_status(self, mock_client):
        mock_client.return_value = _client_raising("get_kernel_session_status")
        with self.assertRaises(ValueError) as ctx:
            self.api.kernels_status("bob/my-notebook")
        self.assert_helpful(str(ctx.exception), "bob/my-notebook")

    @patch.object(KaggleApi, "build_kaggle_client")
    def test_status_401(self, mock_client):
        mock_client.return_value = _client_raising("get_kernel_session_status", status=401)
        with self.assertRaises(ValueError) as ctx:
            self.api.kernels_status("bob/my-notebook")
        self.assert_helpful(str(ctx.exception), "bob/my-notebook")

    @patch.object(KaggleApi, "build_kaggle_client")
    def test_output(self, mock_client):
        mock_client.return_value = _client_raising("list_kernel_session_output")
        with self.assertRaises(ValueError) as ctx:
            self.api.kernels_output("bob/my-notebook", path=".", quiet=True)
        self.assert_helpful(str(ctx.exception), "bob/my-notebook")

    @patch.object(KaggleApi, "build_kaggle_client")
    def test_logs(self, mock_client):
        mock_client.return_value = _client_raising("list_kernel_session_output")
        with self.assertRaises(ValueError) as ctx:
            self.api.kernels_logs("bob/my-notebook")
        self.assert_helpful(str(ctx.exception), "bob/my-notebook")

    @patch.object(KaggleApi, "build_kaggle_client")
    def test_bare_slug_names_the_owner_it_resolved_to(self, mock_client):
        mock_client.return_value = _client_raising("get_kernel_session_status")
        with patch.object(KaggleApi, "get_config_value", return_value="alice"):
            with self.assertRaises(ValueError) as ctx:
                self.api.kernels_status("my-notebook")
        self.assert_helpful(str(ctx.exception), "alice/my-notebook")

    @patch.object(KaggleApi, "build_kaggle_client")
    def test_without_a_configured_username(self, mock_client):
        self.api.config_values = {}
        mock_client.return_value = _client_raising("get_kernel_session_status")
        with self.assertRaises(ValueError) as ctx:
            self.api.kernels_status("bob/my-notebook")
        self.assert_helpful(str(ctx.exception), "bob/my-notebook", account="the account in your credentials")

    @patch.object(KaggleApi, "build_kaggle_client")
    def test_bare_slug_without_a_configured_username_has_no_leading_slash(self, mock_client):
        self.api.config_values = {}
        mock_client.return_value = _client_raising("get_kernel_session_status")
        with patch.object(KaggleApi, "get_config_value", return_value=None):
            with self.assertRaises(ValueError) as ctx:
                self.api.kernels_status("my-notebook")
        message = str(ctx.exception)
        self.assertNotIn("'/my-notebook'", message)
        self.assert_helpful(message, "my-notebook", account="the account in your credentials")

    @patch.object(KaggleApi, "build_kaggle_client")
    def test_versioned_reference_keeps_the_version(self, mock_client):
        mock_client.return_value = _client_raising("list_kernel_session_output")
        with self.assertRaises(ValueError) as ctx:
            self.api.kernels_output("bob/my-notebook/3", path=".", quiet=True)
        self.assert_helpful(str(ctx.exception), "bob/my-notebook/3")

    @patch.object(KaggleApi, "build_kaggle_client")
    def test_other_http_errors_are_not_rewritten(self, mock_client):
        mock_client.return_value = _client_raising("get_kernel_session_status", status=500)
        with self.assertRaises(HTTPError):
            self.api.kernels_status("bob/my-notebook")

    @patch.object(KaggleApi, "build_kaggle_client")
    def test_logs_stream(self, mock_client):
        failed = MagicMock(status_code=403)
        failed.raise_for_status.side_effect = HTTPError("403 Client Error", response=failed)
        http_session = MagicMock()
        http_session.headers = {"User-Agent": "test"}
        http_session.auth = None
        http_session.get.return_value = failed
        kaggle = MagicMock()
        kaggle._http_client._session = http_session
        kaggle._http_client._endpoint = "http://localhost"
        kaggle._http_client._env = "LOCAL"
        cm = MagicMock()
        cm.__enter__ = MagicMock(return_value=kaggle)
        cm.__exit__ = MagicMock(return_value=False)
        mock_client.return_value = cm
        with self.assertRaises(ValueError) as ctx:
            list(self.api.kernels_logs_stream("bob/my-notebook"))
        message = str(ctx.exception)
        self.assertIn("Cannot stream logs for kernel 'bob/my-notebook'", message)
        self.assert_helpful(message, "bob/my-notebook")


if __name__ == "__main__":
    unittest.main()
