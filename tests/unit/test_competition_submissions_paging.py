# coding=utf-8
import csv
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from unittest.mock import MagicMock, patch

from kagglesdk.competitions.types.competition_api_service import ApiListSubmissionsResponse, ApiSubmission
from kagglesdk.competitions.types.submission_status import SubmissionStatus

from kaggle.api.kaggle_api_extended import KaggleApi

TOKEN = "next-page-token"
TOKEN_LINE = "Next Page Token = " + TOKEN


def _submission(ref):
    submission = ApiSubmission()
    submission.ref = ref
    submission.file_name = "submission.csv"
    submission.date = datetime(2026, 12, 16, 12, 0, 0)
    submission.description = "run {}".format(ref)
    submission.status = SubmissionStatus.COMPLETE
    submission.public_score = "0.97128"
    submission.private_score = "0.97103"
    return submission


class _SubmissionsTestCase(unittest.TestCase):
    """Shared setup for competition_submissions and its CLI wrapper."""

    def setUp(self):
        self.api = KaggleApi.__new__(KaggleApi)
        self.api.config_values = {}

    def _patch_client(self, mock_client, next_page_token=TOKEN):
        response = ApiListSubmissionsResponse()
        response.submissions = [_submission(ref) for ref in (3, 2, 1)]
        response.next_page_token = next_page_token
        mock_kaggle = MagicMock()
        mock_kaggle.competitions.competition_api_client.list_submissions.return_value = response
        mock_client.return_value.__enter__ = MagicMock(return_value=mock_kaggle)
        mock_client.return_value.__exit__ = MagicMock(return_value=False)
        return mock_kaggle

    def _run_cli(self, **kwargs):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            self.api.competition_submissions_cli("my-comp", **kwargs)
        return stdout.getvalue(), stderr.getvalue()


class TestSubmissionsNextPageToken(_SubmissionsTestCase):

    @patch.object(KaggleApi, "build_kaggle_client")
    def test_table_prints_token_on_stdout_before_rows(self, mock_client):
        self._patch_client(mock_client)

        stdout, stderr = self._run_cli()

        lines = stdout.splitlines()
        self.assertEqual(lines[0], TOKEN_LINE)
        self.assertTrue(lines[1].lstrip().startswith("ref"))
        self.assertEqual(stderr, "")

    @patch.object(KaggleApi, "build_kaggle_client")
    def test_projected_table_prints_token_on_stdout(self, mock_client):
        self._patch_client(mock_client)

        stdout, stderr = self._run_cli(output_format="table(ref,status)")

        self.assertEqual(stdout.splitlines()[0], TOKEN_LINE)
        self.assertEqual(stderr, "")

    @patch.object(KaggleApi, "build_kaggle_client")
    def test_csv_flag_keeps_stdout_parseable(self, mock_client):
        self._patch_client(mock_client)

        stdout, stderr = self._run_cli(csv_display=True)

        rows = list(csv.reader(io.StringIO(stdout)))
        self.assertEqual(rows[0], self.api.submission_fields)
        self.assertEqual([row[0] for row in rows[1:]], ["3", "2", "1"])
        self.assertEqual(stderr.strip(), TOKEN_LINE)

    @patch.object(KaggleApi, "build_kaggle_client")
    def test_csv_format_keeps_stdout_parseable(self, mock_client):
        self._patch_client(mock_client)

        stdout, stderr = self._run_cli(output_format="csv")

        rows = list(csv.reader(io.StringIO(stdout)))
        self.assertEqual(rows[0], self.api.submission_fields)
        self.assertEqual(len(rows), 4)
        self.assertEqual(stderr.strip(), TOKEN_LINE)

    @patch.object(KaggleApi, "build_kaggle_client")
    def test_json_format_keeps_stdout_parseable(self, mock_client):
        self._patch_client(mock_client)

        stdout, stderr = self._run_cli(output_format="json")

        self.assertEqual([item["ref"] for item in json.loads(stdout)], [3, 2, 1])
        self.assertEqual(stderr.strip(), TOKEN_LINE)

    @patch.object(KaggleApi, "build_kaggle_client")
    def test_projected_json_keeps_stdout_parseable(self, mock_client):
        self._patch_client(mock_client)

        stdout, stderr = self._run_cli(output_format="json(ref,status)")

        self.assertEqual(set(json.loads(stdout)[0]), {"ref", "status"})
        self.assertEqual(stderr.strip(), TOKEN_LINE)

    @patch.object(KaggleApi, "build_kaggle_client")
    def test_last_page_prints_no_token_in_any_format(self, mock_client):
        self._patch_client(mock_client, next_page_token="")

        for kwargs in ({}, {"csv_display": True}, {"output_format": "json"}):
            with self.subTest(**kwargs):
                stdout, stderr = self._run_cli(**kwargs)

                self.assertNotIn("Next Page Token", stdout)
                self.assertEqual(stderr, "")

    @patch.object(KaggleApi, "build_kaggle_client")
    def test_page_token_and_size_are_sent(self, mock_client):
        mock_kaggle = self._patch_client(mock_client)

        self._run_cli(page_token="a-token", page_size=5)

        request = mock_kaggle.competitions.competition_api_client.list_submissions.call_args[0][0]
        self.assertEqual(request.competition_name, "my-comp")
        self.assertEqual(request.page_token, "a-token")
        self.assertEqual(request.page_size, 5)


class TestCompetitionSubmissionsUnchanged(_SubmissionsTestCase):

    @patch.object(KaggleApi, "build_kaggle_client")
    def test_returns_only_the_submissions_and_prints_nothing(self, mock_client):
        self._patch_client(mock_client)

        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            result = self.api.competition_submissions("my-comp")

        self.assertEqual([submission.ref for submission in result], [3, 2, 1])
        self.assertEqual(stdout.getvalue(), "")
        self.assertEqual(stderr.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
