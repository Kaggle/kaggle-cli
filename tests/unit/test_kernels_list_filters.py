# coding=utf-8
import io
import re
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock, patch

from kagglesdk.kernels.types.kernels_api_service import ApiListKernelsResponse

from kaggle.api.kaggle_api_extended import KaggleApi
from kaggle.cli import Help

# (argument, accepted values, help text)
FILTERS = [
    ("language", KaggleApi.valid_list_languages, Help.param_kernel_language),
    ("kernel_type", KaggleApi.valid_list_kernel_types, Help.param_kernel_type),
    ("output_type", KaggleApi.valid_list_output_types, Help.param_kernel_output_type),
]


@patch.object(KaggleApi, "build_kaggle_client")
class TestKernelsListFilters(unittest.TestCase):
    """The server only matches these names in this exact case when there is a search term."""

    def setUp(self):
        self.api = KaggleApi.__new__(KaggleApi)
        self.api.config_values = {}

    def _patch_client(self, mock_client):
        mock_kaggle = MagicMock()
        mock_kaggle.kernels.kernels_api_client.list_kernels.return_value = ApiListKernelsResponse()
        mock_client.return_value.__enter__ = MagicMock(return_value=mock_kaggle)
        mock_client.return_value.__exit__ = MagicMock(return_value=False)
        return mock_kaggle.kernels.kernels_api_client.list_kernels

    def test_filters_are_sent_under_the_server_names(self, mock_client):
        list_kernels = self._patch_client(mock_client)
        expected = {
            "language": {"python": "Python", "r": "R", "sqlite": "SQLite", "julia": "Julia"},
            "kernel_type": {"script": "Script", "notebook": "Notebook"},
            "output_type": {"visualization": "Visualization", "data": "Data"},
        }
        for argument, names in expected.items():
            for value, name in names.items():
                for search in ("titanic", None):
                    with self.subTest(argument=argument, value=value, search=search):
                        self.api.kernels_list(search=search, **{argument: value})
                        self.assertEqual(getattr(list_kernels.call_args.args[0], argument), name)

    def test_all_stays_lowercase(self, mock_client):
        list_kernels = self._patch_client(mock_client)
        for value in ("all", None):
            with self.subTest(value=value):
                self.api.kernels_list(search="titanic", language=value, kernel_type=value, output_type=value)
                request = list_kernels.call_args.args[0]
                self.assertEqual((request.language, request.kernel_type, request.output_type), ("all", "all", "all"))

    def test_cli_sends_the_server_names(self, mock_client):
        list_kernels = self._patch_client(mock_client)
        with redirect_stdout(io.StringIO()):
            self.api.kernels_list_cli(search="titanic", language="r", kernel_type="notebook", output_type="data")
        request = list_kernels.call_args.args[0]
        self.assertEqual(request.search, "titanic")
        self.assertEqual((request.language, request.kernel_type, request.output_type), ("R", "Notebook", "Data"))


class TestKernelsListFilterValues(unittest.TestCase):

    def test_every_accepted_value_has_a_server_name(self):
        for argument, values, _ in FILTERS:
            for value in values:
                if value != "all":
                    with self.subTest(argument=argument, value=value):
                        self.assertIn(value, KaggleApi._KERNELS_LIST_FILTER_NAMES)

    def test_help_lists_the_accepted_values(self):
        for argument, values, help_text in FILTERS:
            with self.subTest(argument=argument):
                self.assertEqual(set(re.findall(r"'(\w+)'", help_text)), set(values))


if __name__ == "__main__":
    unittest.main()
