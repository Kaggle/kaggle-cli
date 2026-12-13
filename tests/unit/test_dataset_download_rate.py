"""Tests for the opt-in dataset download speed cap."""

import sys
from unittest.mock import MagicMock

import pytest

from kaggle import cli
from kaggle.api import kaggle_api_extended
from kaggle.api.kaggle_api_extended import KaggleApi


@pytest.mark.parametrize("text,expected", [("17", 17), ("350K", 350 * 1024), ("4m", 4 * 1024**2), ("2G", 2 * 1024**3)])
def test_download_rate_parser(parser, text, expected):
    _, kwargs = parser.dispatch(["datasets", "download", "owner/data", "--max-download-rate", text])
    assert kwargs["max_download_rate"] == expected


@pytest.mark.parametrize("value", ["0", "-1", "0K", "12kb", "1.5M", "unlimited"])
def test_invalid_download_rate_is_reported_before_authentication(parser, capsys, value):
    with pytest.raises(SystemExit) as exc:
        parser.dispatch(["datasets", "download", "owner/data", "--max-download-rate", value])
    assert exc.value.code == 2
    assert "expected a positive integer in bytes/s" in capsys.readouterr().err


@pytest.mark.parametrize("file_args, filename", [([], "data.zip"), (["-f", "train.csv"], "train.csv")])
@pytest.mark.parametrize(
    "rate_args,expected_chunk,sleeps", [([], 1048576, []), (["--max-download-rate", "16"], 4, [0.25, 0.125])]
)
def test_download_cli_streams_at_requested_rate(
    monkeypatch, tmp_path, file_args, filename, rate_args, expected_chunk, sleeps
):
    """Exercise the real CLI dispatch and writer with a stubbed Kaggle backend."""
    api = KaggleApi()
    monkeypatch.setattr(api, "_authenticated", True)
    monkeypatch.setattr(cli, "api", api)
    sdk = MagicMock()
    monkeypatch.setattr(api, "build_kaggle_client", lambda: sdk)
    dataset = sdk.__enter__.return_value.datasets.dataset_api_client
    dataset.get_dataset_metadata.return_value.error_message = None
    dataset.get_dataset_metadata.return_value.info = None
    response = dataset.download_dataset.return_value
    response.headers = {"Content-Length": "6"}
    response.url = response.request.url = f"https://example.test/{filename}"
    payload = b"abcdef"
    response.iter_content.side_effect = lambda n: (payload[i : i + n] for i in range(0, len(payload), n))

    clock = MagicMock()
    clock.monotonic.return_value = 1.0
    clock.mktime.side_effect = kaggle_api_extended.time.mktime
    monkeypatch.setattr(kaggle_api_extended, "time", clock)
    monkeypatch.setattr(
        sys,
        "argv",
        ["kaggle", "datasets", "download", "owner/data", "-p", str(tmp_path), "-o", "-q", *file_args, *rate_args],
    )

    cli.main()

    assert (tmp_path / filename).read_bytes() == payload
    response.iter_content.assert_called_once_with(expected_chunk)
    assert [call.args[0] for call in clock.sleep.call_args_list] == sleeps
    if not rate_args:
        clock.monotonic.assert_not_called()


def test_slow_read_does_not_trigger_sleep_or_credit_next_chunk(monkeypatch, tmp_path):
    now = 0.0
    sleeps = []

    def sleep(delay):
        nonlocal now
        sleeps.append(delay)
        now += delay

    def stream(chunk_size):
        nonlocal now
        assert chunk_size == 4
        now += 1.0  # The first read already took longer than its 0.25 s budget.
        yield b"1234"
        yield b"5678"

    response = MagicMock()
    response.headers = {"Content-Length": "8"}
    response.iter_content.side_effect = stream
    clock = MagicMock()
    clock.monotonic.side_effect = lambda: now
    clock.sleep.side_effect = sleep
    clock.mktime.side_effect = kaggle_api_extended.time.mktime
    monkeypatch.setattr(kaggle_api_extended, "time", clock)

    output = tmp_path / "download"
    KaggleApi().download_file(response, str(output), None, max_download_rate=16)

    assert output.read_bytes() == b"12345678"
    assert sleeps == [0.25]
