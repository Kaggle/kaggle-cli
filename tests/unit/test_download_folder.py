import io
import zipfile
from types import SimpleNamespace

import pytest
import requests
from kagglesdk.datasets.databundles.types.databundle_api_types import ApiDirectoryContent


def _page(files=(), directories=(), token=""):
    return ApiDirectoryContent.from_dict(
        {
            "files": [{"relativeUrl": path} for path in files],
            "directories": [{"relativeUrl": path} for path in directories],
            "nextPageToken": token,
        }
    )


def _response(name, data):
    response = requests.Response()
    response.url = f"https://storage.example.com/{name}?signature=example"
    response.request = requests.Request("GET", response.url).prepare()
    response.raw = io.BytesIO(data)
    response.headers["Content-Length"] = str(len(data))
    response.headers["Last-Modified"] = "Wed, 01 Jan 2025 00:00:00 GMT"
    return response


@pytest.fixture
def datasets(api):
    return api.build_kaggle_client.return_value.__enter__.return_value.datasets.dataset_api_client


@pytest.fixture
def competitions(api):
    return api.build_kaggle_client.return_value.__enter__.return_value.competitions.competition_api_client


def test_dataset_folder_preserves_version_and_nested_paths(parser, datasets, tmp_path, capsys):
    datasets.get_dataset_metadata.return_value = SimpleNamespace(
        error_message="", info=SimpleNamespace(licenses=[SimpleNamespace(name="CC0")]), download_notice="Terms apply"
    )
    datasets.list_tree_dataset_files.side_effect = [
        _page(["train/a.csv"], token="second"),
        _page(token="third"),
        _page(directories=["train/nested"]),
        _page(["train/nested/a.csv"]),
    ]
    datasets.download_dataset.side_effect = [_response("a.csv", b"first"), _response("a.csv", b"second")]

    command, args = parser.dispatch(["datasets", "download", "owner/data/7", "-f", "train/", "-p", str(tmp_path)])
    command(**args)

    datasets.list_dataset_files.assert_not_called()
    pages = [call.args[0] for call in datasets.list_tree_dataset_files.call_args_list]
    downloads = [call.args[0] for call in datasets.download_dataset.call_args_list]
    assert [page.path for page in pages] == ["train", "train", "train", "train/nested"]
    assert [page.page_token for page in pages] == ["", "second", "third", ""]
    assert [req.file_name for req in downloads] == ["train/a.csv", "train/nested/a.csv"]
    assert all(req.dataset_version_number == 7 for req in pages + downloads)
    assert (tmp_path / "train/a.csv").read_bytes() == b"first"
    assert (tmp_path / "train/nested/a.csv").read_bytes() == b"second"
    datasets.get_dataset_metadata.assert_called_once()
    output = capsys.readouterr().out
    assert output.count("License(s): CC0") == output.count("Notice: Terms apply") == 1


def test_competition_subfolder_unzips_only_server_wrappers(parser, competitions, tmp_path):
    competitions.list_data_tree_files.side_effect = [
        _page(["train/id/a.csv"], token="more"),
        _page(["train/id/raw.zip"]),
    ]
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("train/id/a.csv", b"contents")
    competitions.download_data_file.side_effect = [
        _response("a.csv.zip", archive.getvalue()),
        _response("raw.zip", archive.getvalue()),
    ]

    command, args = parser.dispatch(
        ["competitions", "download", "example", "--file", "train/id/", "-p", str(tmp_path), "--unzip"]
    )
    command(**args)

    competitions.list_data_files.assert_not_called()
    pages = [call.args[0] for call in competitions.list_data_tree_files.call_args_list]
    assert [page.page_token for page in pages] == ["", "more"]
    assert all(page.path == "train/id" and page.competition_name == "example" for page in pages)
    downloads = [call.args[0] for call in competitions.download_data_file.call_args_list]
    assert [req.file_name for req in downloads] == ["train/id/a.csv", "train/id/raw.zip"]
    competitions.download_data_files.assert_not_called()
    assert (tmp_path / "train/id/a.csv").read_bytes() == b"contents"
    assert not (tmp_path / "train/id/a.csv.zip").exists()
    assert (tmp_path / "train/id/raw.zip").read_bytes() == archive.getvalue()


def test_missing_folder_never_requests_an_archive(api, competitions, tmp_path):
    competitions.list_data_tree_files.return_value = _page()
    with pytest.raises(ValueError, match="No files found.*train/"):
        api.competition_download_file("example", "train/", path=str(tmp_path))
    competitions.download_data_file.assert_not_called()
    competitions.download_data_files.assert_not_called()


def test_listing_failure_preserves_completed_files(api, datasets, tmp_path):
    datasets.list_tree_dataset_files.side_effect = [
        _page(["train/a.csv"], token="more"),
        requests.Timeout("Cannot list files"),
    ]
    datasets.download_dataset.return_value = _response("a.csv", b"first")
    with pytest.raises(requests.Timeout, match="Cannot list files"):
        api.dataset_download_file("owner/data", "train/", path=str(tmp_path))
    assert (tmp_path / "train/a.csv").read_bytes() == b"first"


def test_repeated_page_token_stops_listing(api, datasets, tmp_path):
    page = _page(token="again")
    datasets.list_tree_dataset_files.side_effect = [page, page]
    with pytest.raises(ValueError, match="repeated page token"):
        api.dataset_download_file("owner/data", "train/", path=str(tmp_path))
    datasets.download_dataset.assert_not_called()


@pytest.mark.parametrize("folder", ["/", "../", "train/./", "train/../", "C:/train/", "train\x00/"])
def test_invalid_folder_fails_before_listing(api, datasets, tmp_path, folder):
    with pytest.raises(ValueError, match="Invalid folder"):
        api.dataset_download_file("owner/data", folder, path=str(tmp_path))
    datasets.list_dataset_files.assert_not_called()
    datasets.list_tree_dataset_files.assert_not_called()
    datasets.download_dataset.assert_not_called()


@pytest.mark.parametrize("path", ["train/../test/a.csv", "training/a.csv", "train/..\\test.csv", "/train/a.csv"])
def test_rejects_paths_outside_selected_folder(api, datasets, tmp_path, path):
    datasets.list_tree_dataset_files.return_value = _page([path])
    with pytest.raises(ValueError, match="Invalid path"):
        api.dataset_download_file("owner/data", "train/", path=str(tmp_path))
    datasets.download_dataset.assert_not_called()


def test_rejects_directory_cycle(api, competitions, tmp_path):
    competitions.list_data_tree_files.side_effect = [_page(directories=["train"])]
    with pytest.raises(ValueError, match="Invalid path"):
        api.competition_download_file("example", "train/", path=str(tmp_path))
    competitions.list_data_tree_files.assert_called_once()
    competitions.download_data_file.assert_not_called()


def test_duplicate_on_later_page_is_not_downloaded_twice(api, datasets, tmp_path):
    datasets.list_tree_dataset_files.side_effect = [_page(["train/a.csv"], token="more"), _page(["train/a.csv"])]
    datasets.download_dataset.return_value = _response("a.csv", b"first")
    with pytest.raises(ValueError, match="Duplicate path"):
        api.dataset_download_file("owner/data", "train/", path=str(tmp_path), force=True)
    datasets.download_dataset.assert_called_once()


def test_plain_file_skips_listing(api, datasets, tmp_path):
    datasets.download_dataset.return_value = _response("a.csv", b"only")
    assert api.dataset_download_file("owner/data", "train/a.csv", path=str(tmp_path))
    datasets.list_dataset_files.assert_not_called()
    datasets.list_tree_dataset_files.assert_not_called()
    assert (tmp_path / "train/a.csv").read_bytes() == b"only"


def test_missing_download_url_closes_stream_without_writing(api, datasets, tmp_path):
    datasets.list_tree_dataset_files.return_value = _page(["train/a.csv"])
    response = _response("a.csv", b"data")
    response.request.url = None
    datasets.download_dataset.return_value = response
    with pytest.raises(ValueError, match="invalid file name"):
        api.dataset_download_file("owner/data", "train/", path=str(tmp_path))
    assert response.raw.closed
    assert not list(tmp_path.iterdir())


def test_folder_checks_each_local_file_and_honors_force(api, datasets, tmp_path):
    datasets.list_tree_dataset_files.return_value = _page(["train/a.csv", "train/b.csv"])
    datasets.download_dataset.side_effect = lambda req: _response(req.file_name, b"remote")
    folder = tmp_path / "train"
    folder.mkdir()
    (folder / "b.csv").write_bytes(b"local data")
    assert api.dataset_download_file("owner/data", "train/", path=str(tmp_path))
    assert (folder / "a.csv").read_bytes() == b"remote"
    assert (folder / "b.csv").read_bytes() == b"local data"
    assert not api.dataset_download_file("owner/data", "train/", path=str(tmp_path))
    assert api.dataset_download_file("owner/data", "train/", path=str(tmp_path), force=True)
    assert (folder / "b.csv").read_bytes() == b"remote"


@pytest.mark.parametrize("unzip", [False, True])
def test_server_wrapper_cannot_overwrite_another_file_in_the_folder(api, datasets, tmp_path, unzip):
    datasets.list_tree_dataset_files.return_value = _page(["train/a.csv.zip", "train/a.csv"])
    wrapper = io.BytesIO()
    with zipfile.ZipFile(wrapper, "w") as z:
        z.writestr("a.csv", b"wrapped")
    datasets.download_dataset.side_effect = [
        _response("a.csv.zip", b"original archive"),
        _response("a.csv.zip", wrapper.getvalue()),
    ]
    with pytest.raises(ValueError, match="same local path"):
        api.dataset_download_file("owner/data", "train/", path=str(tmp_path), force=True, unzip=unzip)
    assert (tmp_path / "train/a.csv.zip").read_bytes() == b"original archive"
