#!/usr/bin/python
#
# Copyright 2024 Kaggle Inc
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# coding=utf-8
from __future__ import print_function

import csv
import hashlib
from datetime import datetime, timezone
from enum import Enum
import io
import contextlib
from contextlib import redirect_stdout

import json  # Needed by mypy.
import logging
import math
import ntpath
import os
from pathlib import Path

import re  # Needed by mypy.
import shutil
import stat
import struct
import sys
import tarfile
import tempfile
import time
import urllib.parse
import zipfile
from dateutil.relativedelta import relativedelta
from os.path import expanduser
from random import random

import bleach
import dotenv
import mimetypes
import requests
import urllib3.exceptions as urllib3_exceptions
from requests import RequestException

from kaggle.models.kaggle_models_extended import ResumableUploadResult, File

from requests.adapters import HTTPAdapter
from slugify import slugify
from tqdm import tqdm
from urllib3.util.retry import Retry
from google.protobuf import field_mask_pb2
from packaging.version import parse

import kaggle
from kagglesdk import get_access_token_from_env, KaggleClient, KaggleCredentials, KaggleEnv, KaggleOAuth  # type: ignore[attr-defined]
from kagglesdk.admin.types.inbox_file_service import CreateInboxFileRequest
from kagglesdk.blobs.types.blob_api_service import ApiStartBlobUploadRequest, ApiStartBlobUploadResponse, ApiBlobType
from kagglesdk.benchmarks.types.benchmark_enums import BenchmarkTaskRunState, BenchmarkTaskVersionCreationState
from kagglesdk.benchmarks.types.benchmark_tasks_api_service import (
    ApiCreateBenchmarkTaskRequest,
    ApiListBenchmarkTasksRequest,
    ApiGetBenchmarkTaskRequest,
    ApiGetBenchmarkTaskRunLogsRequest,
    ApiListBenchmarkTaskRunsRequest,
    ApiBenchmarkTaskSlug,
    ApiBatchScheduleBenchmarkTaskRunsRequest,
    ApiDownloadBenchmarkTaskRunOutputRequest,
    ApiDownloadBenchmarkTaskTrajectoriesRequest,
    ApiPublishBenchmarkTaskRequest,
)
from kagglesdk.benchmarks.types.benchmark_types import BenchmarkTaskOptions
from kagglesdk.benchmarks.types.benchmarks_api_service import (
    ApiListBenchmarkModelsRequest,
    ApiGetBenchmarkLeaderboardRequest,
    ApiBenchmarkLeaderboard,
)
from kagglesdk.competitions.types.competition_api_service import (
    ApiListCompetitionsRequest,
    ApiCreateCodeSubmissionRequest,
    ApiCreateSubmissionResponse,
    ApiStartSubmissionUploadRequest,
    ApiCreateSubmissionRequest,
    ApiGetSubmissionRequest,
    ApiSubmission,
    ApiListSubmissionsRequest,
    ApiListSubmissionsResponse,
    ApiGetSubmissionLimitsRequest,
    ApiSubmissionLimits,
    ApiListTeamPublicSubmissionsRequest,
    ApiListDataFilesResponse,
    ApiListDataFilesRequest,
    ApiListDataTreeFilesRequest,
    ApiDownloadDataFileRequest,
    ApiDownloadDataFilesRequest,
    ApiDownloadLeaderboardRequest,
    ApiDownloadSubmissionRequest,
    ApiLeaderboardSubmission,
    ApiGetLeaderboardRequest,
    ApiDataFile,
    ApiCreateCodeSubmissionResponse,
    ApiListCompetitionsResponse,
    ApiListSubmissionEpisodesRequest,
    ApiListSubmissionEpisodesResponse,
    ApiGetEpisodeReplayRequest,
    ApiGetEpisodeAgentLogsRequest,
    ApiListCompetitionPagesRequest,
    ApiListCompetitionPagesResponse,
    ApiCreateCompetitionPageRequest,
    ApiDeleteCompetitionPageRequest,
    ApiUpdateCompetitionPageRequest,
    ApiGetCompetitionSettingsRequest,
    ApiListCompetitionHostsRequest,
    ApiAddCompetitionHostRequest,
    ApiUpdateCompetitionSettingsRequest,
    ApiCreateCompetitionDataRequest,
    ApiCreateCompetitionDataResponse,
    ApiCreateCompetitionSolutionRequest,
    ApiGetCompetitionSolutionStatusRequest,
    ApiCompetitionSolutionStatus,
    ApiCompetitionDataFile,
    ApiCompetitionPage,
    ApiCreateCompetitionRequest,
    ApiCreateCompetitionResponse,
    ApiLaunchCompetitionRequest,
    ApiListCompetitionTopicsRequest,
    ApiListCompetitionTopicsResponse,
    ApiListTopicMessagesRequest,
    ApiListTopicMessagesResponse,
)
from kagglesdk.discussions.types.discussions_api_service import (
    ApiDiscussionComment,
    ApiDiscussionForum,
    ApiDiscussionTopic,
    ApiGetTopicRequest,
    ApiGetTopicResponse,
    ApiListBenchmarkTopicsRequest,
    ApiListCommentsRequest,
    ApiListCommentsResponse,
    ApiListDatasetTopicsRequest,
    ApiListKernelTopicsRequest,
    ApiListForumsRequest,
    ApiListForumsResponse,
    ApiListModelTopicsRequest,
    ApiListTopicsRequest,
    ApiListTopicsResponse,
)
from kagglesdk.discussions.types.discussions_enums import (
    CommentListSortBy,
    TopicListCategory,
    TopicListGroup,
    TopicListSortBy,
)
from kagglesdk.competitions.types.competition_enums import (
    CompetitionListTab,
    CompetitionDatabundleType,
    CompetitionPrivacy,
    HostSegment,
    CompetitionSortBy,
    SubmissionGroup,
    SubmissionSortBy,
)
from kagglesdk.competitions.types.submission_status import SubmissionStatus

from kagglesdk.competitions.types.competition import PubliclyCloneable, Reward, RewardTypeId
from kagglesdk.competitions.types.host_service import CompetitionSettings

from kagglesdk.common.types.cropped_image_upload import CroppedImageUpload, CroppedImageRectangle

from kagglesdk.datasets.databundles.types.databundle_api_types import ApiDirectoryContent
from kagglesdk.datasets.types.dataset_api_service import (
    ApiListDatasetsRequest,
    ApiListDatasetsResponse,
    ApiListDatasetFilesRequest,
    ApiListTreeDatasetFilesRequest,
    ApiGetDatasetRequest,
    ApiGetDatasetStatusRequest,
    ApiDownloadDatasetRequest,
    ApiCreateDatasetRequest,
    ApiCreateDatasetVersionRequestBody,
    ApiCreateDatasetVersionByIdRequest,
    ApiCreateDatasetVersionRequest,
    ApiDatasetNewFile,
    ApiUpdateDatasetMetadataRequest,
    ApiGetDatasetMetadataRequest,
    ApiDatasetFile,
    ApiDataset,
    ApiCreateDatasetResponse,
    ApiDatasetColumn,
    ApiDeleteDatasetRequest,
)
from kagglesdk.datasets.types.dataset_enums import (
    DatasetSelectionGroup,
    DatasetSortBy,
    DatasetFileTypeGroup,
    DatasetLicenseGroup,
)
from kagglesdk.datasets.types.dataset_types import (
    DatasetSettings,
    SettingsLicense,
    DatasetCollaborator,
    DatasetSettingsFile,
)
from kagglesdk.users.types.users_enums import CollaboratorType
from kagglesdk.kaggle_object import KaggleObject
from kagglesdk.kernels.types.kernels_api_service import (
    ApiListKernelsRequest,
    ApiListKernelsResponse,
    ApiListKernelFilesRequest,
    ApiSaveKernelRequest,
    ApiGetKernelRequest,
    ApiListKernelSessionOutputRequest,
    ApiGetKernelSessionStatusRequest,
    ApiSaveKernelResponse,
    ApiKernelMetadata,
    ApiDeleteKernelRequest,
    ApiGetAcceleratorQuotaStatisticsRequest,
)
from kagglesdk.kernels.types.kernels_enums import KernelExecutionType, KernelsListSortType, KernelsListViewType
from kagglesdk.models.types.model_api_service import (
    ApiListModelsRequest,
    ApiCreateModelRequest,
    ApiGetModelRequest,
    ApiDeleteModelRequest,
    ApiUpdateModelRequest,
    ApiGetModelInstanceRequest,
    ApiCreateModelInstanceRequest,
    ApiCreateModelInstanceRequestBody,
    ApiListModelInstanceVersionFilesRequest,
    ApiUpdateModelInstanceRequest,
    ApiDeleteModelInstanceRequest,
    ApiCreateModelInstanceVersionRequest,
    ApiCreateModelInstanceVersionRequestBody,
    ApiDownloadModelInstanceVersionRequest,
    ApiDeleteModelInstanceVersionRequest,
    ApiModel,
    ApiCreateModelResponse,
    ApiDeleteModelResponse,
    ApiModelInstance,
    ApiListModelInstanceVersionFilesResponse,
    ApiListModelInstanceVersionsRequest,
    ApiListModelInstanceVersionsResponse,
    ApiListModelInstancesRequest,
    ApiListModelInstancesResponse,
)
from kagglesdk.models.types.model_enums import (
    ListModelsOrderBy,
    ModelInstanceType,
    ModelFramework,
    ModelProxyQuotaRefillPeriod,
)
from kagglesdk.models.types.model_proxy_api_service import (
    ApiCreateDefaultModelProxyTokenRequest,
    ApiGetModelProxyQuotasRequest,
)
from kagglesdk.models.types.model_types import Owner
from kagglesdk.search.types.search_api_service import (
    ApiListType,
    ListEntitiesDocument,
    ListEntitiesFilters,
    ListEntitiesRequest,
    ListEntitiesResponse,
)
from kagglesdk.search.types.search_enums import DocumentType, ListSearchContentOrderBy
from kagglesdk.security.types.oauth_service import IntrospectTokenRequest
from ..models.upload_file import UploadFile
import kagglesdk.kaggle_client
from enum import EnumMeta
from requests.exceptions import HTTPError
from requests.models import Response
from typing import (
    Any,
    Callable,
    IO,
    cast,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Tuple,
    Union,
    TypeVar,
    Iterable,
    ParamSpec,
    Protocol,
    runtime_checkable,
)

T = TypeVar("T")
P = ParamSpec("P")


@runtime_checkable
class HasPageSize(Protocol):
    page_size: int


@runtime_checkable
class HasPageToken(HasPageSize, Protocol):
    page_token: str


@runtime_checkable
class HasPage(HasPageToken, Protocol):
    page: int


BENCHMARKS_SYNTAX_REF = """\
# kaggle-benchmarks Task Syntax Reference

- Installation: `pip install kaggle-benchmarks`
- [Quick Start](https://github.com/Kaggle/kaggle-benchmarks/blob/ci/quick_start.md)
- [Cookbook](https://github.com/Kaggle/kaggle-benchmarks/blob/ci/cookbook.md)

## Decorator & Signature

```python
@kbench.task(name="task_name", description="...", version=1)
def my_task(llm, param1: str, param2: int) -> ReturnType:
    ...
```

- First param is always `llm` (model under test).
- Additional params passed via `.run()` or `.evaluate()`.
- `name` defaults to function name; `description` defaults to docstring.
- **Important:** The `name` is normalized to a URL-safe slug (e.g. `"My Task"` becomes `my-task`).
  This slug must match the task name used with `kaggle b t push <task-slug> -f <file>`.

## Return Type Annotations (controls leaderboard rendering)

| Annotation | Meaning |
|---|---|
| `None` / omitted | Pass/Fail — graded solely by assertions |
| `-> bool` | Binary pass/fail |
| `-> int` / `-> float` | Numerical score |
| `-> tuple[int, int]` | (passed, total) count |
| `-> tuple[float, float]` | (value, confidence_interval) |
| `-> dict` | Structured result dict |

## LLM Interaction

```python
response = llm.prompt("question")                            # returns str
obj = llm.prompt("question", schema=MyDataclass)             # structured output
response = llm.prompt("q", image=images.from_url(url))       # with image
response = llm.prompt("q", video=videos.from_url(yt_url))    # with video
response = llm.prompt("q", audio=audios.from_path(path))     # with audio
response = llm.prompt("q", tools=[my_func])                  # tool calling (needs api="genai")
llm.send(msg)        # adds message without triggering response
llm.respond()         # gets response continuing existing conversation
kbench.user.send(x)   # adds user message (text/image/etc.) to chat history
```

## Chat Context Management

```python
with kbench.chats.new("name"):     # isolated chat context
    response = llm.prompt("...")    # only this chat's history is sent
```

Use `kbench.chats.new()` in loops to avoid growing context.
For multi-agent: `contexts.enter(chat=agent_chat)`

## Accessing Models

```python
kbench.llm                              # default model placeholder
kbench.judge_llm                        # judge model
kbench.llms["google/gemini-2.5-flash"]  # specific model by name
```

## Assertions (always include `expectation=` for leaderboard display)

```python
kbench.assertions.assert_equal(expected, actual, expectation="...")
kbench.assertions.assert_true(value, expectation="...")
kbench.assertions.assert_false(value, expectation="...")
kbench.assertions.assert_in(member, container, expectation="...")
kbench.assertions.assert_not_in(member, container, expectation="...")
kbench.assertions.assert_contains_regex(pattern, text, expectation="...")
kbench.assertions.assert_not_contains_regex(pattern, text, expectation="...", flags=0)
kbench.assertions.assert_empty(container, expectation="...")
kbench.assertions.assert_not_empty(container, expectation="...")
kbench.assertions.assert_fail(expectation="...")  # unconditional fail
```

## Custom Assertions

```python
from kaggle_benchmarks.assertions import assertion_handler, AssertionResult

@assertion_handler()
def assert_is_positive(value: float, expectation: str) -> AssertionResult:
    return AssertionResult(passed=value > 0, expectation=expectation)
```

## Judge-Based Assessment

```python
report = kbench.assertions.assess_response_with_judge(
    criteria=("criterion 1", "criterion 2"),
    response_text=response,
    judge_llm=kbench.judge_llm,
    prompt_fn=optional_custom_fn,       # (criteria, response_text) -> str
    output_schema=OptionalDataclass,
)
for r in report.results:
    kbench.assertions.assert_true(r.passed, expectation=f"{r.criterion}: {r.reason}")
```

## Running Tasks

`.run()` or `.evaluate()` MUST be called to generate a run file.
Without invoking one of these, no `.run.json` is produced and nothing is recorded.

```python
# Single run:
run = my_task.run(llm=kbench.llm, param1="val1", param2=42)

# Dataset evaluation (runs task once per row in a DataFrame):
runs = my_task.evaluate(
    llm=[kbench.llm], evaluation_data=df,  # df columns map to task params
    n_jobs=2, timeout=120,
    stop_condition=lambda r: len(r) == df.shape[0],
    max_attempts=50, retry_delay=15, remove_run_files=True,
)
results_df = runs.as_dataframe()
```

## Multimodal Content Factories

```python
from kaggle_benchmarks.content_types import images, videos, audios
images.from_url(url) | images.from_path(p) | images.from_base64(b64, format="png")
videos.from_url(youtube_url)
audios.from_path(p) | audios.from_url(url) | audios.from_base64(b64, format="mp3")
```

## Token Usage Tracking

```python
with kbench.chats.new("chat") as chat:
    llm.prompt("...")
    chat.usage.input_tokens / .output_tokens / .input_tokens_cost_nanodollars
```
"""

BENCHMARKS_EXAMPLE_TASK = """\
# Syntax reference: kaggle_benchmarks_reference.md
import kaggle_benchmarks as kbench

@kbench.task(name="What is Kaggle?", description="Does the LLM know what Kaggle is?")
def what_is_kaggle(llm) -> None:
    response = llm.prompt("What is Kaggle?")
    kbench.assertions.assert_in("platform", response.lower())

what_is_kaggle.run(kbench.llm)
"""


class AuthMethod(Enum):
    LEGACY_API_KEY = 0
    ACCESS_TOKEN = 1
    OAUTH = 2

    def __str__(self):
        return self.name


class OutputFormat(Enum):
    CSV = "csv"
    TABLE = "table"
    JSON = "json"

    def __str__(self):
        return self.value


DEFAULT_IGNORE_PATTERNS = [
    ".git/",
    "*/.git/",
    ".cache/",
    ".huggingface/",
]

_RETIRED_ACCELERATORS = {
    "nvidiateslap100": "Sessions run on the default GPU (NvidiaTeslaT4) instead.",
    "tpuv38": "Sessions run on the default TPU (TpuV5E8) instead.",
    "tpu1vmv38": "Sessions run on the default TPU (TpuV5E8) instead.",
    "tpuv232": "Sessions run on CPU instead, with no accelerator at all.",
    "tpuv2256": "Sessions run on CPU instead, with no accelerator at all.",
}


def _warn_if_retired_accelerator(machine_shape: Optional[str]) -> None:
    """Warns that a retired accelerator will be substituted, without changing the request.

    The server decides what a session actually runs on and silently falls back for a retired shape, so this
    is advisory only: the push still goes through with the requested value.
    """
    shape = (machine_shape or "").strip()
    detail = _RETIRED_ACCELERATORS.get(shape.lower())
    if not detail:
        return
    msg1 = KaggleApi._warn(f"⚠ Warning: {shape!r} is retired.")
    msg2 = KaggleApi._warn_detail(f"  {detail}")
    print(f"{msg1}\n{msg2}", file=sys.stderr)


def _load_metadata_json(f: IO[str]) -> Any:
    """Parses a metadata file opened with encoding="utf-8-sig", which reads UTF-8 with or without a BOM.

    A file saved in another encoding (cp1252 on many Windows machines) can't be decoded, so say how to fix it.
    """
    try:
        return json.load(f)
    except UnicodeDecodeError as e:
        raise ValueError(f"{f.name} is not UTF-8 encoded, please re-save it as UTF-8") from e


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_within_directory(directory: str, target: str) -> bool:
    """True if `target` (already realpath'd) resolves inside `directory` (already realpath'd)."""
    try:
        return os.path.commonpath([directory, target]) == directory
    except ValueError:
        # commonpath raises when the paths don't share a root (e.g. different
        # drives on Windows) -- that's definitely not "within".
        return False


def safe_extract_tar(t: tarfile.TarFile, path: str) -> None:
    """Extracts a tar archive into `path`, refusing members that would escape it.

    tarfile.extractall() has never been traversal-safe by default: a crafted
    member name (e.g. "../../etc/cron.d/x") or a symlink member pointing
    outside the destination lets an archive write anywhere the extracting
    user can write. zipfile.extractall() has stripped ".." components and
    absolute prefixes since 2.7.4, but tarfile only gained the equivalent
    protection via the filter= argument added by PEP 706 (Python 3.12,
    backported to 3.11.4, 3.10.12, 3.9.17, 3.8.17). Detect support for it at
    runtime and use it when available; otherwise (Python 3.11.0-3.11.3, which
    this project's `requires-python = ">=3.11"` floor does not exclude) fall
    back to manually vetting every member before extracting, since passing
    filter= to extractall() on those interpreters raises TypeError.
    """
    if hasattr(tarfile, "data_filter"):
        t.extractall(path, filter="data")
        return

    base = os.path.realpath(path)
    safe_members = []
    for member in t.getmembers():
        member_path = os.path.realpath(os.path.join(base, member.name))
        if not _is_within_directory(base, member_path):
            raise ValueError(f"Refusing to extract '{member.name}': resolves outside destination '{path}'")
        if member.issym() or member.islnk():
            link_target = os.path.realpath(os.path.join(base, member.linkname))
            if not _is_within_directory(base, link_target):
                raise ValueError(
                    f"Refusing to extract '{member.name}': link target '{member.linkname}' "
                    f"resolves outside destination '{path}'"
                )
        safe_members.append(member)
    t.extractall(base, members=safe_members)


def _resolve_download_path(destination: str, file_name: str, url: str) -> str:
    """Builds the local path for a single file download under `destination`.

    The directory comes from the requested `file_name`, so a nested request keeps its
    layout instead of collapsing into `destination` and colliding with same-named files
    from other directories. The base name comes from the download URL, because large
    files are served compressed (a request for `foo.csv` arrives as `foo.csv.zip`) and
    only the URL records that.

    Only the relative part is normalized, so an interior `..` cannot survive into the
    result and leave a stray directory behind when the parent directories are created,
    while `destination` stays exactly as the caller passed it.

    Raises ValueError if the resolved path would land outside `destination`.
    """
    raw_base = url.split("?")[0].split("/")[-1]
    base_name = os.path.basename(urllib.parse.unquote(raw_base).replace("\\", "/"))
    if base_name in ("", ".", ".."):
        raise ValueError(f"Refusing to download '{file_name}': invalid file name in download URL")
    parts = [part for part in (file_name or "").replace("\\", "/").split("/") if part not in ("", ".")]
    outfile = os.path.join(destination, os.path.normpath(os.path.join(*parts[:-1], base_name)))
    if not _is_within_directory(os.path.realpath(destination), os.path.realpath(outfile)):
        raise ValueError(f"Refusing to download '{file_name}': resolves outside destination '{destination}'")
    return outfile


def _is_auto_compressed(outfile: str, file_name: str) -> bool:
    """True when the server wrapped the requested file in a zip archive of the same name.

    Large files are served compressed, so a request for `foo.csv` arrives as `foo.csv.zip`.
    Requiring the exact `<requested>.zip` name leaves a file that is genuinely a `.zip`
    inside the dataset alone, since its download is not renamed.
    """
    requested = os.path.basename((file_name or "").replace("\\", "/").rstrip("/"))
    return bool(requested) and os.path.basename(outfile) == requested + ".zip"


def _valid_download_component(name: str) -> bool:
    return name not in ("", ".", "..") and "\\" not in name and "\x00" not in name and not ntpath.splitdrive(name)[0]


def _iter_directory_children(
    directory: str, list_directory: Callable[[str, str], ApiDirectoryContent]
) -> Iterator[tuple[str, bool]]:
    """Yield (relative path, is directory) across all pages of a single directory."""
    page_token = ""
    seen_tokens: set[str] = set()
    while True:
        page = list_directory(directory, page_token)
        for file in page.files or []:
            yield file.relative_url, False
        for child in page.directories or []:
            yield child.relative_url.removesuffix("/"), True

        page_token = page.next_page_token
        if not page_token:
            return
        if page_token in seen_tokens:
            raise ValueError(f"Cannot list folder '{directory}/': repeated page token")
        seen_tokens.add(page_token)


def _iter_download_files(file_name: str, list_directory: Callable[[str, str], ApiDirectoryContent]) -> Iterator[str]:
    """Yield an exact file or walk only the requested subtree, one page at a time."""
    if not file_name.endswith(("/", "\\")):
        yield file_name
        return

    folder = file_name[:-1].replace("\\", "/")
    if not all(_valid_download_component(part) for part in folder.split("/")):
        raise ValueError(f"Invalid folder '{file_name}'. Use a relative folder path such as 'train/'.")

    pending = [folder]
    found = False
    while pending:
        directory = pending.pop()
        children: set[str] = set()
        for path, is_dir in _iter_directory_children(directory, list_directory):
            parent, _, name = path.rpartition("/")
            # Direct children cannot escape the selected folder or cycle back to an ancestor.
            if parent != directory or not _valid_download_component(name):
                raise ValueError(f"Invalid path '{path}' returned for folder '{directory}/'")
            local_name = os.path.normcase(name)
            if local_name in children:
                raise ValueError(f"Duplicate path '{path}' returned for folder '{directory}/'")
            children.add(local_name)
            if is_dir:
                pending.append(path)
            else:
                found = True
                yield path

    if not found:
        raise ValueError(f"No files found in folder '{file_name}'")


def should_ignore(rel_path: str, is_dir: bool, patterns: List[str]) -> bool:
    """Helper to check if a path should be ignored based on patterns."""
    import fnmatch

    rel_path = rel_path.replace(os.path.sep, "/")
    match_path = rel_path + "/" if is_dir and not rel_path.endswith("/") else rel_path

    for pattern in patterns:
        pattern = pattern.replace(os.path.sep, "/")
        if pattern.endswith("/"):
            if not is_dir:
                continue
        if fnmatch.fnmatch(match_path, pattern):
            return True
    return False


class DirectoryArchive(object):
    """Context manager for handling directory archives with filtering.

    This class provides a context manager for working with directory archives in
    various formats. It manages the lifecycle of the archive, including opening
    and closing resources as needed. It supports filtering files based on
    ignore patterns.
    """

    def __init__(self, fullpath, fmt, ignore_patterns=None):
        self._fullpath = fullpath
        self._format = fmt
        self._ignore_patterns = ignore_patterns or []
        self.name = None
        self.path = None

    def __enter__(self):
        self._temp_dir = tempfile.mkdtemp()
        _, dir_name = os.path.split(self._fullpath)
        archive_base_path = os.path.join(self._temp_dir, dir_name)

        if self._ignore_patterns:
            self.path = self._create_archive_with_filters(archive_base_path)
        else:
            self.path = shutil.make_archive(archive_base_path, self._format, self._fullpath)

        _, self.name = os.path.split(self.path)
        return self

    def __exit__(self, *args):
        shutil.rmtree(self._temp_dir)

    def _create_archive_with_filters(self, base_name):
        if self._format == "zip":
            archive_path = base_name + ".zip"
            with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zipf:
                for root, dirs, files in os.walk(self._fullpath):
                    dirs[:] = [
                        d
                        for d in dirs
                        if not should_ignore(
                            os.path.relpath(os.path.join(root, d), self._fullpath),
                            True,
                            self._ignore_patterns,
                        )
                    ]
                    for file in files:
                        file_path = os.path.join(root, file)
                        rel_path = os.path.relpath(file_path, self._fullpath)
                        if not should_ignore(rel_path, False, self._ignore_patterns):
                            zipf.write(file_path, rel_path)
            return archive_path
        elif self._format == "tar":
            archive_path = base_name + ".tar"
            with tarfile.open(archive_path, "w") as tarf:
                for root, dirs, files in os.walk(self._fullpath):
                    dirs[:] = [
                        d
                        for d in dirs
                        if not should_ignore(
                            os.path.relpath(os.path.join(root, d), self._fullpath),
                            True,
                            self._ignore_patterns,
                        )
                    ]
                    for file in files:
                        file_path = os.path.join(root, file)
                        rel_path = os.path.relpath(file_path, self._fullpath)
                        if not should_ignore(rel_path, False, self._ignore_patterns):
                            tarf.add(file_path, rel_path)
            return archive_path
        else:
            raise ValueError(f"Unsupported archive format: {self._format}")


class ResumableUploadContext(object):
    """
    Context manager for handling resumable file uploads.

    This class manages the context for resumable uploads, allowing multiple files to be uploaded
    with the ability to resume interrupted uploads. It manages temporary directories and tracks
    the state of each file upload within the context.
    """

    # Upload state holds the signed upload url and the blob token, so it must not be
    # readable (or replaceable) by other users of the machine. The state has to survive
    # across CLI invocations for a resume to work, so it cannot live in a fresh
    # mkdtemp() per process like DirectoryArchive does; it uses a stable per-user path
    # created with owner-only permissions instead.
    UPLOAD_STATE_DIR_MODE = 0o700

    def __init__(self, no_resume: bool = False) -> None:
        self.no_resume = no_resume
        self._temp_dir = os.path.join(tempfile.gettempdir(), self._upload_state_dir_name())
        self._file_uploads: List["ResumableFileUpload"] = []

    def __enter__(self) -> "ResumableUploadContext":
        if self.no_resume:
            return self
        self._create_temp_dir()
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback):
        if self.no_resume:
            return
        if exc_type is not None:
            # Don't delete the upload file info when there is an error
            # to give it a chance to retry/resume on the next invocation.
            return
        for file_upload in self._file_uploads:
            file_upload.cleanup()

    def get_upload_info_file_path(self, path: str) -> str:
        """Returns the path to the upload info file for a given file.

        Args:
            path (str): The path to the file for which to get the upload info file path.

        Returns:
            str: The path to the upload info file.
        """
        # Flatten the path into a single file name. Both separators have to go: on Windows,
        # paths such as "C:/data/file.csv" use "/" (os.path.altsep), and leaving it in would
        # point at sub-directories of the state dir that do not exist.
        return os.path.join(self._temp_dir, "%s.json" % re.sub(r"[\\/:]", "_", path))

    def new_resumable_file_upload(
        self, path: str, start_blob_upload_request: ApiStartBlobUploadRequest
    ) -> "ResumableFileUpload":
        file_upload = ResumableFileUpload(path, start_blob_upload_request, self)
        self._file_uploads.append(file_upload)
        file_upload.load()
        return file_upload

    @staticmethod
    def _upload_state_dir_name() -> str:
        """Name of the upload state directory, scoped to the current user.

        The system temp directory is shared by every user on POSIX, so a single
        well-known name would let one user pre-create (and therefore control, or
        simply lock out) another user's state directory.
        """
        geteuid = getattr(os, "geteuid", None)
        if geteuid is None:  # Windows: the temp directory is already per-user.
            return ".kaggle-uploads"
        return ".kaggle-uploads-%d" % geteuid()

    def _create_temp_dir(self) -> None:
        os.makedirs(self._temp_dir, mode=self.UPLOAD_STATE_DIR_MODE, exist_ok=True)
        self._verify_temp_dir_is_private()

    def _verify_temp_dir_is_private(self) -> None:
        """Refuse to use an upload state directory that another user could control.

        ``makedirs`` happily accepts a directory (or a symlink to one) that was
        pre-created by somebody else, so the directory we ended up with is checked
        rather than assumed.
        """
        info = os.lstat(self._temp_dir)
        if stat.S_ISLNK(info.st_mode):
            raise ValueError(
                "Refusing to use upload state directory %s because it is a symlink. "
                "Remove it and try again." % self._temp_dir
            )
        geteuid = getattr(os, "geteuid", None)
        if geteuid is None:  # Windows: no meaningful owner/permission bits to check.
            return
        if info.st_uid != geteuid():
            raise ValueError(
                "Refusing to use upload state directory %s because it is owned by "
                "another user. Remove it and try again." % self._temp_dir
            )
        if info.st_mode & 0o077:
            raise ValueError(
                "Refusing to use upload state directory %s because it is accessible to "
                "other users. Remove it and try again." % self._temp_dir
            )


class ResumableFileUpload(object):
    """
    Represents a single file upload that supports resuming after interruption.

    This class manages the state and metadata for uploading a file in a resumable way,
    including saving and loading upload progress, handling upload tokens, and managing
    temporary files used to track the upload state.
    """

    # Reference: https://cloud.google.com/storage/docs/resumable-uploads
    # A resumable upload must be completed within a week of being initiated
    RESUMABLE_UPLOAD_EXPIRY_SECONDS = 6 * 24 * 3600

    def __init__(
        self, path: str, start_blob_upload_request: ApiStartBlobUploadRequest, context: ResumableUploadContext
    ) -> None:
        self.path = path
        self.start_blob_upload_request = start_blob_upload_request
        self.context = context
        self.timestamp = int(time.time())
        self.start_blob_upload_response: Union[ApiStartBlobUploadResponse, None] = None
        self.can_resume = False
        self.upload_complete = False
        if self.context.no_resume:
            return
        self._upload_info_file_path = self.context.get_upload_info_file_path(path)

    def get_token(self):
        """Retrieves the upload token for a completed upload.

        This method returns the token of the blob upload response if the upload is complete.
        If the upload is not complete, it returns None.

        Returns:
            The upload token if the upload is complete, otherwise None.
        """
        if self.upload_complete:
            return cast(ApiStartBlobUploadResponse, self.start_blob_upload_response).token
        return None

    def load(self) -> None:
        """Loads a previous upload if it exists and is valid.

        This method checks for a previous upload information file and, if it exists,
        validates it. If the previous upload is valid, it loads the information
        and sets the `can_resume` flag to True.
        """
        if self.context.no_resume:
            return
        self._load_previous_if_any()

    def _load_previous_if_any(self) -> bool:
        if not os.path.exists(self._upload_info_file_path):
            return False

        try:
            with io.open(self._upload_info_file_path, "r") as f:
                previous = ResumableFileUpload.from_dict(json.load(f), self.context)
                if self._is_previous_valid(previous):
                    self.start_blob_upload_response = previous.start_blob_upload_response
                    self.timestamp = previous.timestamp
                    self.can_resume = True
            return True
        except Exception as e:
            print("Error while trying to load upload info:", e)
            return False

    def _is_previous_valid(self, previous):
        prev_req = previous.start_blob_upload_request.to_dict() if previous.start_blob_upload_request else None
        curr_req = self.start_blob_upload_request.to_dict() if self.start_blob_upload_request else None
        return (
            previous.path == self.path
            and prev_req == curr_req
            and previous.timestamp > time.time() - ResumableFileUpload.RESUMABLE_UPLOAD_EXPIRY_SECONDS
        )

    def upload_initiated(self, start_blob_upload_response: ApiStartBlobUploadResponse) -> None:
        """Saves the upload information to a file.

        This method is called after an upload has been initiated. It saves the
        upload information to a file so that it can be resumed later.

        Args:
            start_blob_upload_response (ApiStartBlobUploadResponse): The response from the start blob upload request.
        Returns:
            None:
        """
        if self.context.no_resume:
            return

        self.start_blob_upload_response = start_blob_upload_response
        self.can_resume = True
        with io.open(self._upload_info_file_path, "w") as f:
            json.dump(self.to_dict(), f, indent=True)

    def upload_expired(self) -> None:
        """Discards an upload session that can no longer be resumed.

        The upload has to be restarted from scratch, which means initiating a new
        upload session to get a fresh create url and token.

        Returns:
            None:
        """
        self.start_blob_upload_response = None
        self.can_resume = False

    def upload_completed(self):
        """Marks the upload as complete.

        This method sets the `upload_complete` flag to True and saves the upload
        information to a file.
        """
        if self.context.no_resume:
            return

        self.upload_complete = True
        self._save()

    def _save(self):
        with io.open(self._upload_info_file_path, "w") as f:
            json.dump(self.to_dict(), f, indent=True)

    def cleanup(self):
        """Removes the upload information file.

        This method is called to clean up the upload information file after the
        upload is complete.
        """
        if self.context.no_resume:
            return

        try:
            os.remove(self._upload_info_file_path)
        except OSError:
            pass

    def to_dict(self):
        """Converts the ResumableFileUpload object to a dictionary.

        Returns:
            A dictionary representation of the ResumableFileUpload object.
        """
        return {
            "path": self.path,
            "start_blob_upload_request": self.start_blob_upload_request.to_dict(),
            "timestamp": self.timestamp,
            "start_blob_upload_response": (
                self.start_blob_upload_response.to_dict() if self.start_blob_upload_response is not None else None
            ),
            "upload_complete": self.upload_complete,
        }

    @staticmethod
    def from_dict(other, context):
        """Creates a ResumableFileUpload object from a dictionary.

        Args:
            other: A dictionary containing the ResumableFileUpload object's data.
            context: The ResumableUploadContext object.

        Returns:
            A new ResumableFileUpload object.
        """
        req = ApiStartBlobUploadRequest.from_dict(other["start_blob_upload_request"])
        new = ResumableFileUpload(other["path"], req, context)
        new.timestamp = other.get("timestamp")
        start_blob_upload_response = other.get("start_blob_upload_response")
        if start_blob_upload_response is not None:
            new.start_blob_upload_response = ApiStartBlobUploadResponse.from_dict(start_blob_upload_response)
        else:
            new.start_blob_upload_response = None
        new.upload_complete = other.get("upload_complete") or False
        return new

    def to_str(self):
        """Converts the ResumableFileUpload object to a string.

        Returns:
            A string representation of the ResumableFileUpload object.
        """
        return str(self.to_dict())

    def __repr__(self):
        return self.to_str()


class FileList(object):
    """
    Represents a list of files returned from a Kaggle API response.

    This class parses and stores information about files (such as datasets or model files)
    returned by the Kaggle API, including handling pagination tokens and error messages.
    """

    def __init__(self, init_dict):
        self.error_message = ""
        files = init_dict["files"]
        if files:
            for f in files:
                if "size" in f:
                    f["totalBytes"] = f["size"]
            self.files = [File(f) for f in files]
        else:
            self.files = []
        token = init_dict["nextPageToken"]
        if token:
            self.nextPageToken = token
        else:
            self.nextPageToken = ""

    @staticmethod
    def from_response(response: ApiListModelInstanceVersionFilesResponse) -> "FileList":
        """Creates a FileList object from an API response.

        Args:
            response (ApiListModelInstanceVersionFilesResponse): The API response.

        Returns:
            FileList: A new FileList object.
        """
        inst = FileList({"files": [], "nextPageToken": ""})
        inst.error_message = ""
        files = response.files
        if files:
            inst.files = [File(f) for f in files]
        else:
            inst.files = []
        token = response.next_page_token
        if token:
            inst.nextPageToken = token
        else:
            inst.nextPageToken = ""
        return inst

    def __repr__(self):
        return ""


ISSUE_TRACKER_URL = "https://github.com/Kaggle/kaggle-cli/issues"

# Actionable next steps keyed by HTTP status, shown under the raw error message.
_HTTP_ERROR_HINTS = {
    403: (
        "You don't have access to this resource.\n"
        "If this is a competition, you may need to accept its rules first at\n"
        "  https://www.kaggle.com/competitions/<competition>/rules"
    ),
    404: (
        "The resource was not found. Check the spelling of the reference you passed.\n"
        "References are usually '<owner>/<slug>', which you can find in the resource's URL.\n"
        "To search for one, try 'kaggle search <query>'."
    ),
    429: "You have been rate limited. Wait a little while before retrying.",
}


def format_http_error(error: HTTPError) -> str:
    """Builds a user-facing message for an HTTP error, with a hint when we have one."""
    message = str(error)
    response = error.response
    hint = _HTTP_ERROR_HINTS.get(response.status_code) if response is not None else None
    if response is not None and response.status_code >= 500:
        hint = "This is a problem on Kaggle's side, not with your command. Please try again later."
    return f"{message}\n\n{hint}" if hint else message


def _corrupt_zip_error(archive: str) -> ValueError:
    return ValueError(
        f"The file {archive} is corrupted or not a valid zip file. Please report this issue at {ISSUE_TRACKER_URL}"
    )


def _extract_and_remove_zip(archive: str, destination: str, unwrap_to: Optional[str] = None) -> None:
    """Extracts `archive` into `destination` and then deletes the archive.

    `unwrap_to` is the path a server side single file wrapper should produce. The one
    member is written there rather than to the name recorded inside the archive, so the
    result does not depend on whether the server stores the file under its base name or
    under the path that was requested. An archive holding any other number of members is
    treated as a bundle.

    Bundles go through zipfile.extractall(), which drops '..' segments and absolute
    prefixes from member names, so extraction cannot escape `destination`.
    """
    try:
        with zipfile.ZipFile(archive) as z:
            members = z.namelist()
            if unwrap_to is not None and len(members) == 1:
                with z.open(members[0]) as source, open(unwrap_to, "wb") as target:
                    shutil.copyfileobj(source, target)
            else:
                z.extractall(destination)
    except zipfile.BadZipFile:
        raise _corrupt_zip_error(archive)
    except FileNotFoundError:
        raise FileNotFoundError(f"The file {archive} was not found. Please report this issue at {ISSUE_TRACKER_URL}")
    except Exception as e:
        raise RuntimeError(f"An unexpected error occurred: {e}. Please report this issue at {ISSUE_TRACKER_URL}")

    try:
        os.remove(archive)
    except OSError as e:
        print("Could not delete zip file, got %s" % e)


def print_auth_help() -> None:
    """Print friendly instructions for setting up Kaggle authentication."""
    print(
        "Authentication required to call the Kaggle API.\n"
        "\n"
        "First, you will need a Kaggle account. You can sign up at\n"
        "  https://www.kaggle.com/account/login\n"
        "\n"
        "Recommended: log in with OAuth via a web-based authorization flow.\n"
        "No token to manage; credentials are cached locally for you.\n"
        "    kaggle auth login\n"
        "\n"
        "If you'd rather not use OAuth, generate an API token at\n"
        '  https://www.kaggle.com/settings/api  (click "Generate New Token" under "API")\n'
        "and supply it to the CLI in one of these ways:\n"
        "\n"
        "  Option A: Environment variable\n"
        "    export KAGGLE_API_TOKEN=xxxxxxxxxxxxxx  # token copied from the settings UI\n"
        "\n"
        "  Option B: API token file\n"
        "    Save the token to ~/.kaggle/access_token"
    )


class KaggleApi:
    """
    KaggleApi provides methods for interacting with Kaggle's public API.

    This class manages authentication, configuration, and communication with Kaggle endpoints
    for datasets, competitions, kernels, models, and more. It supports downloading and uploading
    datasets, managing competition submissions, handling kernels (notebooks and scripts), and
    querying Kaggle resources.

    Configuration is handled via environment variables or a configuration file, and the class
    supports both API key and OAuth authentication methods. It validates input parameters for
    various Kaggle resource types and manages local paths and proxy settings.

    Usage:
        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files('username/dataset-name')
        api.competition_submit('submission.csv', 'My submission', 'competition-name')

    There are many methods that have the suffix '_cli' in their name, which are intended to be used
    only from the command line interface (cli.py). These methods are not part of the public API.
    """

    CONFIG_NAME_PROXY = "proxy"
    CONFIG_NAME_COMPETITION = "competition"
    CONFIG_NAME_PATH = "path"
    CONFIG_NAME_USER = "username"
    CONFIG_NAME_AUTH_METHOD = "auth_method"
    CONFIG_NAME_KEY = "key"
    CONFIG_NAME_TOKEN = "token"
    CONFIG_NAME_SSL_CA_CERT = "ssl_ca_cert"

    HEADER_API_VERSION = "X-Kaggle-ApiVersion"
    DATASET_METADATA_FILE = "dataset-metadata.json"
    OLD_DATASET_METADATA_FILE = "datapackage.json"
    DATASET_COVER_IMAGE_SUPPORTED_EXTENSIONS = [".png", ".jpg", ".jpeg", ".webp"]
    DATASET_COVER_IMAGE_FILES = ["dataset-cover-image" + ext for ext in DATASET_COVER_IMAGE_SUPPORTED_EXTENSIONS]
    KERNEL_METADATA_FILE = "kernel-metadata.json"
    MODEL_METADATA_FILE = "model-metadata.json"
    MODEL_INSTANCE_METADATA_FILE = "model-instance-metadata.json"
    COMPETITION_METADATA_FILE = "competition-metadata.json"
    COMPETITION_SUBMIT_UPLOAD_FAILED_MESSAGE = "Could not submit to competition"
    MAX_NUM_INBOX_FILES_TO_UPLOAD = 1000
    MAX_UPLOAD_RESUME_ATTEMPTS = 10

    config_dir: str = os.environ.get("KAGGLE_CONFIG_DIR") or ""

    if not config_dir:
        config_dir = os.path.join(expanduser("~"), ".kaggle")
        # Use ~/.kaggle if it already exists for backwards compatibility,
        # otherwise follow XDG base directory specification
        if sys.platform.startswith("linux") and not os.path.exists(config_dir):
            config_dir = os.path.join(
                (os.environ.get("XDG_CONFIG_HOME") or os.path.join(expanduser("~"), ".config")), "kaggle"
            )

    if not os.path.exists(config_dir):
        os.makedirs(config_dir)

    config_file = "kaggle.json"
    config = os.path.join(config_dir, config_file)
    # Maps a SHA-256 hash of each access token to its username, so that commands
    # don't have to call OAuthService/IntrospectToken on every invocation.
    access_token_cache = os.path.join(config_dir, "access_token_cache.json")
    # How long a cached username is trusted before the token is introspected again.
    _ACCESS_TOKEN_CACHE_TTL_SECONDS = 24 * 60 * 60
    # Treat a token as expired slightly early so a command doesn't start with a
    # token that expires mid-way.
    _ACCESS_TOKEN_EXPIRY_MARGIN_SECONDS = 60
    config_values: Dict[str, str] = {}
    already_printed_version_warning = False
    _authenticated = False

    args: List[str] = []
    if os.environ.get("KAGGLE_API_ENVIRONMENT") == "LOCALHOST":
        args.append("--local")
    verbose = (os.environ.get("VERBOSE") or os.environ.get("VERBOSE_OUTPUT") or "false").lower()
    if verbose in ("1", "true", "yes"):
        args.append("--verbose")
        logging.basicConfig(level=logging.DEBUG)
    logger = logging.getLogger(__name__)

    # Kernels valid types
    valid_push_kernel_types = ["script", "notebook"]
    valid_push_language_types = ["python"]
    valid_push_pinning_types = ["original", "latest"]
    valid_list_languages = ["all", "python", "r", "sqlite", "julia"]
    valid_list_kernel_types = ["all", "script", "notebook"]
    valid_list_output_types = ["all", "visualization", "data"]
    # Maps the filter values above to the exact names the server matches when there is a
    # search term. Without one it ignores case. "all" has to stay lowercase.
    _KERNELS_LIST_FILTER_NAMES: Dict[str, str] = {
        "all": "all",
        "python": "Python",
        "r": "R",
        "sqlite": "SQLite",
        "julia": "Julia",
        "script": "Script",
        "notebook": "Notebook",
        "visualization": "Visualization",
        "data": "Data",
    }
    valid_list_sort_by = [
        "hotness",
        "commentCount",
        "dateCreated",
        "dateRun",
        "relevance",
        "scoreAscending",
        "scoreDescending",
        "viewCount",
        "voteCount",
    ]

    # Search valid types
    valid_search_document_types = ["competition", "dataset", "notebook", "model", "user", "discussion", "benchmark"]
    valid_search_sort_by = [
        "relevance",
        "hotness",
        "votes",
        "dateCreated",
        "dateUpdated",
        "totalComments",
        "lastViewed",
    ]

    # Competitions valid types
    valid_competition_groups = ["general", "entered", "community", "hosted", "unlaunched", "unlaunched_community"]
    valid_competition_categories = [
        "unspecified",
        "featured",
        "research",
        "recruitment",
        "gettingStarted",
        "masters",
        "playground",
    ]
    valid_competition_sort_by = [
        "grouped",
        "best",
        "prize",
        "earliestDeadline",
        "latestDeadline",
        "numberOfTeams",
        "relevance",
        "recentlyCreated",
    ]

    # Datasets valid types
    valid_dataset_file_types = ["all", "csv", "sqlite", "json", "bigQuery", "parquet"]
    valid_dataset_license_names = ["all", "cc", "gpl", "odb", "other"]
    valid_dataset_sort_bys = ["hottest", "votes", "updated", "active", "published"]

    # Models valid types
    valid_model_sort_bys = ["hotness", "downloadCount", "voteCount", "notebookCount", "createTime"]

    # Command prefixes that are valid without authentication.
    command_prefixes_allowing_anonymous_access = ("datasets download", "datasets files", "auth login")

    # Attributes
    competition_fields = ["ref", "deadline", "category", "reward", "teamCount", "userHasEntered", "userRank"]
    submission_fields = ["ref", "fileName", "date", "description", "status", "publicScore", "privateScore"]
    competition_file_fields = ["name", "totalBytes", "creationDate"]
    competition_file_labels = ["name", "size", "creationDate"]
    competition_leaderboard_fields = ["teamId", "teamName", "submissionDate", "score"]
    dataset_fields = ["ref", "title", "totalBytes", "lastUpdated", "downloadCount", "voteCount", "usabilityRating"]
    dataset_labels = ["ref", "title", "size", "lastUpdated", "downloadCount", "voteCount", "usabilityRating"]
    dataset_file_fields = ["name", "total_bytes", "creationDate"]
    model_fields = ["id", "ref", "title", "subtitle", "author"]
    model_all_fields = ["id", "ref", "author", "slug", "title", "subtitle", "isPrivate", "description", "publishTime"]
    model_file_fields = ["name", "size", "creationDate"]
    model_instance_fields = ["versionNumber", "versionNotes", "creationStatus", "totalUncompressedBytes"]
    model_instance_labels = ["version", "notes", "created", "size"]
    model_instance_version_fields = ["versionNumber", "variationSlug", "modelTitle", "isPrivate"]
    model_instance_version_labels = ["version", "variation", "title", "private"]
    episode_fields = ["id", "createTime", "endTime", "state", "type"]
    episode_agent_fields = ["submissionId", "index", "reward", "state", "teamName", "teamId"]
    competition_page_fields = ["name"]
    competition_host_fields = ["userName", "displayName", "id", "profileUrl"]
    competition_topic_fields = ["id", "title", "authorName", "commentCount", "votes", "postDate"]
    competition_topic_message_fields = ["id", "authorName", "postDate", "votes", "content"]
    valid_topic_sort_by = ["hot", "top", "new", "recent", "active", "relevance"]
    valid_comment_sort_by = ["hot", "new", "old", "top"]

    # Forums / Discussions
    forum_fields = ["id", "name", "subtitle"]
    forum_topic_fields = ["id", "title", "authorName", "commentCount", "votes", "postDate"]
    forum_comment_fields = ["id", "authorName", "postDate", "votes", "content"]
    valid_forum_topic_sort_by = ["hot", "top", "new", "recent", "active", "relevance"]
    valid_forum_topic_categories = [
        "all",
        "forums",
        "competitions",
        "datasets",
        "competition_write_ups",
        "models",
        "benchmarks",
    ]
    valid_forum_topic_groups = ["all", "owned", "upvoted", "bookmarked", "my_activity", "drafts"]

    def _is_retriable(self, e: Exception) -> bool:
        if self._is_rate_limited(e):
            return True
        return (
            issubclass(type(e), ConnectionError)
            or issubclass(type(e), urllib3_exceptions.ConnectionError)
            or issubclass(type(e), urllib3_exceptions.ConnectTimeoutError)
            or issubclass(type(e), urllib3_exceptions.ProtocolError)
            or issubclass(type(e), requests.exceptions.ConnectionError)
            or issubclass(type(e), requests.exceptions.ConnectTimeout)
        )

    @staticmethod
    def _is_rate_limited(e: Exception) -> bool:
        """Check if an HTTPError represents a 429 Too Many Requests response."""
        return (
            isinstance(e, HTTPError)
            and hasattr(e, "response")
            and e.response is not None
            and e.response.status_code == 429
        )

    @staticmethod
    def _get_retry_after_delay(response: Response) -> Optional[float]:
        """Parse the Retry-After header from an HTTP response.

        Supports both integer seconds and HTTP-date formats per RFC 9110 §10.2.3.

        Args:
            response: The HTTP response object.

        Returns:
            The delay in seconds, or None if the header is absent or unparseable.
        """
        retry_after = response.headers.get("Retry-After")
        if retry_after is None:
            return None

        # Try integer seconds first
        try:
            return max(0.0, float(retry_after))
        except ValueError:
            pass

        # Try HTTP-date format (e.g. "Wed, 26 Mar 2026 00:00:00 GMT")
        try:
            retry_date = datetime.strptime(retry_after, "%a, %d %b %Y %H:%M:%S %Z")
            delay = (retry_date - datetime.now(timezone.utc).replace(tzinfo=None)).total_seconds()
            return max(0.0, delay)
        except (ValueError, TypeError):
            pass

        return None

    def _calculate_backoff_delay(self, attempt, initial_delay_millis, retry_multiplier, randomness_factor):
        delay_ms = initial_delay_millis * (retry_multiplier**attempt)
        # TODO: int() truncates (random() - 0.5) to 0 for all values in [-0.5, 0.5),
        # making jitter always zero. Apply int() to the whole expression instead.
        random_wait_ms = int(random() - 0.5) * 2 * delay_ms * randomness_factor
        total_delay = (delay_ms + random_wait_ms) / 1000.0
        return total_delay

    def with_retry(
        self,
        func: Callable[P, T],
        max_retries: int = 10,
        initial_delay_millis: int = 500,
        retry_multiplier: float = 1.7,
        randomness_factor: float = 0.5,
    ) -> Callable[P, T]:
        if max_retries <= 0:
            raise ValueError("max_retries must be positive")

        def retriable_func(*args: P.args, **kwargs: P.kwargs) -> T:
            for i in range(1, max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if self._is_retriable(e) and i < max_retries:
                        # Use Retry-After header for 429 responses when available
                        if self._is_rate_limited(e):
                            http_error = cast(HTTPError, e)
                            retry_delay = self._get_retry_after_delay(http_error.response)
                            if retry_delay is not None:
                                total_delay = retry_delay
                                self.logger.info(
                                    "Rate limited (429). Retry-After: %.1f seconds (attempt %d/%d)",
                                    total_delay,
                                    i,
                                    max_retries,
                                )
                            else:
                                total_delay = self._calculate_backoff_delay(
                                    i, initial_delay_millis, retry_multiplier, randomness_factor
                                )
                                self.logger.info(
                                    "Rate limited (429). No valid Retry-After header; "
                                    "backing off %.1f seconds (attempt %d/%d)",
                                    total_delay,
                                    i,
                                    max_retries,
                                )
                        else:
                            total_delay = self._calculate_backoff_delay(
                                i, initial_delay_millis, retry_multiplier, randomness_factor
                            )
                        print("Request failed: %s. Will retry in %2.1f seconds" % (e, total_delay), file=sys.stderr)
                        time.sleep(total_delay)
                        continue
                    raise
            raise RuntimeError("Unreachable")

        return retriable_func

    def _set_paging(
        self,
        request: HasPageSize,
        page_size: Optional[int],
        page_token: Optional[str] = None,
        page: Optional[int] = None,
    ) -> None:
        if page_size is not None:
            request.page_size = page_size

        if isinstance(request, HasPageToken):
            if page_token is not None:
                request.page_token = page_token
            else:
                request.page_token = ""

        if isinstance(request, HasPage):
            if page is not None and page != -1:
                request.page = page
            elif not page_token:
                request.page = 1

    ## Authentication

    def _get_output_format(self, csv_display: Optional[bool], output_format: Optional[str]) -> OutputFormat:
        if csv_display:
            return OutputFormat.CSV
        if output_format:
            format_name, _ = _parse_format(output_format)
            try:
                return OutputFormat(format_name)
            except ValueError:
                return OutputFormat.TABLE
        return OutputFormat.TABLE

    def _resolve_projection(self, output_format, fields, labels=None):
        """Resolves projection fields from --format option.

        Args:
            output_format (str): The format option value, e.g. "json(field1,field2)".
            fields (list): The list of available field names.
            labels (list): The list of labels corresponding to fields.

        Returns:
            tuple: (resolved_fields, resolved_labels)
        """
        if labels is None:
            labels = fields

        if not output_format:
            return fields, labels

        format_name, proj_labels = _parse_format(output_format)
        if not proj_labels:
            return fields, labels

        resolved_fields = []
        resolved_labels = []

        label_to_field = dict(zip(labels, fields))
        field_to_label = dict(zip(fields, labels))

        for proj in proj_labels:
            if proj in label_to_field:
                resolved_fields.append(label_to_field[proj])
                resolved_labels.append(proj)
            elif proj in field_to_label:
                resolved_fields.append(proj)
                resolved_labels.append(field_to_label[proj])
            else:
                allowed = sorted(list(set(fields + labels)))
                raise ValueError(f"Unknown field in projection: {proj!r}. " f"Allowed fields: {', '.join(allowed)}")

        return resolved_fields, resolved_labels

    def _load_config(self) -> None:
        """Load configuration from file and environment variables."""
        config_values = self.read_config_file(quiet=True)
        self.config_values = self.read_config_environment(config_values)

    def authenticate(self) -> None:
        """Authenticate the user with the Kaggle API.

        This method attempts to authenticate using one of the following methods in order:
        1. An active access token
        2. A legacy API key.
        3. OAuth credentials
        4. Anonymous fallback, if allowed by the command.

        Returns:
            None:
        """
        self._load_config()
        if self._authenticate_with_access_token():
            self._authenticated = True
            return
        if self._authenticate_with_legacy_apikey():
            self._authenticated = True
            return
        if self._authenticate_with_oauth_creds():
            self._authenticated = True
            return
        if self._authenticate_anonymously():
            self._authenticated = True
            return
        print_auth_help()
        exit(1)

    _ACCESS_TOKEN_PREFIX = "KGAT_"
    _REFRESH_TOKEN_PREFIX = "KGRT_"
    _ACCESS_TOKEN_RE = re.compile(r"^KGAT_[0-9a-fA-F]{32}$")
    _LEGACY_API_KEY_RE = re.compile(r"^[0-9a-fA-F]{32}$")

    def _authenticate_with_legacy_apikey(self) -> bool:
        """Authenticate the user with the Kaggle API using legacy API key.

        This method checks for username and key in the loaded configuration,
        which are populated from environment variables or the .kaggle/kaggle.json
        configuration file.

        Returns:
            bool: True if legacy credentials are available.
        """
        key = self.config_values.get(self.CONFIG_NAME_KEY)
        if isinstance(key, str) and key.strip().upper().startswith(
            (self._ACCESS_TOKEN_PREFIX, self._REFRESH_TOKEN_PREFIX)
        ):
            source = "KAGGLE_KEY environment variable" if os.environ.get("KAGGLE_KEY") == key else self.config
            print(
                f"Error: Found an API token ({key.strip()[:5]}...) in {source}.\n"
                f"API tokens starting with KGAT_ cannot be used as a legacy API key in KAGGLE_KEY or {self.config}.\n"
                "To authenticate with a KGAT_ token, save the raw token to ~/.kaggle/access_token "
                "or set the KAGGLE_API_TOKEN environment variable."
            )
            self.config_values.pop(self.CONFIG_NAME_KEY, None)
            return False

        for token_field in (self.CONFIG_NAME_TOKEN, "api_token", "apiToken"):
            token_val = self.config_values.get(token_field)
            if (
                isinstance(token_val, str)
                and token_val.strip().upper().startswith((self._ACCESS_TOKEN_PREFIX, self._REFRESH_TOKEN_PREFIX))
                and os.environ.get("KAGGLE_API_TOKEN") != token_val
                and os.environ.get("KAGGLE_TOKEN") != token_val
            ):
                print(
                    f"Error: Found an API token ({token_val.strip()[:5]}...) in {self.config}.\n"
                    f'{self.config} is for legacy JSON credentials ({{"username": "...", "key": "..."}}).\n'
                    "To authenticate with a KGAT_ token, save the raw token to ~/.kaggle/access_token "
                    "or set the KAGGLE_API_TOKEN environment variable."
                )
                return False

        if self.CONFIG_NAME_USER in self.config_values and self.CONFIG_NAME_KEY in self.config_values:
            self.config_values[self.CONFIG_NAME_AUTH_METHOD] = str(AuthMethod.LEGACY_API_KEY)
            self.logger.debug(f"Authenticated with legacy api key in: {self.config}")
            return True

        return False

    def _authenticate_anonymously(self) -> bool:
        """Check if the command can run anonymously.

        Anonymous access is derived from ``sys.argv``, which is only a Kaggle
        command when the Kaggle CLI itself is the running program. When the
        library is merely imported by another application, ``sys.argv`` belongs
        to that host script (e.g. ``python my_script.py -h``) and must not be
        interpreted as a Kaggle CLI command.

        Returns:
            bool: True if anonymous access is allowed.
        """
        if not self._invoked_as_cli():
            return False
        api_command = " ".join(sys.argv[1:])
        return self._command_allows_logged_out(api_command)

    @staticmethod
    def _invoked_as_cli() -> bool:
        """Whether the current process is the Kaggle CLI rather than a host
        application that imported the library.

        Recognizes the installed console entry point (``kaggle`` /
        ``kaggle.exe``) and ``python -m kaggle`` (which runs
        ``kaggle/__main__.py``).

        Returns:
            bool: True if running as the Kaggle CLI.
        """
        prog = (sys.argv[0] if sys.argv else "").replace("\\", "/")
        if os.path.splitext(os.path.basename(prog))[0] == "kaggle":
            return True
        return prog.endswith("/kaggle/__main__.py")

    def _validate_access_token_format(self, access_token: str, source: Optional[str]) -> bool:
        """Validate that an access token does not have a legacy or malformed format."""
        source_label = "~/.kaggle/access_token" if source == "access_token" else (source or "access_token")
        token = access_token.strip()

        if token.startswith("{"):
            if self._ACCESS_TOKEN_PREFIX in token.upper():
                print(
                    f"Error: Found JSON content in {source_label}, which expects a plain-text API token.\n"
                    "Provide only the raw KGAT_... token string without JSON formatting."
                )
            else:
                print(
                    f"Error: Found legacy JSON credentials in {source_label}.\n"
                    'Legacy credentials ({"username": "...", "key": "..."}) belong in ~/.kaggle/kaggle.json '
                    "(or KAGGLE_USERNAME and KAGGLE_KEY).\n"
                    f"{source_label} expects a plain-text API token starting with KGAT_."
                )
            return False

        if self._LEGACY_API_KEY_RE.match(token):
            print(
                f"Error: Found a legacy API key (32-character hex string without a KGAT_ prefix) in {source_label}.\n"
                'Legacy API keys must be paired with a username in ~/.kaggle/kaggle.json ({"username": "...", "key": "..."}) '
                "or via KAGGLE_USERNAME and KAGGLE_KEY.\n"
                f"{source_label} expects an API access token starting with KGAT_."
            )
            return False

        if token.upper().startswith(self._REFRESH_TOKEN_PREFIX):
            print(
                f"Error: Found an OAuth refresh token (KGRT_...) in {source_label}.\n"
                f"{source_label} expects an API access token starting with KGAT_."
            )
            return False

        if token.startswith(('"', "'")) or ("=" in token and self._ACCESS_TOKEN_PREFIX in token.upper()):
            print(
                f"Error: Malformed API access token in {source_label}.\n"
                f"{source_label} must contain only the raw KGAT_... token string (without quotes or KEY=VALUE syntax)."
            )
            return False

        if token.upper().startswith("KGAT") and not self._ACCESS_TOKEN_RE.match(token):
            print(
                f"Error: Malformed API access token in {source_label}.\n"
                'A Kaggle API token must start with "KGAT_" followed by 32 hexadecimal characters. '
                "Please verify that your token was not truncated or modified."
            )
            return False

        if any(c.isspace() for c in token):
            print(
                f"Error: Malformed API access token in {source_label}.\n"
                f"{source_label} must contain a single valid API token (e.g. KGAT_<32-hex-chars>)."
            )
            return False

        return True

    def _authenticate_with_access_token(self) -> bool:
        access_token, source = get_access_token_from_env()
        if not access_token:
            return False

        if not self._validate_access_token_format(access_token, source):
            return False

        username = self._get_cached_access_token_username(access_token)
        if username:
            self.logger.debug("Using cached username for access token.")
        else:
            username, expires_at = self._introspect_token(access_token)
            if not username:
                self.logger.debug(f'Ignoring invalid/expired access token in "{source}".')
                return False
            self._cache_access_token_username(access_token, username, expires_at)

        self.config_values[self.CONFIG_NAME_TOKEN] = access_token
        self.config_values[self.CONFIG_NAME_USER] = username
        self.config_values[self.CONFIG_NAME_AUTH_METHOD] = str(AuthMethod.ACCESS_TOKEN)
        self.logger.debug(f"Authenticated with access token in: {source}")
        return True

    def _authenticate_with_oauth_creds(self) -> bool:
        try:
            with self.build_kaggle_client() as kaggle:
                creds = KaggleCredentials.load(client=kaggle)
                if not creds:
                    return False
                try:
                    access_token = creds.get_access_token()
                except HTTPError as e:
                    if e.response.status_code == 401:
                        print("Invalid credentials!")
                        creds.delete()
                        return False
                    raise
                self.config_values[self.CONFIG_NAME_TOKEN] = access_token
                self.config_values[self.CONFIG_NAME_USER] = creds.get_username()
                self.config_values[self.CONFIG_NAME_AUTH_METHOD] = str(AuthMethod.OAUTH)
                creds_path = os.path.expanduser(KaggleCredentials.DEFAULT_CREDENTIALS_FILE)
                self.logger.debug(f"Authenticated with OAuth credentials in: {creds_path}")
                return True
        except KeyError as e:
            if e.args[0] == "username":
                self.logger.debug("Failed to authenticate with OAuth due to missing username in API key config.")
                return False
            raise

    def _introspect_token(self, access_token: str) -> Tuple[Optional[str], Optional[int]]:
        """Asks the server who owns an access token.

        Returns:
            Tuple[Optional[str], Optional[int]]: The username (None if the token is
            invalid or expired) and the token's expiry as a unix timestamp (None
            if the server didn't report one).
        """
        with self.build_kaggle_client() as kaggle:
            request = IntrospectTokenRequest()
            request.token = access_token
            try:
                response = kaggle.security.oauth_client.introspect_token(request)
                if not response.active or not response.username:
                    return None, None
                return response.username, (response.exp or None)
            except HTTPError as e:
                if e.response is not None and e.response.status_code in (400, 401, 403, 404):
                    self.logger.debug("Access token invalid: %s", e)
                    return None, None
                raise

    def _read_access_token_cache(self, access_token: str) -> Optional[Dict[str, Any]]:
        """Returns the cache entry if it belongs to this exact token and is still fresh."""
        try:
            with open(self.access_token_cache, encoding="utf-8") as f:
                entry = json.load(f)
        except (OSError, ValueError):
            return None
        if not isinstance(entry, dict) or entry.get("token_sha256") != _sha256_hex(access_token):
            return None
        cached_at = entry.get("cached_at")
        expires_at = entry.get("expires_at")
        now = time.time()
        if not isinstance(cached_at, (int, float)) or not 0 <= now - cached_at < self._ACCESS_TOKEN_CACHE_TTL_SECONDS:
            return None
        if isinstance(expires_at, (int, float)) and expires_at - self._ACCESS_TOKEN_EXPIRY_MARGIN_SECONDS <= now:
            return None
        return entry

    def _get_cached_access_token_username(self, access_token: str) -> Optional[str]:
        username = (self._read_access_token_cache(access_token) or {}).get("username")
        return username if isinstance(username, str) and username else None

    def _cache_access_token_username(self, access_token: str, username: str, expires_at: Optional[int]) -> None:
        """Atomically replaces the cache with this token's entry. Failures are ignored, since the cache is only an
        optimization. mkstemp creates the file readable only by the user."""
        entry = {
            "token_sha256": _sha256_hex(access_token),
            "username": username,
            "cached_at": int(time.time()),
            "expires_at": expires_at,
        }
        try:
            fd, tmp_path = tempfile.mkstemp(prefix=".access_token_cache.", dir=os.path.dirname(self.access_token_cache))
        except OSError as e:
            self.logger.debug("Could not write access token cache %s: %s", self.access_token_cache, e)
            return
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(entry, f)
            os.replace(tmp_path, self.access_token_cache)
        except OSError as e:
            self.logger.debug("Could not write access token cache %s: %s", self.access_token_cache, e)
            with contextlib.suppress(OSError):
                os.remove(tmp_path)

    def clear_cached_access_token_username(self) -> None:
        """Forgets the cached username of the access token in use, e.g. after the server rejected it.

        The next invocation then introspects the token again, and falls back to other
        credentials if the token is no longer valid.
        """
        access_token = self.config_values.get(self.CONFIG_NAME_TOKEN)
        if access_token and self._read_access_token_cache(access_token) is not None:
            with contextlib.suppress(OSError):
                os.remove(self.access_token_cache)

    def _command_allows_logged_out(self, api_command: str) -> bool:
        # Some API commands do not required authentication.
        return self._is_help_or_version_command(api_command) or (
            len(sys.argv) > 2 and api_command.startswith(self.command_prefixes_allowing_anonymous_access)
        )

    def _is_help_or_version_command(self, api_command: str) -> bool:
        """Determines if the string command passed in is for a help or version command.

        Args:
            api_command (str): a string, 'datasets list', 'competitions files', 'models instances get', etc.

        Returns:
            bool: True if valid
        """
        argv = sys.argv[1:]
        if not argv:
            return False
        # Top-level only: kaggle -v, kaggle --version, kaggle -h, kaggle --help
        if len(argv) == 1 and argv[0] in ("-h", "--help", "-v", "--version"):
            return True
        # Subcommand help only. Do not treat trailing -v as version: many commands use
        # -v as the --csv output-format alias (e.g. kaggle quota -v).
        return api_command.endswith(("-h", "--help"))

    def read_config_environment(self, config_data: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        """Reads config values from environment variables.

        This method is the second effort to get a username and key to
        authenticate to the Kaggle API. The environment keys are equivalent to
        the kaggle.json file, but with "KAGGLE_" prefix to define a unique
        namespace.

        Args:
            config_data (Optional[Dict[str, str][): a partially loaded configuration dictionary (optional)

        Returns:
            Dict[str, str]:
        """

        # Add all variables that start with KAGGLE_ to config data

        if config_data is None:
            config_data = {}
        for key, val in os.environ.items():
            if key.startswith("KAGGLE_"):
                config_key = key.replace("KAGGLE_", "", 1).lower()
                config_data[config_key] = val

        return config_data

    ## Configuration

    def read_config_file(self, config_data: Optional[Dict[str, str]] = None, quiet: bool = False) -> Dict[str, str]:
        """Reads config values from the config file.

        This method is the first effort to get a username and key to
        authenticate to the Kaggle API. Since we can get the username and password
        from the environment, it's not required.

        Args:
            config_data (Optional[Dict[str, str]]): the Configuration object to save a username and
            quiet (bool): suppress verbose print of output (default is False)

        Returns:
            Dict[str, str]:
        """
        if config_data is None:
            config_data = {}

        if os.path.exists(self.config):

            try:
                if os.name != "nt":
                    permissions = os.stat(self.config).st_mode
                    if (permissions & 4) or (permissions & 32):
                        print(
                            "Warning: Your Kaggle API key is readable by other "
                            "users on this system! To fix this, you can run " + "'chmod 600 {}'".format(self.config)
                        )

                with open(self.config) as f:
                    raw_content = f.read().strip()

                if raw_content:
                    try:
                        loaded = json.loads(raw_content)
                    except json.JSONDecodeError:
                        loaded = None

                    if isinstance(loaded, dict):
                        config_data = loaded
                    elif self._ACCESS_TOKEN_PREFIX in raw_content.upper():
                        print(
                            f"Error: Found an API access token (KGAT_...) in {self.config}.\n"
                            f'{self.config} is for legacy JSON credentials ({{"username": "...", "key": "..."}}).\n'
                            "To authenticate with a KGAT_ token, save the raw token to ~/.kaggle/access_token "
                            "or set the KAGGLE_API_TOKEN environment variable."
                        )
                    else:
                        print(
                            f"Error: {self.config} is not a valid JSON object.\n"
                            'Expected legacy credentials in the format {"username": "<username>", "key": "<key>"}.\n'
                            "If you are using an API access token (KGAT_...), save it to ~/.kaggle/access_token "
                            "or set the KAGGLE_API_TOKEN environment variable."
                        )
            except Exception:
                pass

        else:

            # Warn the user that configuration will be reliant on environment
            if not quiet:
                print("No Kaggle API config file found, will use environment.")

        return config_data

    def _read_config_file(self):
        """Reads the config file.

        The config file is a json file defined at self.config.
        """

        try:
            with open(self.config, "r") as f:
                config_data = json.load(f)
        except FileNotFoundError:
            config_data = {}

        return config_data

    def _write_config_file(self, config_data, indent=2):
        """Writes config data to file.

        Args:
            config_data: the Configuration object to save a username and
                password, if defined
            indent: number of tab indentations to use when writing json
        """
        with open(self.config, "w") as f:
            json.dump(config_data, f, indent=indent)

    def set_config_value(self, name: str, value: str, quiet: bool = False) -> None:
        """Sets a config value.

        A client helper function to set a configuration value, meaning reading
        in the configuration file (if it exists), saving a new config value, and
        then writing back.

        Args:
            name (str): the name of the value to set (key in dictionary)
            value (str): the value to set at the key
            quiet (bool): disable verbose output if True (default is False)

        Returns:
            None:
        """

        old_file = os.path.exists(self.config)
        config_data = self._read_config_file()

        if value is not None:

            # Update the config file with the value
            config_data[name] = value

            # Update the instance with the value
            self.config_values[name] = value

            # If defined by client, set and save!
            self._write_config_file(config_data)
            if not old_file:
                os.chmod(self.config, 0o600)

            if not quiet:
                self.print_config_value(name, separator=" is now set to: ")

    def unset_config_value(self, name, quiet=False):
        """Removes a configuration value from the config file.

        Args:
            name: the name of the value to unset (remove key in dictionary)
            quiet: disable verbose output if True (default is False)
        """

        config_data = self._read_config_file()

        if name in config_data:

            del config_data[name]

            self._write_config_file(config_data)

            if not quiet:
                self.print_config_value(name, separator=" is now set to: ")

    def get_config_value(self, name: str) -> Optional[str]:
        """Returns a config value.

        Args:
            name (str): the config value key to get

        Returns:
            Optional[str]: The config value if it's in the config_values, otherwise None.
        """
        return self.config_values.get(name)

    def get_default_download_dir(self, *subdirs: str) -> str:
        """Gets the download path for a file.

        If not set in the config file then return the current working directory.

        Args:
            subdirs: a single (or list of) subfolders under the basepath

        Returns:
            str: the configured path or current directory
        """
        # Look up value for key "path" in the config
        path = self.get_config_value(self.CONFIG_NAME_PATH)

        # If not set in config, default to present working directory
        if path is None:
            return os.getcwd()

        return os.path.join(path, *subdirs)

    def print_config_value(self, name, prefix="- ", separator=": "):
        """Prints a single configuration value.

        Args:
            name: the key of the config valur in self.config_values to print
            prefix: the prefix to print
            separator: the separator to use (default is : )
        """

        value_out = "None"
        if name in self.config_values and self.config_values[name] is not None:
            value_out = self.config_values[name]
        print(f"{prefix}{name}{separator}{value_out}")

    def print_config_values(self, prefix="- "):
        """Prints all configuration values.

        Args:
            prefix: the character prefix to put before the printed config value,
                defaults to "- "
        """
        if not self.config_dir:
            return
        print("Configuration values from " + self.config_dir)
        self.print_config_value(self.CONFIG_NAME_USER, prefix=prefix)
        self.print_config_value(self.CONFIG_NAME_AUTH_METHOD, prefix=prefix)
        self.print_config_value(self.CONFIG_NAME_PATH, prefix=prefix)
        self.print_config_value(self.CONFIG_NAME_PROXY, prefix=prefix)
        self.print_config_value(self.CONFIG_NAME_COMPETITION, prefix=prefix)

    def auth_login_cli(self, no_launch_browser: bool = False, force: bool = False):
        """Logs in to Kaggle.

        Args:
            no_launch_browser (bool): Don't launch a browser. Print a URL instead.
            force (bool): Force a new login, even if already logged in.
        """
        # Allow access to all ApiV1 endpoints.
        default_scopes = ["resources.admin:*"]
        with self.build_kaggle_client() as kaggle:
            creds = KaggleCredentials.load(client=kaggle)
            if creds is not None and not force:
                print(f"You are already logged-in to Kaggle as [{creds.get_username()}].")
                print("Please use the --force flag to override.")
                exit(1)
            oAuth = KaggleOAuth(client=kaggle)
            oAuth.authenticate(scopes=default_scopes, no_launch_browser=no_launch_browser)

    def auth_print_access_token(self, expiration_duration: Optional[str] = None):
        """Prints the current OAuth access token.

        If an expiration duration is provided, a new token will be generated with the specified
        expiration duration. Otherwise, the current token will be printed.

        The expiration duration should be a positive integer followed by a single unit suffix:
        s (seconds), m (minutes), h (hours), d (days) or w (weeks),
        e.g. "1h" for one hour, "2d" for two days, etc.

        Args:
            expiration_duration (str): The duration the generated token should be valid for. Defaults to None.
        """
        expiration = self._parse_duration(expiration_duration) if expiration_duration else None
        with self.build_kaggle_client() as kaggle:
            creds = KaggleCredentials.load(client=kaggle)
            if creds is None:
                print("You must log in to Kaggle to print an access token.")
                print('Please run "kaggle auth login" to log in.')
                exit(1)
            response = creds.generate_access_token(expiration)
            if response is None:
                print('Unable to generate an access token. Please run "kaggle auth login" and try again.')
                exit(1)
            print(response.token)

    # Maps the single-letter unit suffix accepted on the command line to the
    # corresponding ``dateutil.relativedelta`` keyword argument. relativedelta
    # only accepts the plural keyword names (e.g. ``hours``), so the abbreviated
    # suffixes must be translated before being passed through.
    _DURATION_UNITS = {
        "s": "seconds",
        "m": "minutes",
        "h": "hours",
        "d": "days",
        "w": "weeks",
    }

    def _parse_duration(self, duration_str: str) -> relativedelta:
        """Parses a duration string such as "6h" into a ``relativedelta``.

        The duration must be a positive integer followed by a single unit
        suffix: ``s`` (seconds), ``m`` (minutes), ``h`` (hours), ``d`` (days)
        or ``w`` (weeks), e.g. "30s", "5m", "6h", "2d", "2w".
        """
        invalid = ValueError(
            "Invalid duration format. Please provide a positive integer followed by a unit: "
            "s (seconds), m (minutes), h (hours), d (days) or w (weeks), e.g. 30s, 5m, 6h, 2d, 2w."
        )
        if not duration_str:
            raise invalid
        unit = self._DURATION_UNITS.get(duration_str[-1])
        if unit is None:
            raise invalid
        try:
            value = int(duration_str[:-1])
        except ValueError:
            raise invalid
        if value <= 0:
            raise invalid
        return relativedelta(**{unit: value})  # type: ignore[arg-type]

    def auth_revoke_token(self, reason: str):
        """Revokes the current OAuth access token.

        This command will revoke the current access token. If a reason is provided, it will be
        sent to the server as part of the revocation request. If no reason is provided, "Manually
        revoked by user with kaggle-cli" will be sent.

        Args:
            reason (str): The reason for revoking the token. Defaults to None.
        """
        with self.build_kaggle_client() as kaggle:
            creds = KaggleCredentials.load(client=kaggle)
            if creds is None:
                print("There is no token to revoke.")
                exit(0)
            creds.revoke_token(reason or "Manually revoked by user with kaggle-cli")

    def build_kaggle_client(self) -> kagglesdk.kaggle_client.KaggleClient:
        """Builds a Kaggle client.

        Returns:
            kagglesdk.kaggle_client.KaggleClient: A Kaggle client.
        """
        return KaggleApi.build_kaggle_client_with_params(
            args=self.args,
            username=self.config_values.get(self.CONFIG_NAME_USER),
            password=self.config_values.get(self.CONFIG_NAME_KEY),
            api_token=self.config_values.get(self.CONFIG_NAME_TOKEN),
            response_processor=self.get_response_processor(),
        )

    @staticmethod
    def build_kaggle_client_with_params(
        args: List[str],
        username: Optional[str] = None,
        password: Optional[str] = None,
        api_token: Optional[str] = None,
        response_processor=None,
    ) -> kagglesdk.kaggle_client.KaggleClient:
        """Builds a Kaggle client with the given parameters.

        Args:
            args (List[str]): A list of arguments.
            username (str): The username to use for authentication.
            password (str): The password to use for authentication.
            api_token (str): The API token to use for authentication.
            response_processor: Callback used to process HTTP response.

        Returns:
            kagglesdk.kaggle_client.KaggleClient: A Kaggle client.
        """
        env = (
            KaggleEnv.STAGING
            if "--staging" in args
            else (KaggleEnv.ADMIN if "--admin" in args else KaggleEnv.LOCAL if "--local" in args else KaggleEnv.PROD)
        )
        verbose = "--verbose" in args or "-v" in args
        return KaggleClient(
            env=env,
            verbose=verbose,
            username=username,
            password=password,
            api_token=api_token,
            response_processor=response_processor,
        )

    def camel_to_snake(self, name: str) -> str:
        """Converts a camel case string to snake case.

        Args:
            name (str): The string in camel case.

        Returns:
            str: The string in snake case.
        """
        name = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", name)
        return re.sub("([a-z0-9])([A-Z])", r"\1_\2", name).lower()

    def lookup_enum(self, enum_class: EnumMeta, sample: T, item_name: str) -> T:
        # sample is unused; it's purpose is to make mypy happy.
        item = self.camel_to_snake(item_name).upper()
        try:
            return enum_class[item]
        except KeyError:
            prefix = self.camel_to_snake(enum_class.__name__).upper()
            full_name = f"{prefix}_{self.camel_to_snake(item_name).upper()}"
        try:
            return enum_class[full_name]
        except KeyError:
            # Handle PY_TORCH vs PYTORCH, etc.
            full_name = full_name.replace("_", "")
            for item in vars(enum_class):
                if item.replace("_", "") == full_name:
                    return enum_class[item]
            raise

    def short_enum_name(self, value: str) -> str:
        full_name = str(value)
        names = full_name.split(".")
        prefix_len = len(self.camel_to_snake(names[0])) + 1  # underscore
        return names[1][prefix_len:].lower()

    ## Competitions

    def competitions_list(
        self,
        group: Optional[str] = None,
        category: Optional[str] = None,
        sort_by: Optional[str] = None,
        page: Optional[int] = -1,
        search: Optional[str] = None,
        page_size: Optional[int] = 20,
        page_token: Optional[str] = None,
    ) -> ApiListCompetitionsResponse | None:
        """Make a call to list competitions, format the response, and return a list of ApiCompetition instances.

        Args:
            group (Optional[str]): group to filter result to
            category (Optional[str]): category to filter result to; use 'all' to get closed competitions
            sort_by (Optional[str]): how to sort the result, see valid_competition_sort_by for options
            page (Optional[int]): the page to return (default is 1)
            search (Optional[str]): a search term to use (default is empty string)
            page_size (Optional[int]): the number of items to show on a page
            page_token (Optional[str]): the page token for pagination

        Returns:
            Union[ApiListCompetitionsResponse, None]:
        """
        group_val = CompetitionListTab.COMPETITION_LIST_TAB_EVERYTHING
        if group:
            if group == "all":
                group_val = CompetitionListTab.COMPETITION_LIST_TAB_EVERYTHING
            elif group not in self.valid_competition_groups:
                raise ValueError("Invalid group specified. Valid options are " + str(self.valid_competition_groups))
            else:
                group_val = self.lookup_enum(CompetitionListTab, group_val, group)

        category_val = HostSegment.HOST_SEGMENT_UNSPECIFIED
        if category:
            if category not in self.valid_competition_categories:
                if category == "all":
                    category = "unspecified"
                else:
                    raise ValueError(
                        "Invalid category specified. Valid options are " + str(self.valid_competition_categories)
                    )
            category_val = self.lookup_enum(HostSegment, category_val, category)

        sort_by_val = CompetitionSortBy.COMPETITION_SORT_BY_BEST
        if sort_by:
            if sort_by not in self.valid_competition_sort_by:
                raise ValueError("Invalid sort_by specified. Valid options are " + str(self.valid_competition_sort_by))
            sort_by_val = self.lookup_enum(CompetitionSortBy, sort_by_val, sort_by)

        with self.build_kaggle_client() as kaggle:
            request = ApiListCompetitionsRequest()
            request.group = group_val
            request.category = category_val
            request.search = search or ""
            request.sort_by = sort_by_val
            # -1 is the default in argparse. We don't set it here to indicate we are using new pagination.
            self._set_paging(request, page_size, page_token, page)
            return kaggle.competitions.competition_api_client.list_competitions(request)

    def competitions_list_cli(
        self,
        group: Optional[str] = None,
        category: Optional[str] = None,
        sort_by: Optional[str] = None,
        page: Optional[int] = -1,
        search: Optional[str] = None,
        csv_display: Optional[bool] = False,
        page_size: Optional[int] = 20,
        page_token: Optional[str] = None,
        output_format: Optional[str] = None,
    ) -> None:
        """A wrapper for competitions_list for the client.

        Args:
            group (Optional[str]): group to filter result to
            category (Optional[str]): category to filter result to
            sort_by (Optional[str]): how to sort the result, see valid_sort_by for options
            page (Optional[int]): the page to return (default is 1)
            search (Optional[str]): a search term to use (default is empty string)
            csv_display (Optional[bool]): if True, print comma separated values
            page_size (Optional[int]): the number of items to show on a page
            page_token (Optional[str]): the page token for pagination
            output_format (Optional[str]): the output format to use

        Returns:
            None:
        """
        if page != -1 and page_token is not None:
            raise ValueError("Cannot specify both page and page_token")

        response = self.competitions_list(
            group=group,
            category=category,
            sort_by=sort_by,
            page=page,
            search=search,
            page_size=page_size,
            page_token=page_token,
        )
        if response and response.next_page_token:
            print("Next Page Token = {}".format(response.next_page_token))
        if response and response.competitions:
            self.print_results(
                response.competitions,
                self.competition_fields,
                csv_display=csv_display,
                output_format=output_format,
            )
        else:
            print("No competitions found")

    def competition_submit_code(
        self,
        file_name: str,
        message: str,
        competition: Optional[str] = None,
        kernel: Optional[str] = None,
        kernel_version: Optional[int] = None,
        quiet: bool = False,
    ) -> ApiCreateCodeSubmissionResponse:
        """Submit to a code competition.

        Args:
            file_name (str): the name of  the output file created by the kernel (not used for packages)
            message (str): the submission description
            competition (Optional[str]): the competition name; if not given use the 'competition' config value
            kernel (Optional[str]): the <owner>/<notebook> of the notebook to use for a code competition
            kernel_version (Optional[int]): the version number, returned by 'kaggle kernels push ...'
            quiet (bool): suppress verbose output (default is False)

        Returns:
            ApiCreateCodeSubmissionResponse:
        """
        if competition is None:
            competition = self.get_config_value(self.CONFIG_NAME_COMPETITION)
            if competition is not None and not quiet:
                print("Using competition: " + competition)
        if competition is None:
            raise ValueError("No competition specified")

        if kernel is None:
            raise ValueError("No kernel specified")

        if file_name is None:
            raise ValueError("No file specified")

        with self.build_kaggle_client() as kaggle:
            items = kernel.split("/")
            if len(items) != 2:
                raise ValueError("The kernel must be specified as <owner>/<notebook>")
            submit_request = ApiCreateCodeSubmissionRequest()
            submit_request.file_name = file_name
            submit_request.competition_name = competition
            submit_request._kernel_owner = items[0]
            submit_request.kernel_slug = items[1]
            if kernel_version:
                submit_request.kernel_version = int(kernel_version)
            if message:
                submit_request.submission_description = message
            submit_response = kaggle.competitions.competition_api_client.create_code_submission(submit_request)
            return submit_response

    def competition_submit(
        self,
        file_name: str | None,
        message: str,
        competition: str | None,
        quiet: bool = False,
        sandbox: bool = False,
    ) -> ApiCreateSubmissionResponse:
        """Submits to a competition.

        Args:
            file_name (str): The competition metadata file.
            message (str): The submission description.
            competition (str): The competition name.
            quiet (bool): Suppress verbose output (default is False).
            sandbox (bool): Mark as a sandbox submission (default is False).

        Returns:
            ApiCreateSubmissionResponse:
        """
        if competition is None:
            competition = self.get_config_value(self.CONFIG_NAME_COMPETITION)
            if competition is not None and not quiet:
                print("Using competition: " + competition)

        if competition is None:
            raise ValueError("No competition specified")
        else:
            if file_name is None:
                raise ValueError("No file specified")
            with self.build_kaggle_client() as kaggle:
                request = ApiStartSubmissionUploadRequest()
                request.competition_name = competition
                request.file_name = os.path.basename(file_name)
                request.content_length = os.path.getsize(file_name)
                request.last_modified_epoch_seconds = int(os.path.getmtime(file_name))
                response = kaggle.competitions.competition_api_client.start_submission_upload(request)
                upload_status = self.upload_complete(file_name, response.create_url, quiet)
                if upload_status != ResumableUploadResult.COMPLETE:
                    # Actual error is printed during upload_complete. Not
                    # ideal but changing would not be backwards compatible
                    resp = ApiCreateSubmissionResponse()
                    resp.message = self.COMPETITION_SUBMIT_UPLOAD_FAILED_MESSAGE
                    return resp

                submit_request = ApiCreateSubmissionRequest()

                # Admin-only feature to submit for a given model (b/475908216)
                model_version_id = os.getenv("KAGGLE_COMPETITION_SUBMISSION_MODEL_VERSION_ID", None)
                if model_version_id:
                    submit_request.benchmark_model_version_id = int(model_version_id)

                submit_request.competition_name = competition
                submit_request.blob_file_tokens = response.token
                if message:
                    submit_request.submission_description = message
                if sandbox:
                    submit_request.sandbox = True
                submit_response: ApiCreateSubmissionResponse = (
                    kaggle.competitions.competition_api_client.create_submission(submit_request)
                )
                return submit_response

    def competition_submit_cli(
        self,
        file_name: Optional[str] = None,
        message: Optional[str] = None,
        competition: Optional[str] = None,
        kernel: Optional[str] = None,
        version: Optional[str] = None,
        competition_opt: Optional[str] = None,
        quiet: bool = False,
        sandbox: bool = False,
        wait: Optional[int] = None,
        poll_interval: int = 60,
    ) -> str:
        """Submits a competition using the client.

        Args:
            file_name (Optional[str]): The competition metadata file.
            message (Optional[str]): The submission description.
            competition (Optional[str]): The competition name.
            kernel (Optional[str]): The name of the kernel to submit to a code competition.
            version (Optional[str]): The version of the kernel to submit to a code competition, e.g. '1'.
            competition_opt (Optional[str]): An alternative competition option provided by cli.
            quiet (bool): Suppress verbose output (default is False).
            sandbox (bool): Mark as a sandbox submission (default is False).
            wait (Optional[int]): If not None, wait for the submission to finish scoring.
                A value of 0 (or a bare --wait) waits up to 12 hours, the maximum Kaggle
                notebook runtime; a positive value is a timeout in seconds.
            poll_interval (int): Maximum seconds between status polls while waiting (default 60).

        Returns:
            str:
        """
        if kernel and not version or version and not kernel:
            raise ValueError("Code competition submissions require both the kernel name and the version number")
        if wait is not None:
            if poll_interval < self._MIN_POLL_INTERVAL:
                raise ValueError(
                    "--poll-interval must be at least %ss to avoid overloading Kaggle's servers."
                    % self._MIN_POLL_INTERVAL
                )
            # "Wait indefinitely" (0) is capped at the 12h maximum notebook runtime.
            if wait == 0:
                wait = self._DEFAULT_WAIT_TIMEOUT
        competition = competition or competition_opt
        try:
            if kernel:
                submit_result = self.competition_submit_code(
                    cast(str, file_name),
                    cast(str, message),
                    cast(str, competition),
                    kernel,
                    int(version) if version else None,
                    quiet,
                )
            else:
                submit_result = self.competition_submit(
                    cast(str, file_name), cast(str, message), cast(str, competition), quiet, sandbox
                )
        except RequestException as e:
            # Compare with None: a Response is falsy for every 4xx/5xx status, 404 included.
            if e.response is not None and e.response.status_code == 404:
                # A code submission also names a notebook and a version, and either can be what is missing.
                if kernel:
                    hint = (
                        "Could not find competition or notebook - please verify that you entered the correct "
                        "competition ID, notebook and version, and that the competition is still "
                        "accepting submissions."
                    )
                else:
                    hint = (
                        "Could not find competition - please verify that you entered the correct competition ID "
                        "and that the competition is still accepting submissions."
                    )
                # Raise rather than print and return, so the CLI reports it on stderr and exits non-zero.
                raise ValueError(f"{hint}\n  Error: {e}") from e
            else:
                raise e

        # competition_submit reports a failed upload through the message rather than
        # raising, to stay backwards compatible. Raise here so the CLI exits non-zero
        # instead of reporting a submission that was never made as a success.
        if submit_result.message == self.COMPETITION_SUBMIT_UPLOAD_FAILED_MESSAGE:
            raise ValueError(submit_result.message)

        # The backend returns the new submission's ref; surface it so users can
        # look the submission up later (e.g. `kaggle competitions submission <ref>`).
        submission_ref = getattr(submit_result, "ref", None)
        if submission_ref:
            print("Submission ref: %s" % submission_ref)

        if not quiet and competition:
            # Bonus context: how many submissions are left today. Never fail
            # the submit over a limits-endpoint blip.
            try:
                limits = self.competition_get_submission_limits(competition)
                print(f"{limits.num_allowed_now} submissions remaining today.")
            except Exception:
                pass

        # Poll last: --wait can block for a long time, so run it only after the
        # immediate post-submit output (ref + remaining count) has been printed.
        if submission_ref and wait is not None:
            self._poll_submission(submission_ref, wait, poll_interval, quiet=quiet)

        return submit_result.message

    def get_submission(self, submission_ref: int) -> ApiSubmission:
        """Fetches a single competition submission by its numeric ref.

        Args:
            submission_ref (int): The numeric submission ref (printed by
                ``kaggle competitions submit``).

        Returns:
            ApiSubmission: The submission, including its scoring status and scores.
        """
        with self.build_kaggle_client() as kaggle:
            request = ApiGetSubmissionRequest()
            request.ref = int(submission_ref)
            return self.with_retry(kaggle.competitions.competition_api_client.get_submission)(request)

    def _poll_submission(self, submission_ref, wait, poll_interval, quiet=False):
        """Polls a submission until it finishes scoring or the wait times out.

        Reuses the shared adaptive-backoff (``_adaptive_sleep``) and retry
        (``with_retry``) infrastructure. A transient 404 immediately after
        submission (eventual consistency) is treated as PENDING while still
        inside the wait window rather than being surfaced as an error.

        Args:
            submission_ref: The numeric submission ref to poll.
            wait: 0 waits indefinitely; a positive value is a timeout in seconds.
            poll_interval: Maximum seconds between polls (adaptive up to this cap).
            quiet: Suppress per-poll status output (default is False).

        Returns:
            ApiSubmission: The submission once it reaches COMPLETE.

        Raises:
            ValueError: If the submission finishes in ERROR or the wait times out.
        """
        start_time = time.time()
        current_interval = min(self._ADAPTIVE_POLL_START, poll_interval)
        try:
            while True:
                try:
                    submission = self.get_submission(submission_ref)
                except HTTPError as e:
                    # A freshly created submission may not be immediately
                    # readable; keep waiting rather than failing.
                    if e.response is not None and e.response.status_code == 404:
                        submission = None
                    else:
                        raise

                status = submission.status if submission is not None else SubmissionStatus.PENDING

                if status == SubmissionStatus.COMPLETE:
                    if not quiet:
                        score = submission.public_score or "(not published)"
                        print("Submission scored. Public score: %s" % score)
                    return submission

                if status == SubmissionStatus.ERROR:
                    error = (submission.error_description or "").strip() or "No error message provided."
                    raise ValueError("Submission %s failed to score.\n  Error: %s" % (submission_ref, error))

                if not quiet:
                    print("Submission status: %s..." % status.name)

                if wait > 0 and (time.time() - start_time) > wait:
                    raise ValueError(
                        "Timed out after %ss waiting for submission %s to finish scoring.\n"
                        "Submission ref: %s\n"
                        "Check status with: kaggle competitions submission %s"
                        % (wait, submission_ref, submission_ref, submission_ref)
                    )

                current_interval = self._adaptive_sleep(current_interval, poll_interval)
        except KeyboardInterrupt:
            print(
                "\nStopped waiting for submission %s.\n"
                "Check status with: kaggle competitions submission %s" % (submission_ref, submission_ref)
            )
            raise

    def competition_submission_cli(self, submission_ref, submission_ref_opt=None):
        """Shows status and score for a single competition submission.

        Args:
            submission_ref: The numeric submission ref (printed by
                ``kaggle competitions submit``).
            submission_ref_opt: An alternative ref provided by the client.
        """
        submission_ref = submission_ref if submission_ref is not None else submission_ref_opt
        if submission_ref is None:
            raise ValueError("A submission ref must be specified")
        submission = self.get_submission(submission_ref)
        self._print_submission(submission)

    def _print_submission(self, submission: ApiSubmission) -> None:
        """Prints a single submission as an aligned, human-readable block."""
        status = submission.status.name if submission.status is not None else ""
        rows = [
            ("Submission Ref", submission.ref),
            ("Status", status),
        ]
        error = (submission.error_description or "").strip()
        if error:
            rows.append(("Error", error))
        rows += [
            ("Public Score", submission.public_score),
            ("Private Score", submission.private_score),
            ("Description", submission.description),
            ("Submission Date", submission.date),
        ]
        width = max(len(label) for label, _ in rows)
        for label, value in rows:
            display = "" if value is None else self.string(value)
            # A scoring error can span several lines; keep the rest aligned under the first.
            display = display.replace("\n", "\n" + " " * (width + 2))
            print("%-*s %s" % (width + 1, label + ":", display))

    def competition_download_submission(
        self, submission_id: int, path: Optional[str] = None, force: bool = False, quiet: bool = False
    ) -> None:
        """Downloads the submitted file for a single competition submission.

        Args:
            submission_id (int): The numeric submission id (printed by
                ``kaggle competitions submit`` or listed by
                ``kaggle competitions submissions <competition>``).
            path (Optional[str]): A path to download the file to.
            force (bool): Force the download if the file already exists (default False).
            quiet (bool): Suppress verbose output (default is False).

        Returns:
            None:
        """
        if path is None:
            effective_path = self.get_default_download_dir("competitions", "submissions")
        else:
            effective_path = path

        with self.build_kaggle_client() as kaggle:
            request = ApiDownloadSubmissionRequest()
            request.submission_id = int(submission_id)
            response = kaggle.competitions.competition_api_client.download_submission(request)
        url = response.url.split("?")[0]
        outfile = os.path.join(effective_path, url.split("/")[-1])

        if force or self.download_needed(response, outfile, quiet):
            self.download_file(response, outfile, kaggle.http_client(), quiet, not force)

    def competition_download_submission_cli(
        self, submission_id=None, submission_id_opt=None, path=None, force=False, quiet=False
    ):
        """CLI wrapper for competition_download_submission.

        Args:
            submission_id: The numeric submission id.
            submission_id_opt: An alternative id provided by the client.
            path: A path to download the file to.
            force: Force the download if the file already exists (default False).
            quiet: Suppress verbose output (default is False).
        """
        submission_id = submission_id if submission_id is not None else submission_id_opt
        if submission_id is None:
            raise ValueError("A submission id must be specified")
        self.competition_download_submission(submission_id, path, force, quiet)

    def competition_submissions(
        self,
        competition: str,
        group: SubmissionGroup = SubmissionGroup.SUBMISSION_GROUP_ALL,
        sort: SubmissionSortBy = SubmissionSortBy.SUBMISSION_SORT_BY_DATE,
        page_number: int = -1,
        page_token: str = "",
        page_size: int = 20,
    ) -> list[ApiSubmission | None] | None:
        """Gets the list of submissions for a competition.

        Args:
            competition (str): The name of the competition.
            group (SubmissionGroup): The submission group.
            sort (SubmissionSortBy): The sort-by option.
            page_number (int): The page number to show.
            page_token (str): The pageToken for pagination.
            page_size (int): The number of items per page.

        Returns:
            Union[listApiSubmission, None, None]:
        """
        response = self._list_submissions(competition, group, sort, page_number, page_token, page_size)
        result: list[ApiSubmission | None] | None = response.submissions
        return result

    def _list_submissions(
        self,
        competition: str,
        group: SubmissionGroup = SubmissionGroup.SUBMISSION_GROUP_ALL,
        sort: SubmissionSortBy = SubmissionSortBy.SUBMISSION_SORT_BY_DATE,
        page_number: int = -1,
        page_token: Optional[str] = "",
        page_size: Optional[int] = 20,
    ) -> ApiListSubmissionsResponse:
        """Gets one page of submissions for a competition, with the token for the next page.

        Takes the same arguments as competition_submissions, which returns only the submissions.

        Returns:
            ApiListSubmissionsResponse: the submissions and next_page_token, which is empty on the last page.
        """
        with self.build_kaggle_client() as kaggle:
            request = ApiListSubmissionsRequest()
            request.competition_name = competition
            request.group = group
            request.sort_by = sort
            self._set_paging(request, page_size, page_token, page_number)
            return kaggle.competitions.competition_api_client.list_submissions(request)

    def competition_submissions_cli(
        self,
        competition=None,
        competition_opt=None,
        csv_display=False,
        page=-1,
        page_token="",
        page_size=20,
        quiet=False,
        output_format=None,
    ):
        """A wrapper to competition_submission, will return either json or csv to the user.

        Args:
            competition: the name of the competition. If None, look to config
            competition_opt: an alternative competition option provided by cli
            csv_display: if True, print comma separated values
            page: page number
            page_token: token for pagination
            page_size: the number of items per page
            quiet: suppress verbose output (default is False)
            output_format: the output format to use
        """
        competition = competition or competition_opt
        if competition is None:
            competition = self.get_config_value(self.CONFIG_NAME_COMPETITION)
            if competition is not None and not quiet:
                print("Using competition: " + competition)

        if competition is None:
            raise ValueError("No competition specified")
        else:
            response = self._list_submissions(competition, page_number=page, page_token=page_token, page_size=page_size)
            if response.next_page_token:
                # CSV and JSON are parsed from stdout, so the token goes to stderr for those.
                is_table = self._get_output_format(csv_display, output_format) == OutputFormat.TABLE
                print(
                    "Next Page Token = {}".format(response.next_page_token),
                    file=sys.stdout if is_table else sys.stderr,
                )
            submissions = response.submissions
            if submissions:
                self.print_results(
                    submissions,
                    self.submission_fields,
                    csv_display=csv_display,
                    output_format=output_format,
                )
            else:
                print("No submissions found")

    def competition_get_submission_limits(self, competition_name: str) -> ApiSubmissionLimits:
        """Fetch the calling user's team's submission counts and remaining allowance.

        Args:
            competition_name (str): The competition name (slug).

        Returns:
            ApiSubmissionLimits: with num_today, num_total, num_allowed_now,
            limited_by_total. All zero if the user is not on a team yet.
        """
        with self.build_kaggle_client() as kaggle:
            request = ApiGetSubmissionLimitsRequest()
            request.competition_name = competition_name
            return kaggle.competitions.competition_api_client.get_submission_limits(request)

    def competition_get_submission_limits_cli(
        self,
        competition=None,
        competition_opt=None,
        json_output=False,
        quiet=False,
    ):
        """CLI wrapper for competition_get_submission_limits."""
        competition_name = competition or competition_opt
        if competition_name is None:
            competition_name = self.get_config_value(self.CONFIG_NAME_COMPETITION)
            if competition_name is not None and not quiet:
                print("Using competition: " + competition_name)
        if competition_name is None:
            raise ValueError("No competition specified")

        limits = self.competition_get_submission_limits(competition_name)
        if json_output:
            self.print_obj(limits)
        else:
            print(f"Submissions today: {limits.num_today}")
            print(f"Lifetime submissions: {limits.num_total}")
            suffix = " (limited by lifetime cap)" if limits.limited_by_total else ""
            print(f"Remaining today: {limits.num_allowed_now}{suffix}")

    def competition_list_files(
        self, competition: str, page_token: Optional[str] = None, page_size: int = 20
    ) -> ApiListDataFilesResponse:
        """Lists files for a competition.

        Args:
            competition (str): The name of the competition.
            page_token (Optional[str]): The page token for pagination.
            page_size (int): The number of items per page.

        Returns:
            ApiListDataFilesResponse:
        """
        with self.build_kaggle_client() as kaggle:
            request = ApiListDataFilesRequest()
            request.competition_name = competition
            self._set_paging(request, page_size, page_token)
            response: ApiListDataFilesResponse = kaggle.competitions.competition_api_client.list_data_files(request)
            for file in cast(Iterable[ApiDataFile], response.files):
                file.ref = file.name
            return response

    def competition_list_files_cli(
        self,
        competition,
        competition_opt=None,
        csv_display=False,
        page_token=None,
        page_size=20,
        quiet=False,
        output_format=None,
    ):
        """List files for a competition, if it exists.

        Args:
            competition: the name of the competition. If None, look to config
            competition_opt: an alternative competition option provided by cli
            csv_display: if True, print comma separated values
            page_token: the page token for pagination
            page_size: the number of items per page
            quiet: suppress verbose output (default is False)
            output_format: the output format to use
        """
        competition = competition or competition_opt
        if competition is None:
            competition = self.get_config_value(self.CONFIG_NAME_COMPETITION)
            if competition is not None and not quiet:
                print("Using competition: " + competition)

        if competition is None:
            raise ValueError("No competition specified")
        else:
            result = self.competition_list_files(competition, page_token, page_size)
            next_page_token = result.next_page_token
            if next_page_token:
                print("Next Page Token = {}".format(next_page_token))
            if result:
                self.print_results(
                    result.files,
                    self.competition_file_fields,
                    self.competition_file_labels,
                    csv_display=csv_display,
                    output_format=output_format,
                )
            else:
                print("No files found")

    def _download_selected_files(
        self,
        file_name: str,
        path: str,
        list_directory: Callable[[str, str], ApiDirectoryContent],
        get_file: Callable[[str], Response],
        http_client: Any,
        *,
        force: bool,
        quiet: bool,
        unzip: bool,
        exact: bool = False,
    ) -> bool:
        downloaded = False
        directory = ""
        outputs: set[str] = set()
        for name in _iter_download_files(file_name, list_directory):
            # A skipped download still holds an open response stream.
            with contextlib.closing(get_file(name)) as response:
                outfile = _resolve_download_path(path, name, response.request.url or "")
                if directory != os.path.dirname(outfile):
                    # The iterator finishes each directory before visiting its children.
                    directory = os.path.dirname(outfile)
                    outputs.clear()

                # A server wrapper for data.csv can collide with a genuine data.csv.zip.
                unwrap = unzip and _is_auto_compressed(outfile, name)
                target = outfile[: -len(".zip")] if unwrap else outfile
                if os.path.normcase(outfile) in outputs or os.path.normcase(target) in outputs:
                    raise ValueError(f"Cannot download '{name}': another file uses the same local path")
                outputs.add(os.path.normcase(target))

                if force or self.download_needed(response, outfile, quiet, exact=exact):
                    self.download_file(response, outfile, http_client, quiet, not force)
                    downloaded = True

            if unwrap:
                _extract_and_remove_zip(outfile, directory, unwrap_to=target)
        return downloaded

    def competition_download_file(
        self,
        competition: str,
        file_name: str,
        path: Optional[str] = None,
        force: bool = False,
        quiet: bool = False,
        unzip: bool = False,
    ) -> None:
        """Downloads a competition file or folder.

        Args:
            competition (str): The name of the competition.
            file_name (str): A file path or a folder ending in '/' to download recursively.
            path (Optional[str]): A path to download the file to.
            force (bool): Force the download if the file already exists (default False).
            quiet (bool): Suppress verbose output (default is False).
            unzip (bool): If True, extract the file from the zip archive the server wraps
                large files in, and delete the archive (default is False).

        Returns:
            None:
        """
        if path is None:
            effective_path = self.get_default_download_dir("competitions", competition)
        else:
            effective_path = path

        with self.build_kaggle_client() as kaggle:
            client = kaggle.competitions.competition_api_client

            def list_directory(directory: str, page_token: str) -> ApiDirectoryContent:
                request = ApiListDataTreeFilesRequest()
                request.competition_name = competition
                request.path = directory
                self._set_paging(request, 200, page_token)
                return client.list_data_tree_files(request)

            def get_file(name: str) -> Response:
                request = ApiDownloadDataFileRequest()
                request.competition_name = competition
                request.file_name = name
                return client.download_data_file(request)

            self._download_selected_files(
                file_name,
                effective_path,
                list_directory,
                get_file,
                kaggle.http_client(),
                force=force,
                quiet=quiet,
                unzip=unzip,
            )

    def competition_download_files(
        self,
        competition: str,
        path: Optional[str] = None,
        force: bool = False,
        quiet: bool = True,
        unzip: bool = False,
    ) -> None:
        """Downloads all competition files.

        Args:
            competition (str): The name of the competition.
            path (Optional[str]): A path to download the file to.
            force (bool): Force the download if the file already exists (default False).
            quiet (bool): Suppress verbose output (default is True).
            unzip (bool): If True, extract the downloaded archive and delete it. Competition
                data is served as a zip; a bundle served in any other format is left as is
                (default is False).

        Returns:
            None:
        """
        if path is None:
            effective_path = self.get_default_download_dir("competitions", competition)
        else:
            effective_path = path

        with self.build_kaggle_client() as kaggle:
            request = ApiDownloadDataFilesRequest()
            request.competition_name = competition
            response = kaggle.competitions.competition_api_client.download_data_files(request)
            url = response.url.split("?")[0]
            outfile = os.path.join(effective_path, competition + "." + url.split(".")[-1])

            if force or self.download_needed(response, outfile, quiet):
                self.download_file(response, outfile, kaggle.http_client(), quiet, not force)

        if unzip and outfile.endswith(".zip"):
            _extract_and_remove_zip(outfile, effective_path)

    def competition_download_cli(
        self, competition, competition_opt=None, file_name=None, path=None, force=False, quiet=False, unzip=False
    ):
        """Downloads competition files.

        Args:
            competition: The name of the competition.
            competition_opt: An alternative competition option provided by cli.
            file_name: A file path or a folder ending in '/' to download recursively.
            path: A path to download the file to.
            force: Force the download if the file already exists (default False).
            quiet: Suppress verbose output (default is False).
            unzip: Extract the downloaded archive and delete it (default is False).
        """
        competition = competition or competition_opt
        if competition is None:
            competition = self.get_config_value(self.CONFIG_NAME_COMPETITION)
            if competition is not None and not quiet:
                print("Using competition: " + competition)

        if competition is None:
            raise ValueError("No competition specified")
        else:
            if file_name is None:
                self.competition_download_files(competition, path, force, quiet, unzip)
            else:
                self.competition_download_file(competition, file_name, path, force, quiet, unzip)

    def competition_leaderboard_download(self, competition: str, path: str, quiet: bool = True) -> None:
        """Downloads a competition leaderboard.

        Args:
            competition (str): The name of the competition.
            path (str): A path to download the file to.
            quiet (bool): Suppress verbose output (default is True).

        Returns:
            None:
        """
        with self.build_kaggle_client() as kaggle:
            request = ApiDownloadLeaderboardRequest()
            request.competition_name = competition
            response = kaggle.competitions.competition_api_client.download_leaderboard(request)
        if path is None:
            effective_path = self.get_default_download_dir("competitions", competition)
        else:
            effective_path = path

        file_name = competition + ".zip"
        outfile = os.path.join(effective_path, file_name)
        self.download_file(response, outfile, kaggle.http_client(), quiet)

    def competition_leaderboard_view(
        self,
        competition: str,
        page_size: Optional[int] = 20,
        page_token: Optional[str] = None,
        public: bool = False,
    ) -> list[ApiLeaderboardSubmission | None] | None:
        """View a leaderboard based on a competition name.

        Args:
            competition (str): the competition name to view leadboard for
            page_size (Optional[int]): the number of items to show on a page
            page_token (Optional[str]): the page token for pagination
            public (bool): if True, return the public leaderboard instead of the
                final one. Only differs once a competition has concluded.

        Returns:
            Union[listApiLeaderboardSubmission, None, None]:
        """
        with self.build_kaggle_client() as kaggle:
            request = ApiGetLeaderboardRequest()
            request.competition_name = competition
            if public:
                request.override_public = True
            self._set_paging(request, page_size, page_token)
            response = kaggle.competitions.competition_api_client.get_leaderboard(request)
        if response.next_page_token:
            print("Next Page Token = {}".format(response.next_page_token))
        result: list[ApiLeaderboardSubmission | None] | None = response.submissions
        return result

    def competition_leaderboard_cli(
        self,
        competition,
        competition_opt=None,
        path=None,
        view=False,
        download=False,
        csv_display=False,
        quiet=False,
        page_size: Optional[int] = 20,
        page_token: Optional[str] = None,
        output_format=None,
        public=False,
    ):
        """A wrapper for competition_leaderbord_view that will print the results as a table or comma separated values.

        Args:
            competition (str): the competition name to view leadboard for
            competition_opt (str): an alternative competition option provided by cli
            path (Any): a path to download to, if download is True
            view (bool): if True, show the results in the terminal as csv or table
            download (bool): if True, download the entire leaderboard
            csv_display (bool): if True, print comma separated values instead of table
            quiet (bool): suppress verbose output (default is False)
            page_size (Optional[int]): the number of items to show on a page
            page_token (Optional[str]): the page token for pagination
            output_format (Optional[str]): the output format to use
            public (bool): if True, --show returns the public leaderboard instead of
                the final one. --download always returns the public leaderboard.
        """
        competition = competition or competition_opt
        if not view and not download:
            raise ValueError("Either --show or --download must be specified")

        if competition is None:
            competition = self.get_config_value(self.CONFIG_NAME_COMPETITION)
            if competition is not None and not quiet:
                print("Using competition: " + competition)

        if competition is None:
            raise ValueError("No competition specified")

        if download:
            self.competition_leaderboard_download(competition, path, quiet)

        if view:
            results = self.competition_leaderboard_view(competition, page_size, page_token, public)
            if results:
                self.print_results(
                    results,
                    self.competition_leaderboard_fields,
                    csv_display=csv_display,
                    output_format=output_format,
                )
            else:
                print("No results found")

    team_public_submission_fields = ["id", "dateSubmitted", "publicScore"]

    def competition_team_submissions(self, team_id: int):
        """List the public-safe submissions for a team.

        For simulation competitions this returns every active
        (leaderboard-eligible) submission for the team. For regular competitions
        it returns the single submission currently on the public leaderboard
        (or an empty list if the team has none).

        Args:
            team_id (int): The team ID (find these with
                "kaggle competitions leaderboard <competition> --show").

        Returns:
            list: A list of ApiPublicSubmission objects.
        """
        with self.build_kaggle_client() as kaggle:
            request = ApiListTeamPublicSubmissionsRequest()
            request.team_id = team_id
            response = kaggle.competitions.competition_api_client.list_team_public_submissions(request)
            return response.submissions

    def competition_team_submissions_cli(self, team_id, csv_display=False, quiet=False, output_format=None):
        """CLI wrapper for competition_team_submissions.

        Args:
            team_id (int): The team ID.
            csv_display (bool): If True, print CSV instead of table.
            quiet (bool): Suppress verbose output.
            output_format (Optional[str]): The output format to use.
        """
        submissions = self.competition_team_submissions(team_id)
        if not submissions:
            print("No submissions found")
            return
        self.print_results(
            submissions,
            self.team_public_submission_fields,
            csv_display=csv_display,
            output_format=output_format,
        )

    def competition_list_episodes(self, submission_id: int):
        """List episodes for a submission in a simulation competition.

        Args:
            submission_id (int): The submission ID to list episodes for.

        Returns:
            list: A list of ApiEpisode objects.
        """
        with self.build_kaggle_client() as kaggle:
            request = ApiListSubmissionEpisodesRequest()
            request.submission_id = submission_id
            response = kaggle.competitions.competition_api_client.list_submission_episodes(request)
            return response.episodes

    def competition_list_episodes_cli(self, submission_id, csv_display=False, quiet=False, output_format=None):
        """CLI wrapper for competition_list_episodes.

        Args:
            submission_id (int): The submission ID.
            csv_display (bool): If True, print CSV instead of table.
            quiet (bool): Suppress verbose output.
            output_format (Optional[str]): The output format to use.
        """
        episodes = self.competition_list_episodes(submission_id)
        if episodes:
            self.print_results(
                episodes,
                self.episode_fields,
                csv_display=csv_display,
                output_format=output_format,
            )
            if not quiet:
                print(
                    '\nUse "kaggle competitions replay <episode_id>" to download a replay, '
                    'or "kaggle competitions logs <episode_id> <agent_index>" for agent logs.'
                )
        else:
            print("No episodes found")

    def competition_episode_replay(self, episode_id: int, path: Optional[str] = None, quiet: bool = True):
        """Download the replay for an episode.

        Args:
            episode_id (int): The episode ID.
            path (Optional[str]): A path to download the file to.
            quiet (bool): Suppress verbose output.
        """
        with self.build_kaggle_client() as kaggle:
            request = ApiGetEpisodeReplayRequest()
            request.episode_id = episode_id
            response = kaggle.competitions.competition_api_client.get_episode_replay(request)
        if path is None:
            effective_path = os.getcwd()
        else:
            effective_path = path
        outfile = os.path.join(effective_path, f"episode-{episode_id}-replay.json")
        self.download_file(response, outfile, kaggle.http_client(), quiet)
        if not quiet:
            print(f"Replay downloaded to: {outfile}")

    def competition_episode_replay_cli(self, episode_id, path=None, quiet=False):
        """CLI wrapper for competition_episode_replay.

        Args:
            episode_id (int): The episode ID.
            path (Optional[str]): A path to download the file to.
            quiet (bool): Suppress verbose output.
        """
        self.competition_episode_replay(episode_id, path, quiet)

    def competition_episode_agent_logs(
        self, episode_id: int, agent_index: int, path: Optional[str] = None, quiet: bool = True
    ):
        """Download logs for a specific agent in an episode.

        Args:
            episode_id (int): The episode ID.
            agent_index (int): The agent index.
            path (Optional[str]): A path to download the file to.
            quiet (bool): Suppress verbose output.
        """
        with self.build_kaggle_client() as kaggle:
            request = ApiGetEpisodeAgentLogsRequest()
            request.episode_id = episode_id
            request.agent_index = agent_index
            response = kaggle.competitions.competition_api_client.get_episode_agent_logs(request)
        if path is None:
            effective_path = os.getcwd()
        else:
            effective_path = path
        outfile = os.path.join(effective_path, f"episode-{episode_id}-agent-{agent_index}-logs.json")
        self.download_file(response, outfile, kaggle.http_client(), quiet)
        if not quiet:
            print(f"Agent logs downloaded to: {outfile}")

    def competition_episode_agent_logs_cli(self, episode_id, agent_index, path=None, quiet=False):
        """CLI wrapper for competition_episode_agent_logs.

        Args:
            episode_id (int): The episode ID.
            agent_index (int): The agent index.
            path (Optional[str]): A path to download the file to.
            quiet (bool): Suppress verbose output.
        """
        self.competition_episode_agent_logs(episode_id, agent_index, path, quiet)

    def competition_list_pages(self, competition: str, page_name: Optional[str] = None):
        """List pages for a competition.

        Args:
            competition (str): The competition name.
            page_name (Optional[str]): Filter to a specific page by name.

        Returns:
            list: A list of ApiCompetitionPage objects.
        """
        with self.build_kaggle_client() as kaggle:
            request = ApiListCompetitionPagesRequest()
            request.competition_name = competition
            if page_name:
                request.page_name = page_name
            response = kaggle.competitions.competition_api_client.list_competition_pages(request)
            return response.pages

    def competition_list_pages_cli(
        self,
        competition=None,
        competition_opt=None,
        csv_display=False,
        quiet=False,
        content=False,
        page_name=None,
        output_format=None,
    ):
        """CLI wrapper for competition_list_pages.

        Args:
            competition: The competition name.
            competition_opt: An alternative competition option provided by cli.
            csv_display (bool): If True, print CSV instead of table.
            quiet (bool): Suppress verbose output.
            content (bool): If True, show full page content.
            page_name (Optional[str]): Filter to a specific page by name.
            output_format (Optional[str]): The output format to use.
        """
        competition = competition or competition_opt
        if competition is None:
            competition = self.get_config_value(self.CONFIG_NAME_COMPETITION)
            if competition is not None and not quiet:
                print("Using competition: " + competition)

        if competition is None:
            raise ValueError("No competition specified")

        pages = self.competition_list_pages(competition, page_name=page_name)
        if pages:
            fields = ["name", "content"] if content else self.competition_page_fields
            self.print_results(
                pages,
                fields,
                csv_display=csv_display,
                output_format=output_format,
            )
        else:
            print("No pages found")

    def competition_list_hosts(self, competition: str):
        """List hosts (users with host access) for a competition.

        Args:
            competition (str): The competition name (slug).

        Returns:
            list: A list of ApiCompetitionHost objects.
        """
        with self.build_kaggle_client() as kaggle:
            request = ApiListCompetitionHostsRequest()
            request.competition_name = competition
            response = kaggle.competitions.competition_api_client.list_competition_hosts(request)
            return response.hosts

    def competition_list_hosts_cli(
        self,
        competition=None,
        competition_opt=None,
        csv_display=False,
        quiet=False,
        output_format=None,
    ):
        """CLI wrapper for competition_list_hosts."""
        competition = competition or competition_opt
        if competition is None:
            competition = self.get_config_value(self.CONFIG_NAME_COMPETITION)
            if competition is not None and not quiet:
                print("Using competition: " + competition)
        if competition is None:
            raise ValueError("No competition specified")

        hosts = self.competition_list_hosts(competition)
        if hosts:
            self.print_results(
                hosts,
                self.competition_host_fields,
                csv_display=csv_display,
                output_format=output_format,
            )
        else:
            print("No hosts found")

    def competition_add_host(
        self,
        competition_name: str,
        user_name: str,
        no_confirm: bool = False,
    ) -> bool:
        """Grant host access on a competition to a Kaggle user.

        Args:
            competition_name (str): The competition name (slug).
            user_name (str): Kaggle user name (URL slug, e.g. 'kerneler') of the
                user to add as a host.
            no_confirm (bool): If True, skip the confirmation prompt.

        Returns:
            bool: True if the host was added, False if cancelled.
        """
        if not no_confirm:
            if not self.confirmation(f"add '{user_name}' as a host of competition '{competition_name}'"):
                print("Add host cancelled")
                return False

        with self.build_kaggle_client() as kaggle:
            request = ApiAddCompetitionHostRequest()
            request.competition_name = competition_name
            request.user_name = user_name
            kaggle.competitions.competition_api_client.add_competition_host(request)
        return True

    def competition_add_host_cli(
        self,
        competition=None,
        competition_opt=None,
        user_name=None,
        no_confirm=False,
        quiet=False,
    ):
        """CLI wrapper for competition_add_host."""
        competition_name = competition or competition_opt
        if competition_name is None:
            competition_name = self.get_config_value(self.CONFIG_NAME_COMPETITION)
            if competition_name is not None and not quiet:
                print("Using competition: " + competition_name)
        if competition_name is None:
            raise ValueError("No competition specified")
        if not user_name:
            raise ValueError("--user is required")

        if self.competition_add_host(competition_name, user_name, no_confirm=no_confirm):
            print(f"User '{user_name}' added as a host of competition '{competition_name}'.")

    def competition_create_page(
        self,
        competition_name: str,
        page_name: str,
        content_path: str,
        mime_type: Optional[str] = None,
        post_title: Optional[str] = None,
        publish: bool = False,
    ) -> ApiCompetitionPage:
        """Create a new page on a competition you host.

        Args:
            competition_name (str): The competition name (slug).
            page_name (str): Page name (e.g. "description", "rules", "evaluation").
            content_path (str): Path to a file whose contents become the page body.
            mime_type (Optional[str]): MIME type of the content. Defaults to "text/html"
                server-side if omitted.
            post_title (Optional[str]): Title shown above the content. Defaults to
                ``page_name`` server-side if omitted.
            publish (bool): If True, publish the page immediately (default: staged
                as unpublished).

        Returns:
            ApiCompetitionPage: the created page.
        """
        if not os.path.isfile(content_path):
            raise ValueError("Content file not found: " + content_path)
        with open(content_path, "r", encoding="utf-8") as f:
            content = f.read()

        page = ApiCompetitionPage()
        page.name = page_name
        page.content = content
        if mime_type is not None:
            page.mime_type = mime_type
        if post_title is not None:
            page.post_title = post_title
        page.is_published = publish

        with self.build_kaggle_client() as kaggle:
            request = ApiCreateCompetitionPageRequest()
            request.competition_name = competition_name
            request.page = page
            return kaggle.competitions.competition_api_client.create_competition_page(request)

    def competition_create_page_cli(
        self,
        competition=None,
        competition_opt=None,
        page_name=None,
        file_path=None,
        mime_type=None,
        post_title=None,
        publish=False,
        quiet=False,
    ):
        """CLI wrapper for competition_create_page."""
        competition_name = competition or competition_opt
        if competition_name is None:
            competition_name = self.get_config_value(self.CONFIG_NAME_COMPETITION)
            if competition_name is not None and not quiet:
                print("Using competition: " + competition_name)
        if competition_name is None:
            raise ValueError("No competition specified")
        if not page_name:
            raise ValueError("--page-name is required")
        if not file_path:
            raise ValueError("-f/--file is required")

        page = self.competition_create_page(
            competition_name=competition_name,
            page_name=page_name,
            content_path=file_path,
            mime_type=mime_type,
            post_title=post_title,
            publish=publish,
        )
        status = "published" if page.is_published else "staged (unpublished)"
        print(f'Page "{page.name}" created on competition "{competition_name}" — {status}.')

    def competition_update_page(
        self,
        competition_name: str,
        page_name: str,
        content_path: Optional[str] = None,
        new_name: Optional[str] = None,
        mime_type: Optional[str] = None,
        post_title: Optional[str] = None,
        is_published: Optional[bool] = None,
    ) -> ApiCompetitionPage:
        """Update fields on an existing competition page.

        Only fields supplied here are sent to the server (the FieldMask is built
        from which arguments are non-None). Pass ``new_name`` to rename the page.

        Args:
            competition_name (str): The competition name (slug).
            page_name (str): Current page name (identifier).
            content_path (Optional[str]): Path to a file whose contents become
                the new page body.
            new_name (Optional[str]): New page name (renames the page).
            mime_type (Optional[str]): New MIME type for the content.
            post_title (Optional[str]): New title shown above the content.
            is_published (Optional[bool]): True publishes the page, False
                unpublishes it.

        Returns:
            ApiCompetitionPage: the updated page.
        """
        page = ApiCompetitionPage()
        paths: List[str] = []

        if content_path is not None:
            if not os.path.isfile(content_path):
                raise ValueError("Content file not found: " + content_path)
            with open(content_path, "r", encoding="utf-8") as f:
                page.content = f.read()
            paths.append("content")
        if new_name is not None:
            page.name = new_name
            paths.append("name")
        if mime_type is not None:
            page.mime_type = mime_type
            paths.append("mime_type")
        if post_title is not None:
            page.post_title = post_title
            paths.append("post_title")
        if is_published is not None:
            page.is_published = is_published
            paths.append("is_published")

        if not paths:
            raise ValueError(
                "Nothing to update — pass at least one of -f, --new-name, "
                "--mime-type, --post-title, --publish/--unpublish."
            )

        with self.build_kaggle_client() as kaggle:
            request = ApiUpdateCompetitionPageRequest()
            request.competition_name = competition_name
            request.page_name = page_name
            request.page = page
            request.update_mask = field_mask_pb2.FieldMask(paths=paths)
            return kaggle.competitions.competition_api_client.update_competition_page(request)

    def competition_update_page_cli(
        self,
        competition=None,
        competition_opt=None,
        page_name=None,
        file_path=None,
        new_name=None,
        mime_type=None,
        post_title=None,
        publish=False,
        unpublish=False,
        quiet=False,
    ):
        """CLI wrapper for competition_update_page."""
        competition_name = competition or competition_opt
        if competition_name is None:
            competition_name = self.get_config_value(self.CONFIG_NAME_COMPETITION)
            if competition_name is not None and not quiet:
                print("Using competition: " + competition_name)
        if competition_name is None:
            raise ValueError("No competition specified")
        if not page_name:
            raise ValueError("--page-name is required")
        if publish and unpublish:
            raise ValueError("--publish and --unpublish are mutually exclusive")

        is_published: Optional[bool] = None
        if publish:
            is_published = True
        elif unpublish:
            is_published = False

        page = self.competition_update_page(
            competition_name=competition_name,
            page_name=page_name,
            content_path=file_path,
            new_name=new_name,
            mime_type=mime_type,
            post_title=post_title,
            is_published=is_published,
        )
        print(f'Page "{page.name}" updated on competition "{competition_name}".')

    def competition_delete_page(
        self,
        competition_name: str,
        page_name: str,
        no_confirm: bool = False,
    ) -> bool:
        """Delete a page from a competition you host.

        Args:
            competition_name (str): The competition name (slug).
            page_name (str): Name of the page to delete.
            no_confirm (bool): If True, skip the confirmation prompt.

        Returns:
            bool: True if deleted, False if cancelled.
        """
        if not no_confirm:
            if not self.confirmation(f"delete the page '{page_name}' from competition '{competition_name}'"):
                print("Deletion cancelled")
                return False

        with self.build_kaggle_client() as kaggle:
            request = ApiDeleteCompetitionPageRequest()
            request.competition_name = competition_name
            request.page_name = page_name
            kaggle.competitions.competition_api_client.delete_competition_page(request)
        return True

    def competition_delete_page_cli(
        self,
        competition=None,
        competition_opt=None,
        page_name=None,
        no_confirm=False,
        quiet=False,
    ):
        """CLI wrapper for competition_delete_page."""
        competition_name = competition or competition_opt
        if competition_name is None:
            competition_name = self.get_config_value(self.CONFIG_NAME_COMPETITION)
            if competition_name is not None and not quiet:
                print("Using competition: " + competition_name)
        if competition_name is None:
            raise ValueError("No competition specified")
        if not page_name:
            raise ValueError("--page-name is required")

        if self.competition_delete_page(competition_name, page_name, no_confirm=no_confirm):
            print(f'Page "{page_name}" deleted from competition "{competition_name}".')

    _COMPETITION_SETTINGS_GROUPS = [
        (
            "General",
            [
                "title",
                "brief_description",
                "competition_name",
                "host_segment",
                "organization_id",
                "rules_required",
                "publicly_cloneable",
                "has_scripts",
            ],
        ),
        (
            "Access & Teams",
            [
                "requires_identity_verification",
                "enable_team_files",
                "team_file_deadline",
            ],
        ),
        (
            "Key Dates",
            [
                "deadline",
                "team_merger_explicit_deadline",
                "prohibit_new_entrants_explicit_deadline",
                "kernels_publishing_disabled_deadline",
                "disable_submissions",
                "public_leaderboard_disclaimer_message",
            ],
        ),
        (
            "Submissions & Leaderboard",
            [
                "has_leaderboard",
                "disable_leaderboard_prize_indicator",
                "withold_final_leaderboard_until_it_has_been_verified",
                "final_leaderboard_has_been_verified",
                "final_leaderboard_disclaimer_message",
            ],
        ),
        (
            "Code Competition",
            [
                "only_allow_kernel_submissions",
                "uses_synchronous_reruns",
                "max_cpu_runtime_minutes",
                "max_gpu_runtime_minutes",
                "rerun_override_kernel_id",
                "gateway_kernel_id",
                "rerun_max_stagger_minutes",
            ],
        ),
        (
            "Hosts",
            [
                "directly_responsible_user_id",
            ],
        ),
    ]

    def competition_get_settings(self, competition_name: str) -> CompetitionSettings:
        """Fetch the unified settings blob for a competition you host.

        Args:
            competition_name (str): The competition name (slug).

        Returns:
            CompetitionSettings: the current settings.
        """
        with self.build_kaggle_client() as kaggle:
            request = ApiGetCompetitionSettingsRequest()
            request.competition_name = competition_name
            return kaggle.competitions.competition_api_client.get_competition_settings(request)

    def competition_get_settings_cli(
        self,
        competition=None,
        competition_opt=None,
        json_output=False,
        quiet=False,
    ):
        """CLI wrapper for competition_get_settings."""
        competition_name = competition or competition_opt
        if competition_name is None:
            competition_name = self.get_config_value(self.CONFIG_NAME_COMPETITION)
            if competition_name is not None and not quiet:
                print("Using competition: " + competition_name)
        if competition_name is None:
            raise ValueError("No competition specified")

        settings = self.competition_get_settings(competition_name)
        if json_output:
            self.print_obj(settings)
        else:
            self._print_competition_settings(settings)

    def _print_competition_settings(self, settings: CompetitionSettings) -> None:
        """Print settings grouped by UI section, skipping fields left at their default."""
        printed_any = False
        for group_title, field_names in self._COMPETITION_SETTINGS_GROUPS:
            rows = []
            for name in field_names:
                value = getattr(settings, name, None)
                formatted = self._format_setting_value(value)
                if formatted is None:
                    continue
                rows.append((name, formatted))
            if not rows:
                continue
            if printed_any:
                print("")
            printed_any = True
            print(f"[{group_title}]")
            for name, formatted in rows:
                print(f"  {name}: {formatted}")
        if not printed_any:
            print("(no settings set)")

    @staticmethod
    def _format_setting_value(value) -> Optional[str]:
        """Return a display string for a settings value, or None to skip it."""
        if value is None:
            return None
        if isinstance(value, bool):
            return "true" if value else None
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if value == 0:
                return None
            return str(value)
        if isinstance(value, str):
            if value == "":
                return None
            return value
        if isinstance(value, datetime):
            return value.isoformat()
        name = getattr(value, "name", None)
        if name is not None:
            if name.endswith("_UNSPECIFIED"):
                return None
            return name
        return str(value)

    def competition_update_settings(
        self,
        competition_name: str,
        updates: Dict[str, Any],
    ) -> CompetitionSettings:
        """Update selected fields on a competition's unified settings.

        Args:
            competition_name (str): The competition name (slug).
            updates (Dict[str, Any]): Field name → new value. Keys may be
                snake_case (matches SDK) or camelCase (matches JSON). Only
                the fields present here are sent; the server's FieldMask is
                derived from the keys.

        Returns:
            CompetitionSettings: the settings blob returned by the server.
        """
        if not updates:
            raise ValueError("No settings to update — the input file has no fields.")

        field_map = self._competition_settings_field_map()
        settings = CompetitionSettings()
        paths: List[str] = []
        for raw_key, raw_value in updates.items():
            key = self._normalize_setting_key(raw_key, field_map)
            if key is None:
                raise ValueError(f"Unknown competition setting: {raw_key!r}")
            _, field_type = field_map[key]
            coerced = self._coerce_setting_value(key, field_type, raw_value)
            setattr(settings, key, coerced)
            paths.append(key)

        with self.build_kaggle_client() as kaggle:
            request = ApiUpdateCompetitionSettingsRequest()
            request.competition_name = competition_name
            request.settings = settings
            request.update_mask = field_mask_pb2.FieldMask(paths=paths)
            return kaggle.competitions.competition_api_client.update_competition_settings(request)

    def competition_update_settings_cli(
        self,
        competition=None,
        competition_opt=None,
        file_path=None,
        json_output=False,
        quiet=False,
    ):
        """CLI wrapper for competition_update_settings."""
        competition_name = competition or competition_opt
        if competition_name is None:
            competition_name = self.get_config_value(self.CONFIG_NAME_COMPETITION)
            if competition_name is not None and not quiet:
                print("Using competition: " + competition_name)
        if competition_name is None:
            raise ValueError("No competition specified")
        if not file_path:
            raise ValueError("--from-file is required")

        updates = self._load_settings_file(file_path)
        settings = self.competition_update_settings(competition_name, updates)
        if not quiet:
            print(f'Settings updated on competition "{competition_name}" ({len(updates)} field(s)).')
        if json_output:
            self.print_obj(settings)
        else:
            self._print_competition_settings(settings)

    @staticmethod
    def _load_settings_file(file_path: str) -> Dict[str, Any]:
        """Load a settings update payload from a JSON or YAML file."""
        if not os.path.isfile(file_path):
            raise ValueError(f"Settings file not found: {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            raw = f.read()
        lower = file_path.lower()
        try:
            if lower.endswith((".yaml", ".yml")):
                import yaml  # transitive via jupytext

                data = yaml.safe_load(raw)
            else:
                data = json.loads(raw)
        except Exception as e:
            raise ValueError(f"Failed to parse settings file {file_path}: {e}") from e
        if data is None:
            raise ValueError(f"Settings file {file_path} is empty.")
        if not isinstance(data, dict):
            raise ValueError(f"Settings file {file_path} must contain a mapping at the top level.")
        return data

    @staticmethod
    def _competition_settings_field_map() -> Dict[str, Any]:
        """Return {snake_case_name: (json_name, python_type)} for CompetitionSettings."""
        return {meta.field_name: (meta.json_name, meta.field_type) for meta in CompetitionSettings._fields}

    @staticmethod
    def _normalize_setting_key(key: str, field_map: Dict[str, Any]) -> Optional[str]:
        """Resolve a user-supplied key (snake or camel) to the snake_case field name."""
        if not isinstance(key, str):
            return None
        if key in field_map:
            return key
        for snake, (json_name, _) in field_map.items():
            if key == json_name:
                return snake
        return None

    @staticmethod
    def _coerce_setting_value(field_name: str, field_type: type, value: Any) -> Any:
        """Convert a raw JSON/YAML value into the type CompetitionSettings expects."""
        if value is None:
            return None
        if field_type is bool:
            if isinstance(value, bool):
                return value
            raise ValueError(f"Field {field_name!r} expects a bool, got {type(value).__name__}")
        if field_type is int:
            if isinstance(value, bool):
                raise ValueError(f"Field {field_name!r} expects an int, got bool")
            if isinstance(value, int):
                return value
            raise ValueError(f"Field {field_name!r} expects an int, got {type(value).__name__}")
        if field_type is float:
            if isinstance(value, bool):
                raise ValueError(f"Field {field_name!r} expects a float, got bool")
            if isinstance(value, (int, float)):
                return float(value)
            raise ValueError(f"Field {field_name!r} expects a number, got {type(value).__name__}")
        if field_type is str:
            if isinstance(value, str):
                return value
            raise ValueError(f"Field {field_name!r} expects a string, got {type(value).__name__}")
        if field_type is datetime:
            if isinstance(value, datetime):
                return value
            if isinstance(value, str):
                iso = value.replace("Z", "+00:00")
                try:
                    return datetime.fromisoformat(iso)
                except ValueError as e:
                    raise ValueError(f"Field {field_name!r} expects an ISO-8601 datetime, got {value!r}") from e
            raise ValueError(f"Field {field_name!r} expects a datetime string, got {type(value).__name__}")
        # Enum types (HostSegment, PubliclyCloneable, etc.)
        if isinstance(field_type, EnumMeta):
            if isinstance(value, field_type):
                return value
            if not isinstance(value, str):
                raise ValueError(
                    f"Field {field_name!r} expects a {field_type.__name__} name, got {type(value).__name__}"
                )
            try:
                return field_type[value]
            except KeyError:
                pass
            snake = re.sub(r"(?<!^)(?=[A-Z])", "_", field_type.__name__).upper()
            candidate = f"{snake}_{value.upper()}"
            try:
                return field_type[candidate]
            except KeyError as e:
                allowed = [n for n in field_type.__members__ if not n.endswith("_UNSPECIFIED")]
                raise ValueError(
                    f"Field {field_name!r} value {value!r} is not a valid {field_type.__name__}. "
                    f"Allowed: {', '.join(allowed)}"
                ) from e
        raise ValueError(f"Field {field_name!r} has unsupported type {field_type!r}")

    def competition_data_update(
        self,
        competition_name: str,
        path: str,
        version_notes: str,
        rerun: bool = False,
        quiet: bool = False,
        include_hidden: bool = False,
        ignore_patterns: Optional[List[str]] = None,
    ) -> ApiCreateCompetitionDataResponse:
        """Update (version) the data files for a competition you host.

        Uploads the files at ``path`` via the blob-upload pipeline and sends
        a CreateCompetitionData request bundling the resulting tokens. Each
        update replaces the prior version's file set in full.

        - If ``path`` is a single file (e.g. a pre-packed .zip or .tar), it is
          uploaded as-is; the file's basename becomes its entry name.
        - If ``path`` is a directory, it is walked recursively — every file
          becomes its own upload with the path relative to ``path`` preserved
          in the API's ``name`` field (e.g. ``train/images/img1.jpg``).
          Sub-directories are always traversed. Hidden entries (names starting
          with ``.``, including ``.DS_Store`` / ``.git`` / ``.gitignore``) are
          skipped by default; pass ``include_hidden=True`` to upload them too.

        Args:
            competition_name (str): The competition name (slug).
            path (str): Path to a directory or a single archive file.
            version_notes (str): Notes describing this version (required).
            rerun (bool): If True, update the RERUN databundle (private
                host-only data used during rerun scoring).
            quiet (bool): Suppress per-file upload progress lines.
            include_hidden (bool): If True, upload hidden files and traverse
                hidden sub-directories. Default False.
            ignore_patterns (Optional[List[str]]): Patterns of files/dirs to ignore.

        Returns:
            ApiCreateCompetitionDataResponse: url, databundle_id,
            databundle_version_id of the new version.
        """
        if not version_notes or not version_notes.strip():
            raise ValueError("--message/-m version notes are required")
        if not os.path.exists(path):
            raise ValueError("Invalid path: " + path)

        # Collect (relative_name, full_path) tuples first so we can validate
        # and then upload deterministically.
        uploads: List[Tuple[str, str]] = []
        if os.path.isfile(path):
            uploads.append((os.path.basename(path), path))
        else:
            patterns = (ignore_patterns or []) if include_hidden else DEFAULT_IGNORE_PATTERNS + (ignore_patterns or [])

            for dirpath, dirnames, filenames in os.walk(path):
                if not include_hidden:
                    # Prune hidden sub-directories in place so os.walk skips them.
                    dirnames[:] = [d for d in dirnames if not d.startswith(".")]
                    filenames = [n for n in filenames if not n.startswith(".")]

                # Prune by ignore_patterns
                pruned_dirnames = []
                for d in dirnames:
                    full_dir_path = os.path.join(dirpath, d)
                    rel_dir_path = os.path.relpath(full_dir_path, path)
                    if not should_ignore(rel_dir_path, is_dir=True, patterns=patterns):
                        pruned_dirnames.append(d)
                dirnames[:] = pruned_dirnames

                pruned_filenames = []
                for f in filenames:
                    full_file_path = os.path.join(dirpath, f)
                    rel_file_path = os.path.relpath(full_file_path, path)
                    if not should_ignore(rel_file_path, is_dir=False, patterns=patterns):
                        pruned_filenames.append(f)
                filenames = pruned_filenames

                for name in filenames:
                    full = os.path.join(dirpath, name)
                    rel = os.path.relpath(full, path).replace(os.sep, "/")
                    uploads.append((rel, full))
            uploads.sort()

        if not uploads:
            raise ValueError(f"No files found under {path} to upload")

        files: List[ApiCompetitionDataFile] = []
        # DATASET routes uploads through the DATASET_VERSION_FILES_V2 bucket,
        # which is the same bucket the host wizard's CompetitionDataUploader
        # panel uses. CreateCompetitionData reads blobs from that bucket.
        with ResumableUploadContext() as upload_context:
            for rel_name, full_path in uploads:
                upload_file = self._upload_file(
                    rel_name,
                    full_path,
                    ApiBlobType.DATASET,
                    upload_context,
                    quiet,
                    resources=None,
                )
                if upload_file is not None:
                    f = ApiCompetitionDataFile()
                    f.name = rel_name
                    f.token = upload_file.token
                    files.append(f)

        if not files:
            raise ValueError("All file uploads failed; nothing to update")

        with self.build_kaggle_client() as kaggle:
            request = ApiCreateCompetitionDataRequest()
            request.competition_name = competition_name
            request.version_notes = version_notes
            request.files = files
            if rerun:
                request.competition_databundle_type = CompetitionDatabundleType.COMPETITION_DATABUNDLE_TYPE_RERUN
            return kaggle.competitions.competition_api_client.create_competition_data(request)

    def competition_data_update_cli(
        self,
        competition=None,
        competition_opt=None,
        path=None,
        version_notes=None,
        rerun=False,
        quiet=False,
        include_hidden=False,
        ignore_patterns=None,
    ):
        """CLI wrapper for competition_data_update."""
        competition_name = competition or competition_opt
        if competition_name is None:
            competition_name = self.get_config_value(self.CONFIG_NAME_COMPETITION)
            if competition_name is not None and not quiet:
                print("Using competition: " + competition_name)
        if competition_name is None:
            raise ValueError("No competition specified")
        if not path:
            raise ValueError("-p/--path is required (folder or archive file)")
        if not version_notes:
            raise ValueError("-m/--message version notes are required")

        response = self.competition_data_update(
            competition_name=competition_name,
            path=path,
            version_notes=version_notes,
            rerun=rerun,
            quiet=quiet,
            include_hidden=include_hidden,
            ignore_patterns=ignore_patterns,
        )
        print(f'New data version created for "{competition_name}": {response.url}')

    def competition_create_solution(self, competition_name: str, path: str, quiet: bool = False) -> None:
        """Upload the private solution CSV for a competition you host.

        The file is uploaded via the public blob-upload pipeline with
        ApiBlobType.COMPETITION_SOLUTION — the backend routes this straight
        to the CompetitionSolutions bucket instead of the general InboxFiles
        bucket, so the source blob doesn't linger after CreateCompetitionSolution
        moves it into the raw-solution slot. After this call, poll
        ``competition_get_solution_status`` until ``ready`` flips true (or
        ``setup_error`` is populated) before submissions can be scored.

        Args:
            competition_name (str): The competition name (slug).
            path (str): Path to a single CSV file. The CSV must have the same
                shape as a submission file.
            quiet (bool): Suppress per-file upload progress lines.
        """
        if not os.path.exists(path):
            raise ValueError("Invalid path: " + path)
        if not os.path.isfile(path):
            raise ValueError("Solution must be a single CSV file, not a directory: " + path)

        with ResumableUploadContext() as upload_context:
            upload_file = self._upload_file(
                os.path.basename(path),
                path,
                ApiBlobType.COMPETITION_SOLUTION,
                upload_context,
                quiet,
                resources=None,
            )
            if upload_file is None:
                raise ValueError("Solution file upload failed")

        with self.build_kaggle_client() as kaggle:
            request = ApiCreateCompetitionSolutionRequest()
            request.competition_name = competition_name
            request.blob_token = upload_file.token
            kaggle.competitions.competition_api_client.create_competition_solution(request)

    def competition_create_solution_cli(
        self,
        competition=None,
        competition_opt=None,
        path=None,
        quiet=False,
    ):
        """CLI wrapper for competition_create_solution."""
        competition_name = competition or competition_opt
        if competition_name is None:
            competition_name = self.get_config_value(self.CONFIG_NAME_COMPETITION)
            if competition_name is not None and not quiet:
                print("Using competition: " + competition_name)
        if competition_name is None:
            raise ValueError("No competition specified")
        if not path:
            raise ValueError("-p/--path is required")

        self.competition_create_solution(competition_name=competition_name, path=path, quiet=quiet)
        print(
            f'Solution uploaded for "{competition_name}". '
            f"Run 'kaggle competitions solution status {competition_name}' to check readiness."
        )

    def competition_get_solution_status(self, competition_name: str) -> ApiCompetitionSolutionStatus:
        """Fetch the solution-setup status for a competition you host.

        Args:
            competition_name (str): The competition name (slug).

        Returns:
            ApiCompetitionSolutionStatus: current setup state, including a
            ``ready`` flag and any ``setup_error`` reported by preprocessing.
        """
        with self.build_kaggle_client() as kaggle:
            request = ApiGetCompetitionSolutionStatusRequest()
            request.competition_name = competition_name
            return kaggle.competitions.competition_api_client.get_competition_solution_status(request)

    def competition_get_solution_status_cli(
        self,
        competition=None,
        competition_opt=None,
        json_output=False,
        quiet=False,
    ):
        """CLI wrapper for competition_get_solution_status."""
        competition_name = competition or competition_opt
        if competition_name is None:
            competition_name = self.get_config_value(self.CONFIG_NAME_COMPETITION)
            if competition_name is not None and not quiet:
                print("Using competition: " + competition_name)
        if competition_name is None:
            raise ValueError("No competition specified")

        status = self.competition_get_solution_status(competition_name)
        if json_output:
            self.print_obj(status)
        else:
            self._print_competition_solution_status(status)

    def _print_competition_solution_status(self, status: ApiCompetitionSolutionStatus) -> None:
        """Print a compact human view of a solution status."""
        if status.setup_error:
            print("Ready: false (setup failed)")
            print(f"Setup error: {status.setup_error}")
        else:
            print(f"Ready: {'true' if status.ready else 'false'}")
        if status.kernels_metric:
            print("Kernels metric: true")
        if status.row_id_column_name:
            print(f"Row ID column: {status.row_id_column_name}")
        info = status.solution_info
        if info is not None and (info.file_name or info.file_size_bytes or info.upload_date):
            parts = []
            if info.file_name:
                parts.append(info.file_name)
            if info.file_size_bytes:
                parts.append(File.get_size(info.file_size_bytes))
            if info.upload_date:
                parts.append(f"uploaded {info.upload_date.isoformat()}")
            print("Solution file: " + " — ".join(parts))
            row_bits = []
            if info.total_rows:
                row_bits.append(f"total={info.total_rows}")
            if info.public_rows:
                row_bits.append(f"public={info.public_rows}")
            if info.private_rows:
                row_bits.append(f"private={info.private_rows}")
            if row_bits:
                print("  " + ", ".join(row_bits))
        if status.column_mapping:
            print("Column mapping:")
            for metric_col, csv_col in status.column_mapping.items():
                print(f"  {metric_col} -> {csv_col}")
        if status.required_metric_columns:
            print("Required columns:")
            for col in status.required_metric_columns:
                if col is None:
                    continue
                print(f"  {col.name} ({col.data_type})")

    def competition_launch(self, competition_name: str, future_time: Optional[datetime] = None) -> None:
        """Launch a competition you host, optionally at a future UTC time.

        Args:
            competition_name (str): The competition name (slug).
            future_time (Optional[datetime]): If set, schedule launch for this UTC
                instant. If omitted, launch immediately.
        """
        with self.build_kaggle_client() as kaggle:
            request = ApiLaunchCompetitionRequest()
            request.competition_name = competition_name
            if future_time is not None:
                request.future_time = future_time
            kaggle.competitions.competition_api_client.launch_competition(request)

    def competition_launch_cli(
        self,
        competition=None,
        competition_opt=None,
        at=None,
        quiet=False,
    ):
        """CLI wrapper for competition_launch."""
        competition_name = competition or competition_opt
        if competition_name is None:
            competition_name = self.get_config_value(self.CONFIG_NAME_COMPETITION)
            if competition_name is not None and not quiet:
                print("Using competition: " + competition_name)
        if competition_name is None:
            raise ValueError("No competition specified")

        future_time = None
        if at:
            try:
                parsed = datetime.fromisoformat(at.rstrip("Z"))
            except ValueError as exc:
                raise ValueError(f"Invalid --at value '{at}'. Use ISO-8601 UTC (e.g. 2027-01-01T00:00:00Z).") from exc
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            future_time = parsed

        self.competition_launch(competition_name=competition_name, future_time=future_time)
        if future_time is not None:
            print(f'Competition "{competition_name}" scheduled to launch at {future_time.isoformat()}.')
        else:
            print(f'Competition "{competition_name}" launched.')

    def competition_initialize(self, folder: str) -> str:
        """Initialize a folder with a competition-metadata.json template.

        Args:
            folder (str): Folder in which to write the template.

        Returns:
            str: Path to the written metadata file.
        """
        if not os.path.isdir(folder):
            raise ValueError("Invalid folder: " + folder)

        meta_data = {
            "title": "INSERT_TITLE_HERE",
            "slug": "INSERT_SLUG_HERE",
            "briefDescription": "INSERT_BRIEF_DESCRIPTION_HERE",
            "privacy": "PUBLIC",
            "disableKernels": False,
            "hackathon": False,
            "cloneCompetitionId": None,
            "cloneExcludeCompetitionData": None,
            "clonePageNames": None,
            "licenseId": None,
            "organizationId": None,
            "numPrizes": None,
            "restrictLinkToEmailList": None,
            "reward": None,
        }
        meta_file = os.path.join(folder, self.COMPETITION_METADATA_FILE)
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(meta_data, f, indent=2)

        print("Competition metadata template written to: " + meta_file)
        return meta_file

    def competition_initialize_cli(self, folder=None):
        folder = folder or os.getcwd()
        self.competition_initialize(folder)

    def competition_create_new(self, folder: str) -> ApiCreateCompetitionResponse:
        """Create a new competition from ``competition-metadata.json`` in ``folder``.

        Args:
            folder (str): Folder containing competition-metadata.json.

        Returns:
            ApiCreateCompetitionResponse: with id, ref, url of the new competition.
        """
        if not os.path.isdir(folder):
            raise ValueError("Invalid folder: " + folder)

        meta_file = os.path.join(folder, self.COMPETITION_METADATA_FILE)
        if not os.path.isfile(meta_file):
            raise ValueError("Metadata file not found: " + self.COMPETITION_METADATA_FILE)

        with open(meta_file, encoding="utf-8-sig") as f:
            meta = _load_metadata_json(f)

        title = cast(str, self.get_or_fail(meta, "title"))
        slug = cast(str, self.get_or_fail(meta, "slug"))
        brief_description = cast(str, self.get_or_fail(meta, "briefDescription"))
        privacy_str = cast(str, self.get_or_fail(meta, "privacy"))

        if title == "INSERT_TITLE_HERE":
            raise ValueError("Default title detected, please update competition-metadata.json before creating")
        if slug == "INSERT_SLUG_HERE":
            raise ValueError("Default slug detected, please update competition-metadata.json before creating")
        if brief_description == "INSERT_BRIEF_DESCRIPTION_HERE":
            raise ValueError(
                "Default briefDescription detected, please update competition-metadata.json before creating"
            )

        try:
            privacy = CompetitionPrivacy[privacy_str.upper()]
        except KeyError as exc:
            valid = [n for n in CompetitionPrivacy.__members__ if n != "COMPETITION_PRIVACY_UNSPECIFIED"]
            raise ValueError(f"Invalid privacy '{privacy_str}'. Valid: {', '.join(valid)}") from exc

        request = ApiCreateCompetitionRequest()
        request.title = title
        request.slug = slug
        request.brief_description = brief_description
        request.privacy = privacy

        if meta.get("disableKernels") is not None:
            request.disable_kernels = bool(meta["disableKernels"])
        if meta.get("hackathon") is not None:
            request.hackathon = bool(meta["hackathon"])
        if meta.get("restrictLinkToEmailList") is not None:
            request.restrict_link_to_email_list = bool(meta["restrictLinkToEmailList"])
        if meta.get("cloneCompetitionId") is not None:
            request.clone_competition_id = int(meta["cloneCompetitionId"])
        if meta.get("cloneExcludeCompetitionData") is not None:
            request.clone_exclude_competition_data = bool(meta["cloneExcludeCompetitionData"])
        if meta.get("clonePageNames"):
            request.clone_page_names = list(meta["clonePageNames"])
        if meta.get("licenseId") is not None:
            request.license_id = int(meta["licenseId"])
        if meta.get("organizationId") is not None:
            request.organization_id = int(meta["organizationId"])
        if meta.get("numPrizes") is not None:
            request.num_prizes = int(meta["numPrizes"])
        if meta.get("reward") is not None:
            reward_meta = meta["reward"]
            reward = Reward()
            reward_id_str = cast(str, self.get_or_fail(reward_meta, "id"))
            try:
                reward.id = RewardTypeId[reward_id_str.upper()]
            except KeyError as exc:
                valid = [n for n in RewardTypeId.__members__ if n != "REWARD_TYPE_ID_UNSPECIFIED"]
                raise ValueError(f"Invalid reward.id '{reward_id_str}'. Valid: {', '.join(valid)}") from exc
            reward.quantity = int(self.get_or_fail(reward_meta, "quantity"))
            if reward_meta.get("clarification") is not None:
                reward.clarification = reward_meta["clarification"]
            request.reward = reward

        with self.build_kaggle_client() as kaggle:
            return kaggle.competitions.competition_api_client.create_competition(request)

    def competition_create_new_cli(self, folder=None):
        folder = folder or os.getcwd()
        response = self.competition_create_new(folder)
        print(f"Competition created: {response.url}")

    def competition_list_topics(self, competition: str, sort_by: Optional[str] = None, page: Optional[int] = None):
        """List discussion topics for a competition.

        Args:
            competition (str): The competition name.
            sort_by (Optional[str]): Sort order; one of valid_topic_sort_by.
            page (Optional[int]): Page number (1-based).

        Returns:
            ApiListCompetitionTopicsResponse: response with topics and total_count.
        """
        with self.build_kaggle_client() as kaggle:
            request = ApiListCompetitionTopicsRequest()
            request.competition_name = competition
            if sort_by:
                if sort_by not in self.valid_topic_sort_by:
                    raise ValueError("Invalid sort_by specified. Valid options are " + str(self.valid_topic_sort_by))
                request.sort_by = TopicListSortBy["TOPIC_LIST_SORT_BY_" + sort_by.upper()]
            if page is not None:
                request.page = page
            return kaggle.competitions.competition_api_client.list_competition_topics(request)

    def competition_list_topics_cli(
        self,
        competition=None,
        competition_opt=None,
        sort_by=None,
        page=None,
        page_size=None,
        page_token=None,
        search=None,
        csv_display=False,
        quiet=False,
        output_format=None,
    ):
        """CLI wrapper for competition_list_topics.

        Args:
            competition: The competition name.
            competition_opt: An alternative competition option provided by cli.
            sort_by: Sort order.
            page: Page number.
            page_size: Page size.
            page_token: Page token.
            search: Search query.
            csv_display: If True, print CSV.
            quiet: If True, suppress output.
            output_format: The output format to use.
        """
        competition = competition or competition_opt
        if competition is None:
            competition = self.get_config_value(self.CONFIG_NAME_COMPETITION)
            if competition is not None and not quiet:
                print("Using competition: " + competition)

        if competition is None:
            raise ValueError("No competition specified")

        if not quiet and (page_size is not None or search is not None):
            print("Warning: --page-size and --search are not supported for competition topics and will be ignored.")

        if page is not None and page_token is not None:
            raise ValueError("Cannot specify both page and page_token")

        if page_token:
            try:
                page = int(page_token)
            except ValueError:
                raise ValueError("Invalid page token. For this command, page token must be a page number.")
        elif page is None:
            page = 1

        response = self.competition_list_topics(
            competition=competition,
            sort_by=sort_by,
            page=page,
        )
        topics = response.topics
        if topics:
            self.print_results(
                topics,
                self.competition_topic_fields,
                csv_display=csv_display,
                output_format=output_format,
            )
            page_size_default = 20
            if response.total_count and page * page_size_default < response.total_count:
                print("Next Page Token = {}".format(page + 1))
        else:
            print("No topics found")

    def competition_list_topic_messages(
        self,
        competition: str,
        topic_id: int,
        sort_by: Optional[str] = None,
        page_size: Optional[int] = None,
    ):
        """List messages within a competition discussion topic.

        Args:
            competition (str): The competition name.
            topic_id (int): The topic id.
            sort_by (Optional[str]): Sort order; one of valid_comment_sort_by.
            page_size (Optional[int]): Max top-level messages to return; -1 for all.

        Returns:
            ApiListTopicMessagesResponse: response with the messages tree.
        """
        with self.build_kaggle_client() as kaggle:
            request = ApiListTopicMessagesRequest()
            request.competition_name = competition
            request.topic_id = topic_id
            if sort_by:
                if sort_by not in self.valid_comment_sort_by:
                    raise ValueError("Invalid sort_by specified. Valid options are " + str(self.valid_comment_sort_by))
                request.sort_by = CommentListSortBy["COMMENT_LIST_SORT_BY_" + sort_by.upper()]
            self._set_paging(request, page_size)
            return kaggle.competitions.competition_api_client.list_topic_messages(request)

    def competition_list_topic_messages_cli(
        self,
        competition=None,
        topic_id=None,
        competition_opt=None,
        sort_by=None,
        page_size=None,
        csv_display=False,
        quiet=False,
        output_format=None,
    ):
        """CLI wrapper for competition_list_topic_messages.

        Args:
            competition: The competition name.
            topic_id: The topic ID.
            competition_opt: An alternative competition option.
            sort_by: Sort order.
            page_size: Page size.
            csv_display: If True, print CSV.
            quiet: If True, suppress output.
            output_format: The output format to use.
        """
        competition = competition or competition_opt
        if competition is None:
            competition = self.get_config_value(self.CONFIG_NAME_COMPETITION)
            if competition is not None and not quiet:
                print("Using competition: " + competition)

        if competition is None:
            raise ValueError("No competition specified")
        if topic_id is None:
            raise ValueError("No topic_id specified")

        response = self.competition_list_topic_messages(
            competition, int(topic_id), sort_by=sort_by, page_size=page_size
        )
        messages = self._flatten_topic_messages(response.messages)
        if messages:
            self.print_results(
                messages,
                self.competition_topic_message_fields,
                csv_display=csv_display,
                output_format=output_format,
            )
        else:
            print("No messages found")

    def _flatten_topic_messages(self, messages, depth=0):
        """Flatten the nested replies tree into a single list, preserving order."""
        flat = []
        for m in messages or []:
            flat.append(m)
            if getattr(m, "replies", None):
                flat.extend(self._flatten_topic_messages(m.replies, depth + 1))
        return flat

    # ── Forums / Discussions ─────────────────────────────────────────────

    def forums_list(self):
        """List all top-level discussion forums on Kaggle.

        Returns:
            ApiListForumsResponse: response with a list of forums.
        """
        with self.build_kaggle_client() as kaggle:
            request = ApiListForumsRequest()
            return kaggle.discussions.discussion_api_client.list_forums(request)

    def forums_list_cli(self, csv_display=False, quiet=False, output_format=None):
        """CLI wrapper for forums_list.

        Args:
            csv_display: If True, print CSV.
            quiet: If True, suppress output.
            output_format: The output format to use.
        """
        response = self.forums_list()
        forums = response.forums
        if forums:
            self.print_results(
                forums,
                self.forum_fields,
                csv_display=csv_display,
                output_format=output_format,
            )
        else:
            print("No forums found")

    def forums_list_topics(
        self,
        forum_slug: Optional[str] = None,
        sort_by: Optional[str] = None,
        page_size: Optional[int] = None,
        page_token: Optional[str] = None,
        search: Optional[str] = None,
        category: Optional[str] = None,
        group: Optional[str] = None,
    ):
        """List discussion topics, optionally filtered by forum.

        Args:
            forum_slug (Optional[str]): Forum slug to filter by (e.g. 'getting-started').
            sort_by (Optional[str]): Sort order; one of valid_forum_topic_sort_by.
            page_size (Optional[int]): Number of results per page.
            page_token (Optional[str]): Page token for pagination.
            search (Optional[str]): Search query to filter topics.
            category (Optional[str]): Topic category filter; one of valid_forum_topic_categories.
            group (Optional[str]): Topic group filter; one of valid_forum_topic_groups.

        Returns:
            ApiListTopicsResponse: response with topics, total_count, and next_page_token.
        """
        with self.build_kaggle_client() as kaggle:
            request = ApiListTopicsRequest()
            if forum_slug:
                request.forum_slug = forum_slug
            if sort_by:
                if sort_by not in self.valid_forum_topic_sort_by:
                    raise ValueError(
                        "Invalid sort_by specified. Valid options are " + str(self.valid_forum_topic_sort_by)
                    )
                request.sort_by = TopicListSortBy["TOPIC_LIST_SORT_BY_" + sort_by.upper()]
            self._set_paging(request, page_size, page_token)
            if search:
                request.search_query = search
            if category:
                if category not in self.valid_forum_topic_categories:
                    raise ValueError(
                        "Invalid category specified. Valid options are " + str(self.valid_forum_topic_categories)
                    )
                request.category = TopicListCategory["TOPIC_LIST_CATEGORY_" + category.upper()]
            if group:
                if group not in self.valid_forum_topic_groups:
                    raise ValueError("Invalid group specified. Valid options are " + str(self.valid_forum_topic_groups))
                request.group = TopicListGroup["TOPIC_LIST_GROUP_" + group.upper()]
            return kaggle.discussions.discussion_api_client.list_topics(request)

    def dataset_list_topics(
        self,
        dataset: str,
        sort_by: Optional[str] = None,
        page_size: Optional[int] = None,
        page_token: Optional[str] = None,
        search: Optional[str] = None,
    ):
        """List discussion topics for a dataset.

        Args:
            dataset (str): Dataset slug (e.g. 'zillow/zecon').
            sort_by (Optional[str]): Sort order; one of valid_forum_topic_sort_by.
            page_size (Optional[int]): Number of results per page.
            page_token (Optional[str]): Page token for pagination.
            search (Optional[str]): Search query to filter topics.

        Returns:
            ApiListTopicsResponse: response with topics, total_count, and next_page_token.
        """
        owner_slug, dataset_slug, _ = self.split_dataset_string(dataset)
        with self.build_kaggle_client() as kaggle:
            request = ApiListDatasetTopicsRequest()
            request.owner_slug = owner_slug
            request.dataset_slug = dataset_slug
            if sort_by:
                if sort_by not in self.valid_forum_topic_sort_by:
                    raise ValueError(
                        "Invalid sort_by specified. Valid options are " + str(self.valid_forum_topic_sort_by)
                    )
                request.sort_by = TopicListSortBy["TOPIC_LIST_SORT_BY_" + sort_by.upper()]
            self._set_paging(request, page_size, page_token)
            if search:
                request.search_query = search
            return kaggle.discussions.discussion_api_client.list_dataset_topics(request)

    def kernel_list_topics(
        self,
        kernel: str,
        sort_by: Optional[str] = None,
        page_size: Optional[int] = None,
        page_token: Optional[str] = None,
        search: Optional[str] = None,
    ):
        """List discussion topics for a kernel.

        Args:
            kernel (str): Kernel slug (e.g. 'owner/kernel-slug').
            sort_by (Optional[str]): Sort order; one of valid_forum_topic_sort_by.
            page_size (Optional[int]): Number of results per page.
            page_token (Optional[str]): Page token for pagination.
            search (Optional[str]): Search query to filter topics.

        Returns:
            ApiListTopicsResponse: response with topics, total_count, and next_page_token.
        """
        owner_slug, kernel_slug, _ = self.parse_kernel_string(kernel)
        with self.build_kaggle_client() as kaggle:
            request = ApiListKernelTopicsRequest()
            request.owner_slug = owner_slug
            request.kernel_slug = kernel_slug
            if sort_by:
                if sort_by not in self.valid_forum_topic_sort_by:
                    raise ValueError(
                        "Invalid sort_by specified. Valid options are " + str(self.valid_forum_topic_sort_by)
                    )
                request.sort_by = TopicListSortBy["TOPIC_LIST_SORT_BY_" + sort_by.upper()]
            self._set_paging(request, page_size, page_token)
            if search:
                request.search_query = search
            return kaggle.discussions.discussion_api_client.list_kernel_topics(request)

    def model_list_topics(
        self,
        model: str,
        sort_by: Optional[str] = None,
        page_size: Optional[int] = None,
        page_token: Optional[str] = None,
        search: Optional[str] = None,
    ):
        """List discussion topics for a model.

        Args:
            model (str): Model slug (e.g. 'google/gemma').
            sort_by (Optional[str]): Sort order; one of valid_forum_topic_sort_by.
            page_size (Optional[int]): Number of results per page.
            page_token (Optional[str]): Page token for pagination.
            search (Optional[str]): Search query to filter topics.

        Returns:
            ApiListTopicsResponse: response with topics, total_count, and next_page_token.
        """
        owner_slug, model_slug = self.split_model_string(model)
        with self.build_kaggle_client() as kaggle:
            request = ApiListModelTopicsRequest()
            request.owner_slug = owner_slug
            request.model_slug = model_slug
            if sort_by:
                if sort_by not in self.valid_forum_topic_sort_by:
                    raise ValueError(
                        "Invalid sort_by specified. Valid options are " + str(self.valid_forum_topic_sort_by)
                    )
                request.sort_by = TopicListSortBy["TOPIC_LIST_SORT_BY_" + sort_by.upper()]
            self._set_paging(request, page_size, page_token)
            if search:
                request.search_query = search
            return kaggle.discussions.discussion_api_client.list_model_topics(request)

    def benchmark_list_topics(
        self,
        benchmark: str,
        sort_by: Optional[str] = None,
        page_size: Optional[int] = None,
        page_token: Optional[str] = None,
        search: Optional[str] = None,
    ):
        """List discussion topics for a benchmark.

        Args:
            benchmark (str): Benchmark slug.
            sort_by (Optional[str]): Sort order; one of valid_forum_topic_sort_by.
            page_size (Optional[int]): Number of results per page.
            page_token (Optional[str]): Page token for pagination.
            search (Optional[str]): Search query to filter topics.

        Returns:
            ApiListTopicsResponse: response with topics, total_count, and next_page_token.
        """
        owner_slug, benchmark_slug = self.split_benchmark_string(benchmark)
        with self.build_kaggle_client() as kaggle:
            request = ApiListBenchmarkTopicsRequest()
            request.owner_slug = owner_slug
            request.benchmark_slug = benchmark_slug
            if sort_by:
                if sort_by not in self.valid_forum_topic_sort_by:
                    raise ValueError(
                        "Invalid sort_by specified. Valid options are " + str(self.valid_forum_topic_sort_by)
                    )
                request.sort_by = TopicListSortBy["TOPIC_LIST_SORT_BY_" + sort_by.upper()]
            self._set_paging(request, page_size, page_token)
            if search:
                request.search_query = search
            return kaggle.discussions.discussion_api_client.list_benchmark_topics(request)

    def forums_list_topics_cli(
        self,
        forum=None,
        sort_by=None,
        page_size=None,
        page_token=None,
        search=None,
        category=None,
        group=None,
        csv_display=False,
        quiet=False,
        output_format=None,
    ):
        """CLI wrapper for forums_list_topics.

        Args:
            forum: Forum slug.
            sort_by: Sort order.
            page_size: Page size.
            page_token: Page token.
            search: Search query.
            category: Filter by category.
            group: Filter by group.
            csv_display: If True, print CSV.
            quiet: If True, suppress output.
            output_format: The output format to use.
        """
        response = self.forums_list_topics(
            forum_slug=forum,
            sort_by=sort_by,
            page_size=page_size,
            page_token=page_token,
            search=search,
            category=category,
            group=group,
        )
        topics = response.topics
        if topics:
            self.print_results(
                topics,
                self.forum_topic_fields,
                csv_display=csv_display,
                output_format=output_format,
            )
            if not quiet and response.next_page_token:
                print(f"Next page token: {response.next_page_token}")
        else:
            print("No topics found")

    def forums_topic_show(
        self,
        topic_id: int,
        page_size: Optional[int] = None,
        page_token: Optional[str] = None,
    ):
        """Get a single discussion topic by ID, including its comments.

        Args:
            topic_id (int): The topic ID.
            page_size (Optional[int]): Number of comments per page. If None, fetches all.
            page_token (Optional[str]): Page token for comment pagination.

        Returns:
            tuple: (ApiDiscussionTopic, list[ApiDiscussionComment], str) — the topic,
                comments, and next_page_token (empty string if no more pages).
        """
        with self.build_kaggle_client() as kaggle:
            # Fetch the topic
            get_request = ApiGetTopicRequest()
            get_request.id = topic_id
            topic_response = kaggle.discussions.discussion_api_client.get_topic(get_request)
            topic = topic_response.topic

            # Fetch comments
            if page_size is not None:
                # Single page requested
                comments_request = ApiListCommentsRequest()
                comments_request.topic_id = topic_id
                self._set_paging(comments_request, page_size, page_token)
                comments_response = kaggle.discussions.discussion_api_client.list_comments(comments_request)
                return topic, comments_response.comments or [], comments_response.next_page_token or ""
            else:
                # Fetch all pages
                all_comments: list = []
                current_token: Optional[str] = page_token
                while True:
                    comments_request = ApiListCommentsRequest()
                    comments_request.topic_id = topic_id
                    self._set_paging(comments_request, None, current_token)
                    comments_response = kaggle.discussions.discussion_api_client.list_comments(comments_request)
                    if comments_response.comments:
                        all_comments.extend(comments_response.comments)
                    next_token = comments_response.next_page_token
                    if not next_token:
                        break
                    current_token = next_token

                return topic, all_comments, ""

    def forums_topic_show_cli(
        self,
        topic_ref=None,
        topic_id_arg=None,
        page_size=None,
        page_token=None,
        csv_display=False,
        quiet=False,
        output_format=None,
        **kwargs,
    ):
        """CLI wrapper for forums_topic_show.

        topic_ref can be either 'forum-slug/topic-id' or just 'topic-id'.
        topic_id_arg is the second positional arg when using 'forum-slug topic-id' form.

        Args:
            topic_ref: Topic reference (slug/id or id).
            topic_id_arg: Topic ID (when using two-arg form).
            page_size: Page size for comments.
            page_token: Page token for comments.
            csv_display: If True, print CSV.
            quiet: If True, suppress output.
            output_format: The output format to use.
            **kwargs: Extra arguments from parent parser.
        """
        # Support both 'forum-slug/topic-id' and 'forum-slug topic-id' forms
        if topic_id_arg is not None:
            # Two separate positional args: forum-slug topic-id
            try:
                topic_id = int(topic_id_arg)
            except (ValueError, TypeError):
                raise ValueError(
                    f"Invalid topic ID: {topic_id_arg!r}. "
                    "Expected a numeric topic ID.\n"
                    "Usage: kaggle <entity> topics show <topic-id>\n"
                    "       kaggle <entity> topics show <slug>/<topic-id>"
                )
        elif topic_ref and "/" in topic_ref:
            # Single arg with slash: forum-slug/topic-id (forum-slug may contain slashes)
            parts = topic_ref.split("/")
            topic_id_str = parts[-1]
            try:
                topic_id = int(topic_id_str)
            except ValueError:
                raise ValueError(
                    f"Invalid topic reference: {topic_ref!r}. "
                    f"The part after the last '/' must be a numeric topic ID, got {topic_id_str!r}.\n"
                    "Usage: kaggle <entity> topics show <topic-id>\n"
                    "       kaggle <entity> topics show <forum-slug>/<topic-id>\n"
                    "To list topics for an entity, omit 'show':\n"
                    "       kaggle <entity> topics <entity-ref>"
                )
        else:
            # Just a bare topic-id
            if topic_ref is None:
                raise ValueError(
                    "No topic specified.\n"
                    "Usage: kaggle <entity> topics show <topic-id>\n"
                    "       kaggle <entity> topics show <slug>/<topic-id>"
                )
            try:
                topic_id = int(topic_ref)
            except ValueError:
                raise ValueError(
                    f"Invalid topic reference: {topic_ref!r}. Expected a numeric topic ID.\n"
                    "Usage: kaggle <entity> topics show <topic-id>\n"
                    "       kaggle <entity> topics show <slug>/<topic-id>\n"
                    "To list topics for an entity, omit 'show':\n"
                    "       kaggle <entity> topics <entity-ref>"
                )

        topic, comments, next_page_token = self.forums_topic_show(topic_id, page_size=page_size, page_token=page_token)

        if topic is None:
            print("Topic not found")
            return

        output_fmt = self._get_output_format(csv_display, output_format)
        all_fields = self.forum_topic_fields + self.forum_comment_fields
        resolved_all, _ = self._resolve_projection(output_format, all_fields)
        resolved_topic_fields = [f for f in resolved_all if f in self.forum_topic_fields]
        resolved_comment_fields = [f for f in resolved_all if f in self.forum_comment_fields]

        if output_fmt == OutputFormat.CSV:
            if resolved_topic_fields:
                self.print_csv([topic], resolved_topic_fields)
            flat = self._flatten_discussion_comments(comments)
            if flat and resolved_comment_fields:
                self.print_csv(flat, resolved_comment_fields)
        elif output_fmt == OutputFormat.JSON:
            output = {}
            if resolved_topic_fields:
                topic_json = self.get_json_serializable([topic], resolved_topic_fields)[0]
                output["topic"] = topic_json
            if resolved_comment_fields:
                flat_comments = self._flatten_discussion_comments(comments)
                comments_json = self.get_json_serializable(flat_comments, resolved_comment_fields)
                output["comments"] = comments_json
            print(json.dumps(output, indent=2))
        else:
            # Pretty-print the topic header
            print(f"Topic #{topic.id}: {topic.title}")
            print(f"  Author: {topic.author_name}")
            print(f"  Posted: {topic.post_date}")
            print(f"  Votes: {topic.votes}  Comments: {topic.comment_count}")
            if topic.content:
                content = bleach.clean(topic.content, tags=[], strip=True).strip()
                print(f"\n{content}")
            print()

            # Print comment tree
            if comments:
                print("Comments:")
                self._print_comment_tree(comments)
            elif not quiet:
                print("No comments")

        if not quiet and next_page_token:
            print(f"Next page token: {next_page_token}")

    def _print_comment_tree(self, comments, depth=0):
        """Recursively print comments with indentation to show tree structure."""
        indent = "  " * depth
        for comment in comments or []:
            author = getattr(comment, "author_name", None) or "[deleted]"
            date = getattr(comment, "post_date", "")
            votes = getattr(comment, "votes", 0)
            content = getattr(comment, "content", None) or "[deleted]"
            if content and content != "[deleted]":
                content = bleach.clean(content, tags=[], strip=True).strip()
                # Truncate long content for display
                if len(content) > 200:
                    content = content[:197] + "..."

            print(f"{indent}├─ {author} ({date}) [+{votes}]")
            if content:
                # Indent content lines
                for line in content.split("\n"):
                    print(f"{indent}│  {line}")

            replies = getattr(comment, "replies", None)
            if replies:
                self._print_comment_tree(replies, depth + 1)

    def _flatten_discussion_comments(self, comments, depth=0):
        """Flatten nested discussion comments into a single list."""
        flat = []
        for c in comments or []:
            flat.append(c)
            if getattr(c, "replies", None):
                flat.extend(self._flatten_discussion_comments(c.replies, depth + 1))
        return flat

    # ------------------------------------------------------------------
    # Entity-specific topics CLI wrappers
    #
    # Each entity type (dataset, model, benchmark) gets its own CLI
    # wrapper that delegates to forums_list_topics.  This avoids the
    # generic "entity" approach whose signature didn't match the
    # argparse namespace for each entity type.
    # ------------------------------------------------------------------

    def dataset_list_topics_cli(
        self,
        entity_ref=None,
        sort_by=None,
        page_size=None,
        page_token=None,
        search=None,
        csv_display=False,
        quiet=False,
        output_format=None,
    ):
        """CLI wrapper that lists discussion topics for a dataset.

        Args:
            entity_ref (str): Dataset slug (e.g. 'zillow/zecon').
            sort_by: Sort order.
            page_size: Page size.
            page_token: Page token.
            search: Search query.
            csv_display: If True, print CSV.
            quiet: If True, suppress output.
            output_format: The output format to use.
        """
        if entity_ref is None:
            raise ValueError("No dataset specified")

        response = self.dataset_list_topics(
            dataset=entity_ref,
            sort_by=sort_by,
            page_size=page_size,
            page_token=page_token,
            search=search,
        )
        topics = response.topics
        if topics:
            self.print_results(
                topics,
                self.forum_topic_fields,
                csv_display=csv_display,
                output_format=output_format,
            )
            if not quiet and response.next_page_token:
                print(f"Next page token: {response.next_page_token}")
        else:
            print("No topics found")

    def kernel_list_topics_cli(
        self,
        entity_ref=None,
        sort_by=None,
        page_size=None,
        page_token=None,
        search=None,
        csv_display=False,
        quiet=False,
        output_format=None,
    ):
        """CLI wrapper that lists discussion topics for a kernel.

        Args:
            entity_ref (str): Kernel slug (e.g. 'owner/kernel-slug').
            sort_by: Sort order.
            page_size: Page size.
            page_token: Page token.
            search: Search query.
            csv_display: If True, print CSV.
            quiet: If True, suppress output.
            output_format: The output format to use.
        """
        if entity_ref is None:
            raise ValueError("No kernel specified")

        response = self.kernel_list_topics(
            kernel=entity_ref,
            sort_by=sort_by,
            page_size=page_size,
            page_token=page_token,
            search=search,
        )
        topics = response.topics
        if topics:
            self.print_results(
                topics,
                self.forum_topic_fields,
                csv_display=csv_display,
                output_format=output_format,
            )
            if not quiet and response.next_page_token:
                print(f"Next page token: {response.next_page_token}")
        else:
            print("No topics found")

    def model_list_topics_cli(
        self,
        entity_ref=None,
        sort_by=None,
        page_size=None,
        page_token=None,
        search=None,
        csv_display=False,
        quiet=False,
        output_format=None,
    ):
        """CLI wrapper that lists discussion topics for a model.

        Args:
            entity_ref (str): Model slug (e.g. 'google/gemma').
            sort_by: Sort order.
            page_size: Page size.
            page_token: Page token.
            search: Search query.
            csv_display: If True, print CSV.
            quiet: If True, suppress output.
            output_format: The output format to use.
        """
        if entity_ref is None:
            raise ValueError("No model specified")

        response = self.model_list_topics(
            model=entity_ref,
            sort_by=sort_by,
            page_size=page_size,
            page_token=page_token,
            search=search,
        )
        topics = response.topics
        if topics:
            self.print_results(
                topics,
                self.forum_topic_fields,
                csv_display=csv_display,
                output_format=output_format,
            )
            if not quiet and response.next_page_token:
                print(f"Next page token: {response.next_page_token}")
        else:
            print("No topics found")

    def benchmark_list_topics_cli(
        self,
        entity_ref=None,
        sort_by=None,
        page_size=None,
        page_token=None,
        search=None,
        csv_display=False,
        quiet=False,
        output_format=None,
    ):
        """CLI wrapper that lists discussion topics for a benchmark.

        Args:
            entity_ref (str): Benchmark slug.
            sort_by: Sort order.
            page_size: Page size.
            page_token: Page token.
            search: Search query.
            csv_display: If True, print CSV.
            quiet: If True, suppress output.
            output_format: The output format to use.
        """
        if entity_ref is None:
            raise ValueError("No benchmark specified")

        response = self.benchmark_list_topics(
            benchmark=entity_ref,
            sort_by=sort_by,
            page_size=page_size,
            page_token=page_token,
            search=search,
        )
        topics = response.topics
        if topics:
            self.print_results(
                topics,
                self.forum_topic_fields,
                csv_display=csv_display,
                output_format=output_format,
            )
            if not quiet and response.next_page_token:
                print(f"Next page token: {response.next_page_token}")
        else:
            print("No topics found")

    def dataset_list(
        self,
        sort_by: Optional[str] = None,
        size: Optional[str] = None,
        file_type: Optional[str] = None,
        license_name: Optional[str] = None,
        tag_ids: Optional[str] = None,
        search: Optional[str] = None,
        user: Optional[str] = None,
        mine: Optional[bool] = False,
        page: Optional[int] = 1,
        max_size: Optional[str] = None,
        min_size: Optional[str] = None,
    ) -> list[ApiDataset | None] | None:
        """Return a list of datasets.

        Args:
            sort_by (Optional[str]): how to sort the result, see valid_dataset_sort_bys for options
            size (Optional[str]): Deprecated
            file_type (Optional[str]): the format, see valid_dataset_file_types for string options
            license_name (Optional[str]): string descriptor for license, see valid_dataset_license_names
            tag_ids (Optional[str]): tag identifiers to filter the search
            search (Optional[str]): a search term to use (default is empty string)
            user (Optional[str]): username to filter the search to
            mine (Optional[bool]): boolean if True, group is changed to "my" to return personal
            page (Optional[int]): the page to return (default is 1)
            max_size (Optional[str]): the maximum size of the dataset to return (bytes)
            min_size (Optional[str]): the minimum size of the dataset to return (bytes)

        Returns:
            Union[listApiDataset, None, None]:
        """
        response = self.dataset_list_with_response(
            sort_by=sort_by,
            size=size,
            file_type=file_type,
            license_name=license_name,
            tag_ids=tag_ids,
            search=search,
            user=user,
            mine=mine,
            page=page,
            max_size=max_size,
            min_size=min_size,
        )
        return response.datasets if response else None

    def dataset_list_with_response(
        self,
        sort_by: Optional[str] = None,
        size: Optional[str] = None,
        file_type: Optional[str] = None,
        license_name: Optional[str] = None,
        tag_ids: Optional[str] = None,
        search: Optional[str] = None,
        user: Optional[str] = None,
        mine: Optional[bool] = False,
        page: Optional[int] = None,
        max_size: Optional[str] = None,
        min_size: Optional[str] = None,
        page_size: Optional[int] = 20,
        page_token: Optional[str] = None,
    ) -> ApiListDatasetsResponse:
        sort_by_val = DatasetSortBy.DATASET_SORT_BY_HOTTEST
        if sort_by:
            if sort_by not in self.valid_dataset_sort_bys:
                raise ValueError("Invalid sort by specified. Valid options are " + str(self.valid_dataset_sort_bys))
            else:
                sort_by_val = self.lookup_enum(DatasetSortBy, sort_by_val, sort_by)

        if size:
            raise ValueError(
                "The --size parameter has been deprecated. "
                + "Please use --max-size and --min-size to filter dataset sizes."
            )

        file_type_val = DatasetFileTypeGroup.DATASET_FILE_TYPE_GROUP_ALL
        if file_type:
            if file_type not in self.valid_dataset_file_types:
                raise ValueError("Invalid file type specified. Valid options are " + str(self.valid_dataset_file_types))
            else:
                file_type_val = self.lookup_enum(DatasetFileTypeGroup, file_type_val, file_type)

        license_name_val = DatasetLicenseGroup.DATASET_LICENSE_GROUP_ALL
        if license_name:
            if license_name not in self.valid_dataset_license_names:
                raise ValueError(
                    "Invalid license specified. Valid options are " + str(self.valid_dataset_license_names)
                )
            else:
                license_name_val = self.lookup_enum(DatasetLicenseGroup, license_name_val, license_name)

        if page is not None and int(page) <= 0:
            raise ValueError("Page number must be >= 1")

        if max_size and min_size:
            if int(max_size) < int(min_size):
                raise ValueError("Max Size must be max_size >= min_size")
        if max_size and int(max_size) <= 0:
            raise ValueError("Max Size must be > 0")
        elif min_size and int(min_size) < 0:
            raise ValueError("Min Size must be >= 0")

        group = DatasetSelectionGroup.DATASET_SELECTION_GROUP_PUBLIC
        if mine:
            group = DatasetSelectionGroup.DATASET_SELECTION_GROUP_MY
            if user:
                raise ValueError("Cannot specify both mine and a user")
        if user:
            group = DatasetSelectionGroup.DATASET_SELECTION_GROUP_USER

        with self.build_kaggle_client() as kaggle:
            request = ApiListDatasetsRequest()
            request.group = group
            request.sort_by = sort_by_val
            request.file_type = file_type_val
            request.license = license_name_val
            request.tag_ids = tag_ids or ""
            request.search = search or ""
            request.user = user or ""
            self._set_paging(request, page_size, page_token, page)
            request.max_size = int(max_size) if max_size else None  # type: ignore[assignment]
            request.min_size = int(min_size) if min_size else None  # type: ignore[assignment]
            return kaggle.datasets.dataset_api_client.list_datasets(request)

    def dataset_list_cli(
        self,
        sort_by=None,
        size=None,
        file_type=None,
        license_name=None,
        tag_ids=None,
        search=None,
        user=None,
        mine=False,
        page=None,
        page_size=20,
        page_token=None,
        csv_display=False,
        max_size=None,
        min_size=None,
        output_format=None,
    ):
        """A wrapper to dataset_list for the client.

        Args:
            sort_by: how to sort the result, see valid_dataset_sort_bys for options
            size: DEPRECATED
            file_type: the format, see valid_dataset_file_types for string options
            license_name: string descriptor for license, see valid_dataset_license_names
            tag_ids: tag identifiers to filter the search
            search: a search term to use (default is empty string)
            user: username to filter the search to
            mine: boolean if True, group is changed to "my" to return personal
            page_size: the number of items to show on a page
            page_token: the page token for pagination
            csv_display: if True, print comma separated values instead of table
            max_size: the maximum size of the dataset to return (bytes)
            min_size: the minimum size of the dataset to return (bytes)
            output_format: the output format to use
        """
        if page is not None and page_token is not None:
            raise ValueError("Cannot specify both page and page_token")

        response = self.dataset_list_with_response(
            sort_by=sort_by,
            size=size,
            file_type=file_type,
            license_name=license_name,
            tag_ids=tag_ids,
            search=search,
            user=user,
            mine=mine,
            max_size=max_size,
            min_size=min_size,
            page=page,
            page_size=page_size,
            page_token=page_token,
        )
        datasets = response.datasets if response else None
        if response and response.next_page_token:
            print("Next Page Token = {}".format(response.next_page_token))
        if datasets:
            self.print_results(
                datasets,
                self.dataset_fields,
                self.dataset_labels,
                csv_display=csv_display,
                output_format=output_format,
            )
        else:
            print("No datasets found")

    def dataset_metadata_prep(self, dataset, path):
        """
        Prepare the dataset metadata for download.

        :param dataset: The dataset to prepare.
        :param path: The path to download the metadata to.
        :return: A tuple containing the owner slug, dataset slug, and effective path.
        """
        if dataset is None:
            raise ValueError("A dataset must be specified")
        if "/" in dataset:
            self.validate_dataset_string(dataset)
            dataset_urls = dataset.split("/")
            owner_slug = dataset_urls[0]
            dataset_slug = dataset_urls[1]
        else:
            owner_slug = self.get_config_value(self.CONFIG_NAME_USER)
            dataset_slug = dataset

        if path is None:
            effective_path = self.get_default_download_dir("datasets", owner_slug, dataset_slug)
        else:
            effective_path = path

        return (owner_slug, dataset_slug, effective_path)

    def dataset_metadata_update(self, dataset, path):
        """Updates the metadata for a dataset.

        Args:
            dataset: The dataset to update.
            path: The path to the metadata file.
        """
        owner_slug, dataset_slug, effective_path = self.dataset_metadata_prep(dataset, path)
        meta_file = self.get_dataset_metadata_file(effective_path)
        with open(meta_file, "r", encoding="utf-8-sig") as f:
            metadata = _load_metadata_json(f)
            metadata = metadata.get("info") or metadata
            update_settings = DatasetSettings()
            update_settings.title = metadata.get("title") or ""
            update_settings.subtitle = metadata.get("subtitle") or ""
            update_settings.description = metadata.get("description") or ""
            update_settings.is_private = metadata.get("isPrivate") or False
            update_settings.licenses = (
                [self._new_license(l["name"]) for l in metadata["licenses"]] if metadata.get("licenses") else []
            )
            update_settings.keywords = metadata.get("keywords")
            update_settings.collaborators = (
                [self._new_collaborator(c["username"], c["role"]) for c in metadata["collaborators"]]
                if metadata.get("collaborators")
                else []
            )
            resources = metadata.get("resources")
            data = metadata.get("data")
            if resources and not data:
                converted_data = []
                for r in resources:
                    file_entry = {}
                    if "path" in r:
                        file_entry["name"] = r["path"]
                    if "description" in r:
                        file_entry["description"] = r["description"]
                    if "schema" in r and "fields" in r["schema"]:
                        columns = []
                        for f in r["schema"]["fields"]:
                            col = {}
                            if "name" in f:
                                col["name"] = f["name"]
                            col["description"] = f.get("description") or f.get("title") or ""
                            if "type" in f:
                                col["type"] = f["type"]
                            columns.append(col)
                        file_entry["columns"] = columns
                    converted_data.append(file_entry)
                update_settings.data = [DatasetSettingsFile.from_dict(d) for d in converted_data]
            elif data:
                update_settings.data = [DatasetSettingsFile.from_dict(d) for d in data]
            # This *should* be a list of sources, but we store them as a single string in dataset version metadata,
            # so we treat it as a different / special property than Data Package's "sources" for now:
            # https://specs.frictionlessdata.io//data-package/#sources
            update_settings.user_specified_sources = metadata.get("userSpecifiedSources") or ""
            expected_update_frequency = metadata.get("expectedUpdateFrequency")
            if expected_update_frequency:
                update_settings.expected_update_frequency = expected_update_frequency

            effective_relative_path_to_image = metadata.get("image")
            if not effective_relative_path_to_image:
                # If user did not specify an image path explicitly, check if canonical images exist as siblings to dataset-metadata.json.
                for canonical_image_filename in self.DATASET_COVER_IMAGE_FILES:
                    canonical_image_full_path = os.path.join(effective_path, canonical_image_filename)
                    if os.path.exists(canonical_image_full_path):
                        effective_relative_path_to_image = canonical_image_filename
            if effective_relative_path_to_image:
                cropped_image_upload = self._upload_dataset_image_file(effective_path, effective_relative_path_to_image)
                if cropped_image_upload:
                    update_settings.image = cropped_image_upload

            request = ApiUpdateDatasetMetadataRequest()
            request.owner_slug = owner_slug
            request.dataset_slug = dataset_slug
            request.settings = update_settings
            with self.build_kaggle_client() as kaggle:
                response = kaggle.datasets.dataset_api_client.update_dataset_metadata(request)
                if len(response.errors) > 0:
                    [print(error_message) for error_message in response.errors]
                    exit(1)

    def _upload_dataset_image_file(
        self, metadata_file_path, relative_image_file_path, quiet=False
    ) -> CroppedImageUpload:
        image_full_path = os.path.join(metadata_file_path, relative_image_file_path)
        ext = Path(image_full_path).suffix
        if ext not in self.DATASET_COVER_IMAGE_SUPPORTED_EXTENSIONS:
            raise ValueError("Image file requires an extension of .jpg, .jpeg, .png, or .webp: %s" % image_full_path)

        if not os.path.isfile(image_full_path):
            raise ValueError("Image file was not found: %s" % image_full_path)

        file_name = os.path.basename(image_full_path)
        # Best guess for MIME type based on filename is ok, given we don't trust MIME type in the backend.
        content_type, _ = mimetypes.guess_type(file_name)
        with ResumableUploadContext() as upload_context:
            upload_file = self._upload_file(
                file_name,
                image_full_path,
                ApiBlobType.INBOX,
                upload_context,
                quiet,
                resources=None,
                content_type=content_type,
            )
            if not upload_file:
                raise ValueError("Error uploading image file: %s" % image_full_path)

            cropped_image_upload = CroppedImageUpload()
            cropped_image_upload.token = upload_file.token
            cropped_image_upload.crop_rectangles = self._cover_crop_rectangles(self._image_dimensions(image_full_path))

            return cropped_image_upload

    @staticmethod
    def _image_dimensions(image_path: str) -> Optional[Tuple[int, int]]:
        """Reads (width, height) from the header of a PNG, JPEG or WebP file.

        Args:
            image_path: The path to the image file.

        Returns:
            (width, height), or None if the file isn't a PNG, JPEG or WebP image that can be read.
        """
        size: Optional[Tuple[int, int]] = None
        try:
            with open(image_path, "rb") as f:
                head = f.read(32)
                if head.startswith(b"\x89PNG\r\n\x1a\n") and head[12:16] == b"IHDR":
                    width, height = struct.unpack(">II", head[16:24])
                    if width <= 0x7FFFFFFF and height <= 0x7FFFFFFF:
                        size = (width, height)
                elif head[:4] == b"RIFF" and head[8:12] == b"WEBP":
                    chunk = head[12:16]
                    if chunk == b"VP8 " and len(head) >= 30 and head[20] & 1 == 0 and head[23:26] == b"\x9d\x01\x2a":
                        width, height = struct.unpack("<HH", head[26:30])
                        size = (width & 0x3FFF, height & 0x3FFF)
                    elif chunk == b"VP8L" and len(head) >= 25 and head[20] == 0x2F:  # lossless
                        bits = int.from_bytes(head[21:25], "little")
                        size = ((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1)
                    elif chunk == b"VP8X" and len(head) >= 30:  # extended
                        size = (int.from_bytes(head[24:27], "little") + 1, int.from_bytes(head[27:30], "little") + 1)
                elif head[:2] == b"\xff\xd8":  # JPEG: walk the segments up to the start-of-frame marker
                    f.seek(2)
                    while True:
                        byte = f.read(1)
                        while byte and byte != b"\xff":
                            byte = f.read(1)
                        while byte == b"\xff":
                            byte = f.read(1)
                        if not byte:
                            break
                        marker = byte[0]
                        if marker in (0xD9, 0xDA):  # end of image or start of scan: a frame header must come first
                            break
                        if marker in (0x00, 0x01) or 0xD0 <= marker <= 0xD8:  # stuffed 0x00 or standalone markers
                            continue
                        (length,) = struct.unpack(">H", f.read(2))
                        if length < 2:  # the length counts its own 2 bytes, so this file is corrupt
                            break
                        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                            if length >= 7:
                                height, width = struct.unpack(">xHH", f.read(5))
                                size = (width, height)
                            break
                        f.seek(length - 2, os.SEEK_CUR)
        except (OSError, struct.error):
            return None
        return size if size and size[0] > 0 and size[1] > 0 else None

    @staticmethod
    def _cover_crop_rectangles(size: Optional[Tuple[int, int]]) -> List[CroppedImageRectangle]:
        """Returns the cover image (2:1) and thumbnail (1:1) crops for a dataset image.

        Each crop is the largest rectangle of its aspect ratio that fits in the image, centered. For a 560x280
        image that is the whole image and its centered 280x280 square, which are also the crops used when the
        image size can't be read.

        Args:
            size: (width, height) of the image, or None if unknown.

        Returns:
            The cover image and thumbnail crop rectangles, in that order.
        """
        width, height = size if size and size[0] >= 2 and size[1] >= 1 else (560, 280)
        header_width = min(width, 2 * height) // 2 * 2  # even, so the height is exactly half
        side = min(width, height)
        rects = []
        for title, rect_width, rect_height in (
            ("cover image", header_width, header_width // 2),
            ("thumbnail", side, side),
        ):
            rect = CroppedImageRectangle()
            rect.title = title
            rect.left = (width - rect_width) // 2
            rect.top = (height - rect_height) // 2
            rect.width = rect_width
            rect.height = rect_height
            rects.append(rect)
        return rects

    @staticmethod
    def _new_license(name):
        l = SettingsLicense()
        l.name = name
        return l

    def _new_collaborator(self, name, role):
        u = DatasetCollaborator()
        u.username = name
        u.role = self.lookup_enum(CollaboratorType, CollaboratorType.COLLABORATOR_TYPE_UNSPECIFIED, role)
        return u

    def dataset_metadata(self, dataset, path):
        """Downloads the metadata for a dataset.

        Args:
            dataset: The dataset to download the metadata for.
            path: The path to download the metadata to.

        Returns:
            The path to the downloaded metadata file.
        """
        owner_slug, dataset_slug, effective_path = self.dataset_metadata_prep(dataset, path)

        if not os.path.exists(effective_path):
            os.makedirs(effective_path)

        with self.build_kaggle_client() as kaggle:
            request = ApiGetDatasetMetadataRequest()
            request.owner_slug = owner_slug
            request.dataset_slug = dataset_slug
            response = kaggle.datasets.dataset_api_client.get_dataset_metadata(request)
            if response.error_message:
                raise Exception(response.error_message)

        meta_file = os.path.join(effective_path, self.DATASET_METADATA_FILE)
        with open(meta_file, "w", encoding="utf-8") as f:
            f.write(response.to_json(response.info))

        return meta_file

    def dataset_metadata_cli(self, dataset, path, update, dataset_opt=None):
        """Downloads or updates the metadata for a dataset.

        Args:
            dataset: The dataset to download the metadata for.
            path: The path to download the metadata to.
            update: Whether to update the metadata or not.
            dataset_opt: An alternative to providing a dataset.
        """
        dataset = dataset or dataset_opt
        if update:
            print("updating dataset metadata")
            self.dataset_metadata_update(dataset, path)
            print("successfully updated dataset metadata")
        else:
            meta_file = self.dataset_metadata(dataset, path)
            print("Downloaded metadata to " + meta_file)

    def dataset_list_files(self, dataset, page_token=None, page_size=20):
        """Lists files for a dataset.

        Args:
            dataset: The string identifier of the dataset, in the format [owner]/[dataset-name].
            page_token: The page token for pagination.
            page_size: The number of items per page.
        """
        if dataset is None:
            raise ValueError("A dataset must be specified")
        owner_slug, dataset_slug, dataset_version_number = self.split_dataset_string(dataset)

        with self.build_kaggle_client() as kaggle:
            request = ApiListDatasetFilesRequest()
            request.owner_slug = owner_slug
            request.dataset_slug = dataset_slug
            request.dataset_version_number = int(dataset_version_number) if dataset_version_number else None
            self._set_paging(request, page_size, page_token)
            response = kaggle.datasets.dataset_api_client.list_dataset_files(request)
            return response

    def dataset_list_files_cli(
        self, dataset, dataset_opt=None, csv_display=False, page_token=None, page_size=20, output_format=None
    ):
        """A wrapper for dataset_list_files for the client.

        Args:
            dataset: The string identifier of the dataset, in the format [owner]/[dataset-name].
            dataset_opt: An alternative option to providing a dataset.
            csv_display: If True, print comma-separated values instead of a table.
            page_token: The page token for pagination.
            page_size: The number of items per page.
            output_format: The output format to use.
        """
        dataset = dataset or dataset_opt
        result = self.dataset_list_files(dataset, page_token, page_size)

        if result:
            if result.error_message:
                print(result.error_message)
            else:
                next_page_token = result.next_page_token
                if next_page_token:
                    print("Next Page Token = {}".format(next_page_token))
                fields = ["name", "size", "creationDate"]
                ApiDatasetFile.size = ApiDatasetFile.total_bytes  # type: ignore[attr-defined]
                self.print_results(
                    result.files,
                    fields,
                    csv_display=csv_display,
                    output_format=output_format,
                )
        else:
            print("No files found")

    _DATASET_STATUS_FIELDS = ("status", "current_version_number")

    def dataset_status(self, dataset: str, format=None) -> str:
        """Gets the status of a dataset.

        Args:
            dataset (str): The string identifier of the dataset, in the format [owner]/[dataset-name].
            format: optional output format. ``None`` (default) preserves the
                original behavior and returns the status string. A value of
                ``"json"`` returns a JSON-encoded object with both ``status``
                and ``current_version_number``. ``gcloud``-style field
                selection is supported, e.g. ``"json(current_version_number)"``
                or ``"json(status,current_version_number)"``; only the APIs
                required to populate the requested fields are called.

        Returns:
            str: The status of the dataset, or a JSON-encoded payload when a
            ``format`` is requested.
        """
        if dataset is None:
            raise ValueError("A dataset must be specified")

        if format is None:
            # Back-compat: only the status field is needed and we return it as
            # a plain string instead of JSON.
            selected_fields = ["status"]
        else:
            format_name, _ = _parse_format(format)
            if format_name != "json":
                raise ValueError(f"Unsupported format value: {format!r}. Supported formats: json")
            selected_fields, _ = self._resolve_projection(format, list(self._DATASET_STATUS_FIELDS))

        if "/" in dataset:
            self.validate_dataset_string(dataset)
            dataset_urls = dataset.split("/")
            owner_slug = dataset_urls[0]
            dataset_slug = dataset_urls[1]
        else:
            owner_slug = self.get_config_value(self.CONFIG_NAME_USER) or ""
            dataset_slug = dataset

        payload = {}
        with self.build_kaggle_client() as kaggle:
            if "status" in selected_fields:
                status_request = ApiGetDatasetStatusRequest()
                status_request.owner_slug = owner_slug
                status_request.dataset_slug = dataset_slug
                status_response = kaggle.datasets.dataset_api_client.get_dataset_status(status_request)
                payload["status"] = status_response.status.name.lower()
            if "current_version_number" in selected_fields:
                dataset_request = ApiGetDatasetRequest()
                dataset_request.owner_slug = owner_slug
                dataset_request.dataset_slug = dataset_slug
                dataset_response = kaggle.datasets.dataset_api_client.get_dataset(dataset_request)
                payload["current_version_number"] = dataset_response.current_version_number

        if format is None:
            return payload["status"]
        return json.dumps({field: payload[field] for field in selected_fields})

    def dataset_status_cli(self, dataset, dataset_opt=None, format=None):
        """A wrapper for client for dataset_status, with additional dataset_opt to
        get the status of a dataset from the API.

        Args:
            dataset_opt: an alternative to dataset
            format: optional output format forwarded to ``dataset_status``.
                ``None`` (default) keeps the historic plain-text output
                containing only the status string; pass ``"json"`` (optionally
                with field selection like ``"json(current_version_number)"``)
                to receive a JSON payload.
        """
        dataset = dataset or dataset_opt
        return self.dataset_status(dataset, format=format)

    def dataset_download_file(
        self, dataset, file_name, path=None, force=False, quiet=True, licenses=[], unzip=False, download_notice=None
    ):
        """Download a file or folder from a dataset.

        Args:
            dataset: the string identifier of the dataset in format [owner]/[dataset-name]
            file_name: a file path or a folder ending in '/' to download recursively
            path: if defined, download to this location
            force: force the download if the file already exists (default False)
            quiet: suppress verbose output (default is True)
            licenses: a list of license names, e.g. ['CC0-1.0']
            unzip: if True, extract the file from the zip archive the server wraps large
                files in, and delete the archive (default is False)
            download_notice: optional server-provided notice to display before downloading

        Returns:
            True if at least one file was downloaded.
        """
        if "/" in dataset:
            self.validate_dataset_string(dataset)
            owner_slug, dataset_slug, dataset_version_number = self.split_dataset_string(dataset)
        else:
            owner_slug = self.get_config_value(self.CONFIG_NAME_USER)
            dataset_slug = dataset
            dataset_version_number = None

        if path is None:
            effective_path = self.get_default_download_dir("datasets", owner_slug, dataset_slug)
        else:
            effective_path = path

        self._print_dataset_url_and_license(
            owner_slug, dataset_slug, dataset_version_number, licenses, download_notice=download_notice
        )

        version = int(dataset_version_number) if dataset_version_number else None
        with self.build_kaggle_client() as kaggle:
            client = kaggle.datasets.dataset_api_client

            def list_directory(directory: str, page_token: str) -> ApiDirectoryContent:
                request = ApiListTreeDatasetFilesRequest()
                request.owner_slug = owner_slug
                request.dataset_slug = dataset_slug
                request.dataset_version_number = version
                request.path = directory
                self._set_paging(request, 200, page_token)
                return client.list_tree_dataset_files(request)

            def get_file(name: str) -> Response:
                request = ApiDownloadDatasetRequest()
                request.owner_slug = owner_slug
                request.dataset_slug = dataset_slug
                request.dataset_version_number = version
                request.file_name = name
                return client.download_dataset(request)

            return self._download_selected_files(
                file_name,
                effective_path,
                list_directory,
                get_file,
                kaggle.http_client(),
                force=force,
                quiet=quiet,
                unzip=unzip,
                exact=version is not None,
            )

    def dataset_download_files(
        self, dataset, path=None, force=False, quiet=True, unzip=False, licenses=[], download_notice=None
    ):
        """Downloads all files for a dataset.

        Args:
            dataset: The string identifier of the dataset, in the format [owner]/[dataset-name].
            path: The path to download the dataset to.
            force: Force the download if the file already exists (default is False).
            quiet: Suppress verbose output (default is True).
            unzip: If True, unzip files upon download (default is False).
            licenses: A list of license names, e.g. ['CC-BY-SA-4.0'].
            download_notice: Optional server-provided notice to display before downloading.
        """
        if dataset is None:
            raise ValueError("A dataset must be specified")
        owner_slug, dataset_slug, dataset_version_number = self.split_dataset_string(dataset)
        if path is None:
            effective_path = self.get_default_download_dir("datasets", owner_slug, dataset_slug)
        else:
            effective_path = path

        self._print_dataset_url_and_license(
            owner_slug, dataset_slug, dataset_version_number, licenses, download_notice=download_notice
        )

        with self.build_kaggle_client() as kaggle:
            request = ApiDownloadDatasetRequest()
            request.owner_slug = owner_slug
            request.dataset_slug = dataset_slug
            request.dataset_version_number = int(dataset_version_number) if dataset_version_number else None
            response = kaggle.datasets.dataset_api_client.download_dataset(request)

        outfile = os.path.join(effective_path, dataset_slug + ".zip")
        if force or self.download_needed(response, outfile, quiet, exact=bool(dataset_version_number)):
            self.download_file(response, outfile, kaggle.http_client(), quiet, not force)

        if unzip:
            _extract_and_remove_zip(outfile, effective_path)

    def _print_dataset_url_and_license(
        self, owner_slug, dataset_slug, dataset_version_number, licenses, download_notice=None
    ):
        if dataset_version_number is None:
            print("Dataset URL: https://www.kaggle.com/datasets/%s/%s" % (owner_slug, dataset_slug))
        else:
            print(
                "Dataset URL: https://www.kaggle.com/datasets/%s/%s/versions/%s"
                % (owner_slug, dataset_slug, dataset_version_number)
            )

        if len(licenses) > 0:
            print("License(s): %s" % (",".join(licenses)))

        if download_notice:
            print("Notice: %s" % download_notice)

    def dataset_download_cli(
        self, dataset, dataset_opt=None, file_name=None, path=None, unzip=False, force=False, quiet=False
    ):
        """A client wrapper for dataset_download_files and dataset_download_file.

        Download a file, a folder, or all files for a dataset.

        Args:
            dataset: The string identifier of the dataset, in the format [owner]/[dataset-name].
            dataset_opt: An alternative option to providing a dataset.
            file_name: A file path or a folder ending in '/' to download recursively.
            path: The path to download the dataset to.
            force: Force the download if the file already exists (default is False).
            quiet: Suppress verbose output (default is False).
            unzip: If True, unzip files upon download (default is False).
        """
        dataset = dataset or dataset_opt

        owner_slug, dataset_slug, dataset_version_number = self.split_dataset_string(dataset)
        request = ApiGetDatasetMetadataRequest()
        request.owner_slug = owner_slug
        request.dataset_slug = dataset_slug
        if dataset_version_number and hasattr(request, "dataset_version_number"):
            request.dataset_version_number = int(dataset_version_number)
        with self.build_kaggle_client() as kaggle:
            response = kaggle.datasets.dataset_api_client.get_dataset_metadata(request)
            if response.error_message:
                raise Exception(response.error_message)
            metadata = response.info
            raw_notice = getattr(response, "download_notice", None)
            download_notice = raw_notice if isinstance(raw_notice, str) and raw_notice else None

        if metadata and metadata.licenses:
            # license_objs format is like: [{ 'name': 'CC0-1.0' }]
            license_objs = metadata.licenses
            licenses = [license_obj.name for license_obj in license_objs if license_obj.name]
        else:
            licenses = ["Error retrieving license. Please visit the Dataset URL to view license information."]

        if file_name is None:
            self.dataset_download_files(
                dataset,
                path=path,
                unzip=unzip,
                force=force,
                quiet=quiet,
                licenses=licenses,
                download_notice=download_notice,
            )
        else:
            self.dataset_download_file(
                dataset,
                file_name,
                path=path,
                force=force,
                quiet=quiet,
                licenses=licenses,
                unzip=unzip,
                download_notice=download_notice,
            )

    def _upload_blob(
        self,
        path: str,
        quiet: bool,
        blob_type: ApiBlobType,
        upload_context: ResumableUploadContext,
        content_type: Optional[str] = None,
    ) -> ResumableFileUpload | str | None:
        """Uploads a file.

        Args:
            path (str): The complete path to the file to upload.
            quiet (bool): Suppress verbose output (default is False).
            blob_type (ApiBlobType): The entity to which the file/blob refers.
            upload_context (ResumableUploadContext): The context for resumable uploads.
            content_type (str): Optional MIME content type, e.g. "text/plain", "image/png"

        Returns:
            Union[ResumableFileUpload, str, None]: A ResumableFileUpload object, a string, or None.
        """
        file_name = os.path.basename(path)
        content_length = os.path.getsize(path)
        last_modified_epoch_seconds = int(os.path.getmtime(path))

        start_blob_upload_request = ApiStartBlobUploadRequest()
        start_blob_upload_request.type = blob_type
        start_blob_upload_request.name = file_name
        start_blob_upload_request.content_length = content_length
        start_blob_upload_request.last_modified_epoch_seconds = last_modified_epoch_seconds
        if content_type:
            start_blob_upload_request.content_type = content_type

        file_upload = upload_context.new_resumable_file_upload(path, start_blob_upload_request)
        for i in range(0, self.MAX_UPLOAD_RESUME_ATTEMPTS):
            if file_upload.upload_complete:
                return file_upload.get_token()

            just_initiated = False
            if not file_upload.can_resume:
                # Initiate upload on Kaggle backend to get the url and token.
                with self.build_kaggle_client() as kaggle:
                    method = kaggle.blobs.blob_api_client.start_blob_upload
                    start_blob_upload_response = self.with_retry(method)(file_upload.start_blob_upload_request)
                    file_upload.upload_initiated(cast(ApiStartBlobUploadResponse, start_blob_upload_response))
                    just_initiated = True

            upload_response = cast(ApiStartBlobUploadResponse, file_upload.start_blob_upload_response)
            resume_attempt = file_upload.can_resume and not just_initiated
            upload_result = self.upload_complete(path, upload_response.create_url, quiet, resume=resume_attempt)
            if upload_result == ResumableUploadResult.INCOMPLETE:
                continue  # Continue (i.e., retry/resume) only if the upload is incomplete.

            if upload_result == ResumableUploadResult.EXPIRED:
                # The session can no longer be resumed, so drop it and initiate a
                # new one on the next attempt to restart the upload from scratch.
                file_upload.upload_expired()
                continue

            if upload_result == ResumableUploadResult.COMPLETE:
                file_upload.upload_completed()
            break

        result: str = file_upload.get_token()
        return result

    def dataset_create_version(
        self,
        folder: str,
        version_notes: str,
        quiet: bool = False,
        convert_to_csv: bool = True,
        delete_old_versions: bool = False,
        dir_mode: str = "skip",
        ignore_patterns: Optional[List[str]] = None,
    ) -> ApiCreateDatasetResponse:
        """Creates a new version of a dataset.

        Args:
            folder (str): The folder containing the dataset configuration and data files.
            version_notes (str): The notes to add for the version.
            quiet (bool): Suppress verbose output (default is False).
            convert_to_csv (bool): If True, convert data to CSV on upload.
            delete_old_versions (bool): If True, delete old versions of the dataset.
            dir_mode (str): What to do with directories: "skip" - ignore; "zip" - compress and upload.

        Returns:
            ApiCreateDatasetResponse: An ApiCreateDatasetResponse object.
        """
        if not os.path.isdir(folder):
            raise ValueError("Invalid folder: " + folder)

        meta_file = self.get_dataset_metadata_file(folder)

        # read json
        with open(meta_file, encoding="utf-8-sig") as f:
            meta_data = _load_metadata_json(f)
        ref = self.get_or_default(meta_data, "id", None)
        id_no = self.get_or_default(meta_data, "id_no", None)
        if not ref and not id_no:
            raise ValueError("ID or slug must be specified in the metadata")
        elif ref and ref == self.config_values[self.CONFIG_NAME_USER] + "/INSERT_SLUG_HERE":
            raise ValueError("Default slug detected, please change values before uploading")

        subtitle = meta_data.get("subtitle")
        if subtitle and (len(subtitle) < 20 or len(subtitle) > 80):
            raise ValueError("Subtitle length must be between 20 and 80 characters")
        resources = meta_data.get("resources")
        if resources:
            self.validate_resources(folder, resources)

        description = meta_data.get("description")
        defaults: List[str] = []
        keywords = cast(List[str], self.get_or_default(meta_data, "keywords", defaults))

        body = ApiCreateDatasetVersionRequestBody()
        body.version_notes = version_notes
        body.subtitle = subtitle
        body.description = description
        body.files = []
        body.category_ids = keywords
        body.delete_old_versions = delete_old_versions

        with self.build_kaggle_client() as kaggle:
            if id_no:
                request: Union[ApiCreateDatasetVersionByIdRequest, ApiCreateDatasetVersionRequest] = (
                    ApiCreateDatasetVersionByIdRequest()
                )
                request.id = int(cast(str, id_no))
                message = kaggle.datasets.dataset_api_client.create_dataset_version_by_id
            else:
                dataset = cast(str, ref)
                self.validate_dataset_string(dataset)
                ref_list = dataset.split("/")
                owner_slug = ref_list[0]
                dataset_slug = ref_list[1]
                request = ApiCreateDatasetVersionRequest()
                request.owner_slug = owner_slug
                request.dataset_slug = dataset_slug
                message = kaggle.datasets.dataset_api_client.create_dataset_version
            request.body = body
            with ResumableUploadContext() as upload_context:
                self.upload_files(
                    body,
                    resources,
                    folder,
                    ApiBlobType.DATASET,
                    upload_context,
                    quiet,
                    dir_mode,
                    ignore_patterns,
                )
                response = cast(ApiCreateDatasetResponse, self.with_retry(message)(request))
                return response

    def dataset_create_version_cli(
        self,
        folder,
        version_notes,
        quiet=False,
        convert_to_csv=True,
        delete_old_versions=False,
        dir_mode="skip",
        ignore_patterns=None,
    ):
        """A client wrapper for creating a new version of a dataset.

        Args:
            folder: The folder containing the dataset configuration and data files.
            version_notes: The notes to add for the version.
            quiet: Suppress verbose output (default is False).
            convert_to_csv: If True, convert data to CSV on upload.
            delete_old_versions: If True, delete old versions of the dataset.
            dir_mode: What to do with directories: "skip" - ignore; "zip" - compress and upload.
            ignore_patterns: Patterns of files/dirs to ignore.
        """
        folder = folder or os.getcwd()
        result = self.dataset_create_version(
            folder,
            version_notes,
            quiet=quiet,
            convert_to_csv=convert_to_csv,
            delete_old_versions=delete_old_versions,
            dir_mode=dir_mode,
            ignore_patterns=ignore_patterns,
        )

        if result is None:
            print("Dataset version creation error: See previous output")
        elif result.invalidTags:
            print(
                ("The following are not valid tags and could not be added to " "the dataset: ")
                + str(result.invalidTags)
            )
        elif result.status.lower() == "ok":
            print("Dataset version is being created. Please check progress at " + result.url)
        else:
            raise ValueError("Dataset version creation error: " + result.error)

    def dataset_delete(self, owner_slug: str | None, dataset_slug: str, no_confirm: bool = False) -> bool:
        """Deletes a dataset.

        Args:
            owner_slug (str): The owner of the dataset.
            dataset_slug (str): The slug of the dataset.
            no_confirm (bool): If True, skip confirmation (default is False).

        Returns:
            bool: True if deleted, False if cancelled.
        """

        if not owner_slug:
            owner_slug = self.get_config_value(self.CONFIG_NAME_USER) or ""

        if not no_confirm:
            if not self.confirmation(f"delete the dataset: {owner_slug}/{dataset_slug}"):
                print("Deletion cancelled")
                return False

        with self.build_kaggle_client() as kaggle:
            request = ApiDeleteDatasetRequest()
            request.owner_slug = owner_slug
            request.dataset_slug = dataset_slug
            kaggle.datasets.dataset_api_client.delete_dataset(request)
        return True

    def kernels_delete(self, kernel: str, no_confirm: bool = False) -> None:
        """Deletes a kernel.

        Args:
            kernel (str): The string identifier of the kernel, in the format [owner]/[kernel-name].
            no_confirm (bool): If True, skip confirmation (default is False).

        Returns:
            None:
        """
        if kernel is None:
            raise ValueError("A kernel must be specified")
        # Tolerate a trailing slash like datasets delete does ("owner/slug/" == "owner/slug").
        kernel = kernel[:-1] if kernel.endswith("/") and len(kernel) > 1 else kernel
        owner_slug, kernel_slug, kernel_version = self.parse_kernel_string(kernel)
        if kernel_version is not None:
            raise ValueError(
                f"Deleting individual kernel versions is not supported (specified version: '{kernel_version}'). "
                f"To delete the entire kernel, run: kaggle kernels delete {owner_slug}/{kernel_slug}"
            )

        if not owner_slug.strip():
            raise ValueError("A kernel owner is required. Specify the kernel as <owner>/<kernel-name>.")
        kernel_ref = f"{owner_slug}/{kernel_slug}"
        self.validate_kernel_string(kernel_ref)

        if not no_confirm:
            if not self.confirmation(f"delete the kernel: {kernel_ref}"):
                print("Deletion cancelled")
                return

        with self.build_kaggle_client() as kaggle:
            request = ApiDeleteKernelRequest()
            request.user_name = owner_slug
            request.kernel_slug = kernel_slug
            kaggle.kernels.kernels_api_client.delete_kernel(request)
            print(f"Kernel {kernel_ref} deleted successfully")

    def kernels_delete_cli(self, kernel: str, no_confirm: bool = False) -> None:
        """A client wrapper for deleting a kernel.

        Args:
            kernel (str): The string identifier of the kernel, in the format [owner]/[kernel-name].
            no_confirm (bool): If True, skip confirmation (default is False).

        Returns:
            None:
        """
        self.kernels_delete(kernel, no_confirm)

    def dataset_delete_cli(self, dataset: str, no_confirm: bool = False) -> None:
        """A client wrapper for deleting a dataset.

        Args:
            dataset (str): The string identifier of the dataset, in the format [owner]/[dataset-name].
            no_confirm (bool): If True, automatically confirm the deletion (default is False).

        Returns:
            None:
        """
        if dataset is None:
            raise ValueError("A dataset must be specified")
        owner_slug, dataset_slug, dataset_version = self.split_dataset_string(dataset)
        if dataset_version is not None and dataset_version.strip() != "":
            target_slug = f"{owner_slug}/{dataset_slug}" if owner_slug else dataset_slug
            raise ValueError(
                f"Deleting individual dataset versions is not supported (specified version: '{dataset_version}'). "
                f"To delete the entire dataset, run: kaggle datasets delete {target_slug}"
            )

        if self.dataset_delete(owner_slug, dataset_slug, no_confirm):
            print(f'Dataset "{dataset}" deleted successfully.')

    def dataset_initialize(self, folder: str) -> str:
        """Initializes a folder with a dataset configuration (metadata) file.

        Args:
            folder (str): The folder in which to initialize the metadata file.

        Returns:
            str: The path to the newly created metadata file.
        """
        if not os.path.isdir(folder):
            raise ValueError("Invalid folder: " + folder)

        ref = self.config_values[self.CONFIG_NAME_USER] + "/INSERT_SLUG_HERE"
        licenses = []
        default_license = {"name": "CC0-1.0"}
        licenses.append(default_license)

        meta_data = {"title": "INSERT_TITLE_HERE", "id": ref, "licenses": licenses}
        meta_file = os.path.join(folder, self.DATASET_METADATA_FILE)
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(meta_data, f, indent=2)

        print("Data package template written to: " + meta_file)
        return meta_file

    def dataset_initialize_cli(self, folder=None):
        folder = folder or os.getcwd()
        self.dataset_initialize(folder)

    def dataset_create_new(
        self,
        folder: str,
        public: bool = False,
        quiet: bool = False,
        convert_to_csv: bool = True,
        dir_mode: str = "skip",
        ignore_patterns: Optional[List[str]] = None,
    ) -> ApiCreateDatasetResponse:
        """Creates a new dataset.

        This is similar to creating a new version of a dataset, but it also
        requires additional metadata such as the license and owner.

        Args:
            folder (str): The folder from which to get the metadata file.
            public (bool): Whether the dataset should be public.
            quiet (bool): Suppress verbose output (default is False).
            convert_to_csv (bool): If True, convert data to comma-separated values.
            dir_mode (str): What to do with directories: "skip" - ignore; "zip" - compress and upload.

        Returns:
            ApiCreateDatasetResponse: An ApiCreateDatasetResponse object.
        """
        if not os.path.isdir(folder):
            raise ValueError("Invalid folder: " + folder)

        meta_file = self.get_dataset_metadata_file(folder)

        # read json
        with open(meta_file, encoding="utf-8-sig") as f:
            meta_data = _load_metadata_json(f)
        ref = cast(str, self.get_or_fail(meta_data, "id"))
        title = cast(str, self.get_or_fail(meta_data, "title"))
        licenses = cast(List[Dict[str, str]], self.get_or_fail(meta_data, "licenses"))
        ref_list = ref.split("/")
        owner_slug = ref_list[0]
        dataset_slug = ref_list[1]

        # validations
        if ref == self.config_values[self.CONFIG_NAME_USER] + "/INSERT_SLUG_HERE":
            raise ValueError("Default slug detected, please change values before uploading")
        if title == "INSERT_TITLE_HERE":
            raise ValueError("Default title detected, please change values before uploading")
        if len(licenses) != 1:
            raise ValueError("Please specify exactly one license")
        if len(dataset_slug) < 6 or len(dataset_slug) > 50:
            raise ValueError("The dataset slug must be between 6 and 50 characters")
        if len(title) < 6 or len(title) > 50:
            raise ValueError("The dataset title must be between 6 and 50 characters")
        resources = meta_data.get("resources")
        if resources:
            self.validate_resources(folder, resources)

        license_name = self.get_or_fail(licenses[0], "name")
        description = meta_data.get("description")
        keywords = cast(List[str], self.get_or_default(meta_data, "keywords", []))

        subtitle = meta_data.get("subtitle")
        if subtitle and (len(subtitle) < 20 or len(subtitle) > 80):
            raise ValueError("Subtitle length must be between 20 and 80 characters")

        found = True
        try:
            self.dataset_status(ref)
        except HTTPError as e:
            found = False
        if found:
            resp = ApiCreateDatasetResponse()
            resp.status = "error"
            resp.error = (
                f'The requested slug "{dataset_slug}" is already in use by a dataset. Please choose another slug.'
            )
            return resp

        request = ApiCreateDatasetRequest()
        request.title = title
        request.slug = dataset_slug
        request.owner_slug = owner_slug
        request.license_name = license_name
        request.subtitle = subtitle
        request.description = description
        request.files = []
        request.is_private = not public
        # request.convert_to_csv=convert_to_csv
        request.category_ids = keywords

        with ResumableUploadContext() as upload_context:
            self.upload_files(
                request,
                resources,
                folder,
                ApiBlobType.DATASET,
                upload_context,
                quiet,
                dir_mode,
                ignore_patterns,
            )

            with self.build_kaggle_client() as kaggle:
                retry_request = ApiCreateDatasetRequest()
                retry_request.title = title
                retry_request.slug = dataset_slug
                retry_request.owner_slug = owner_slug
                retry_request.license_name = license_name
                retry_request.subtitle = subtitle
                retry_request.description = description
                retry_request.files = request.files
                retry_request.is_private = not public
                retry_request.category_ids = keywords
                response = self.with_retry(kaggle.datasets.dataset_api_client.create_dataset)(retry_request)
                result = cast(ApiCreateDatasetResponse, response)
                if result.error == "":
                    result.error = None
                return result

    def dataset_create_new_cli(
        self,
        folder=None,
        public=False,
        quiet=False,
        convert_to_csv=True,
        dir_mode="skip",
        ignore_patterns=None,
    ):
        """A client wrapper for creating a new dataset.

        Args:
            folder: The folder from which to get the metadata file.
            public: Whether the dataset should be public.
            quiet: Suppress verbose output (default is False).
            convert_to_csv: If True, convert data to comma-separated values.
            dir_mode: What to do with directories: "skip" - ignore; "zip" - compress and upload.
            ignore_patterns: Patterns of files/dirs to ignore.
        """
        folder = folder or os.getcwd()
        result = self.dataset_create_new(folder, public, quiet, convert_to_csv, dir_mode, ignore_patterns)
        if result.invalidTags:
            print(
                "The following are not valid tags and could not be added to " "the dataset: " + str(result.invalidTags)
            )
        if result.status.lower() == "ok":
            if public:
                print("Your public Dataset is being created. Please check " "progress at " + result.url)
            else:
                print("Your private Dataset is being created. Please check " "progress at " + result.url)
        else:
            raise ValueError("Dataset creation error: " + result.error)

    def _resume_marker_path(self, outfile):
        """Path of the sidecar file that records the identity of an in-progress download."""
        return outfile + ".kaggle-partial"

    def _read_resume_marker(self, outfile):
        """Return the persisted resume marker dict for ``outfile``, or None if absent/invalid."""
        try:
            with open(self._resume_marker_path(outfile), "r") as marker:
                data = json.load(marker)
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    def _write_resume_marker(self, outfile, validator, size):
        """Persist the current object's identity next to a partially-downloaded file.

        Without an identity token (``validator``) a future run cannot prove the
        partial belongs to the current object, so no marker is written (and any
        stale one is removed) to keep cross-invocation resume disabled.
        """
        if validator is None:
            self._clear_resume_marker(outfile)
            return
        try:
            with open(self._resume_marker_path(outfile), "w") as marker:
                json.dump({"validator": validator, "size": size}, marker)
        except OSError:
            pass  # Best effort: at worst we simply cannot resume this file later.

    def _clear_resume_marker(self, outfile):
        """Remove the resume marker for ``outfile`` if present."""
        try:
            os.remove(self._resume_marker_path(outfile))
        except OSError:
            pass

    def _can_resume_partial(self, outfile, resume, resumable, validator, size):
        """Whether an existing local file is a verified partial of the current object.

        Returns True only when appending to ``outfile`` is provably safe: resume
        was requested, the server supports ranges, we have an identity token, and
        a persisted marker matches that token (and the expected total size) while
        the local file is strictly shorter than the remote object.
        """
        if not (resume and resumable) or validator is None:
            return False
        if not os.path.isfile(outfile):
            return False
        marker = self._read_resume_marker(outfile)
        if not marker or marker.get("validator") != validator:
            return False
        if size is not None and marker.get("size") != size:
            return False
        part_size = os.path.getsize(outfile)
        if size is not None:
            return 0 < part_size < size
        return part_size > 0

    def download_file(
        self, response, outfile, http_client, quiet=True, resume=False, chunk_size=1048576, max_retries=5, timeout=300
    ):
        """Downloads a file to an output file, streaming in chunks with automatic retry on failure.

        A resume (HTTP Range request appended to the existing file) is only performed
        when the local bytes are proven to belong to the current remote object: either
        because it is an in-process retry of the same download, or because a persisted
        ``.kaggle-partial`` marker records a matching identity token (ETag/Last-Modified)
        and total size. This prevents silently corrupting or keeping a stale file when
        the remote object has changed between runs.

        Args:
            response: The response object to download.
            outfile: The output file to which to download.
            http_client: The Kaggle HTTP client to use.
            quiet: Suppress verbose output (default is True).
            chunk_size: The size of the chunk to stream.
            resume: Whether to resume an existing download.
            max_retries: Maximum number of retry attempts on network errors (default is 5).
            timeout: Timeout in seconds for each chunk read operation (default is 300).
        """

        outpath = os.path.dirname(outfile)
        if not os.path.exists(outpath):
            os.makedirs(outpath)

        # Get file metadata
        content_length = response.headers.get("Content-Length")
        size = int(content_length) if content_length else None
        last_modified = response.headers.get("Last-Modified")
        if last_modified is None:
            remote_date = datetime.now()
        else:
            remote_date = datetime.strptime(response.headers["Last-Modified"], "%a, %d %b %Y %H:%M:%S %Z")
        remote_date_timestamp = time.mktime(remote_date.timetuple())

        # Check if file is resumable
        resumable = "Accept-Ranges" in response.headers and response.headers["Accept-Ranges"] == "bytes"

        # Identity token used to prove a local partial belongs to the *current*
        # remote object before we resume (append) onto it. Prefer the strong
        # ETag; fall back to Last-Modified. May be None if the server sends
        # neither, in which case cross-invocation resume is disabled.
        resume_validator = response.headers.get("ETag") or last_modified

        # Retry loop for handling network errors
        retry_count = 0
        download_url = response.url
        original_method = response.request.method if hasattr(response, "request") else "GET"

        # Preserve original request headers for authentication
        original_headers = {}
        if hasattr(response, "request") and hasattr(response.request, "headers"):
            original_headers = dict(response.request.headers)

        while retry_count <= max_retries:
            try:
                # Check file existence inside loop (may be created during retry)
                file_exists = os.path.isfile(outfile)

                # Decide whether to resume an existing file or start fresh.
                #
                # Appending only makes sense when the bytes already on disk belong
                # to the *same* remote object we are fetching now. We allow that
                # only for an in-process retry (same download session) or when a
                # persisted resume marker proves the local partial was written for
                # the current object. Otherwise a stale file from an older/newer
                # version would be silently corrupted (remote grew) or kept as-is
                # (remote shrank). See the method docstring.
                resume_from_partial = retry_count == 0 and self._can_resume_partial(
                    outfile, resume, resumable, resume_validator, size
                )

                if retry_count > 0 or resume_from_partial:
                    size_read = os.path.getsize(outfile) if file_exists else 0
                    open_mode = "ab"

                    if size is not None and size_read == size:
                        # Every byte is already present (e.g. a retry that had in
                        # fact completed). Finalize instead of re-downloading.
                        os.utime(outfile, times=(remote_date_timestamp, remote_date_timestamp))
                        self._clear_resume_marker(outfile)
                        if not quiet:
                            print("File already downloaded completely.")
                        return

                    if not quiet:
                        if size is not None:
                            remaining = f" ({size - size_read} bytes left)"
                        else:
                            remaining = ""
                        if retry_count > 0:
                            print(f"Retry {retry_count}/{max_retries}: Resuming from {size_read} bytes{remaining}...")
                        else:
                            print(f"Resuming from {size_read} bytes{remaining}...")

                    # Request with Range header for resume, preserving authentication.
                    # If-Range asks the server to return the full object (200) instead
                    # of a partial (206) if it changed underneath us, so we never
                    # append across a version boundary.
                    retry_headers = original_headers.copy()
                    retry_headers["Range"] = f"bytes={size_read}-"
                    if resume_validator is not None:
                        retry_headers["If-Range"] = resume_validator
                    response = requests.request(
                        original_method,
                        download_url,
                        headers=retry_headers,
                        stream=True,
                        timeout=timeout,
                    )

                    if response.status_code == 206:
                        pass  # Partial content: safe to append from size_read.
                    elif response.status_code == 200:
                        # Range ignored or object changed (If-Range miss): the body
                        # is the whole current object, so overwrite from scratch.
                        size_read = 0
                        open_mode = "wb"
                        self._write_resume_marker(outfile, resume_validator, size)
                    elif response.status_code == 416:
                        # Range Not Satisfiable (local file >= remote size).
                        # Discard the stale bytes and re-request the full object.
                        response.close()
                        response = requests.request(
                            original_method,
                            download_url,
                            headers=original_headers,
                            stream=True,
                            timeout=timeout,
                        )
                        response.raise_for_status()
                        size_read = 0
                        open_mode = "wb"
                        self._write_resume_marker(outfile, resume_validator, size)
                    else:
                        # Any other status (e.g. 403 once the signed URL has expired,
                        # or a 5xx) carries an error body rather than file content.
                        # Raise instead of overwriting, so the partial file and its
                        # resume marker survive for a later attempt.
                        response.raise_for_status()
                        raise requests.exceptions.HTTPError(
                            f"Unexpected status code {response.status_code} when resuming download",
                            response=response,
                        )
                else:
                    size_read = 0
                    open_mode = "wb"
                    # Persist object identity up front so a later invocation can
                    # safely resume this file if the download is interrupted.
                    self._write_resume_marker(outfile, resume_validator, size)

                    if not quiet:
                        print("Downloading " + os.path.basename(outfile) + " to " + outpath)

                # Download with progress bar
                with tqdm(
                    total=size, initial=size_read, unit="B", unit_scale=True, unit_divisor=1024, disable=quiet
                ) as pbar:
                    with open(outfile, open_mode) as out:
                        # TODO: Delete this test after all API methods are converted.
                        if type(response).__name__ == "HTTPResponse":
                            while True:
                                data = response.read(chunk_size)
                                if not data:
                                    break
                                out.write(data)
                                out.flush()  # Ensure data is written to disk
                                size_read += len(data)
                                pbar.update(len(data))
                        else:
                            for data in response.iter_content(chunk_size):
                                if not data:
                                    break
                                out.write(data)
                                out.flush()  # Ensure data is written to disk
                                size_read += len(data)
                                pbar.update(len(data))

                # Download completed successfully
                if not quiet:
                    print("\n", end="")

                os.utime(outfile, times=(remote_date_timestamp, remote_date_timestamp))

                # Verify file size (only when Content-Length was provided)
                if size is not None:
                    final_size = os.path.getsize(outfile)
                    if final_size != size:
                        error_msg = f"Downloaded file size ({final_size}) does not match expected size ({size})"
                        if not quiet:
                            print(f"\n{error_msg}")
                        raise ValueError(error_msg)

                # Completed and verified: drop the resume marker so this file is
                # never treated as a resumable partial on a future run.
                self._clear_resume_marker(outfile)

                # Success - exit retry loop
                break

            except (
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                requests.exceptions.ChunkedEncodingError,
                requests.exceptions.HTTPError,
                urllib3_exceptions.ProtocolError,
                urllib3_exceptions.ReadTimeoutError,
                OSError,
            ) as e:

                retry_count += 1

                if retry_count > max_retries:
                    if not quiet:
                        print(f"\nDownload failed after {max_retries} retries.")
                        print(f"Error: {type(e).__name__}: {str(e)}")
                        print(f"Partial file saved at: {outfile}")
                        print(f"You can resume by running the same command again.")
                    raise

                # Use Retry-After header for 429 responses when available
                if self._is_rate_limited(e):
                    http_error = cast(HTTPError, e)
                    retry_delay = self._get_retry_after_delay(http_error.response)
                    if retry_delay is not None:
                        backoff_time = retry_delay
                        self.logger.info(
                            "Rate limited (429). Retry-After: %.1f seconds (attempt %d/%d)",
                            backoff_time,
                            retry_count,
                            max_retries,
                        )
                    else:
                        backoff_time = min(2**retry_count + random(), 60)
                        self.logger.info(
                            "Rate limited (429). No valid Retry-After header; "
                            "backing off %.1f seconds (attempt %d/%d)",
                            backoff_time,
                            retry_count,
                            max_retries,
                        )
                    if not quiet:
                        print(
                            f"\nRate limited (HTTP 429). Retrying in {backoff_time:.1f} seconds... "
                            f"(attempt {retry_count}/{max_retries})"
                        )
                else:
                    # Calculate backoff time (exponential with jitter)
                    backoff_time = min(2**retry_count + random(), 60)  # Cap at 60 seconds
                    if not quiet:
                        print(f"\nConnection error: {type(e).__name__}: {str(e)}")
                        print(f"Retrying in {backoff_time:.1f} seconds... (attempt {retry_count}/{max_retries})")

                time.sleep(backoff_time)

                # Ensure file exists for resume
                if not os.path.isfile(outfile):
                    open(outfile, "a").close()

                continue

    def kernels_list(
        self,
        page: int = 1,
        page_size: int = 20,
        dataset: Optional[str] = None,
        competition: Optional[str] = None,
        parent_kernel: Optional[str] = None,
        search: Optional[str] = None,
        mine: bool = False,
        user: Optional[str] = None,
        language: Optional[str] = None,
        kernel_type: Optional[str] = None,
        output_type: Optional[str] = None,
        sort_by: Optional[str] = None,
    ) -> list[ApiKernelMetadata | None] | None:
        """Lists kernels based on a set of search criteria.

        Args:
            page (int): The page of results to return (default is 1).
            page_size (int): The number of results per page (default is 20).
            dataset (Optional[str]): If defined, filter to this dataset (default is None).
            competition (Optional[str]): If defined, filter to this competition (default is None).
            parent_kernel (Optional[str]): If defined, filter to those with the specified parent.
            search (Optional[str]): A custom search string to pass to the list query.
            mine (bool): If True, return personal kernels.
            user (Optional[str]): Filter results to a specific user.
            language (Optional[str]): The programming language of the kernel.
            kernel_type (Optional[str]): The type of kernel, one of valid_list_kernel_types.
            output_type (Optional[str]): The output type, one of valid_list_output_types.
            sort_by (Optional[str]): How to sort the result, see valid_list_sort_by for options.

        Returns:
            Union[List[ApiKernelMetadata, None], None]: A list of ApiKernelMetadata objects.
        """
        response = self.kernels_list_with_response(
            page=page,
            page_size=page_size,
            dataset=dataset,
            competition=competition,
            parent_kernel=parent_kernel,
            search=search,
            mine=mine,
            user=user,
            language=language,
            kernel_type=kernel_type,
            output_type=output_type,
            sort_by=sort_by,
        )
        return response.kernels if response else None

    def kernels_list_with_response(
        self,
        page: Optional[int] = None,
        page_size: int = 20,
        dataset: Optional[str] = None,
        competition: Optional[str] = None,
        parent_kernel: Optional[str] = None,
        search: Optional[str] = None,
        mine: bool = False,
        user: Optional[str] = None,
        language: Optional[str] = None,
        kernel_type: Optional[str] = None,
        output_type: Optional[str] = None,
        sort_by: Optional[str] = None,
        page_token: Optional[str] = None,
    ) -> ApiListKernelsResponse:
        if page and int(page) <= 0:
            raise ValueError("Page number must be >= 1")

        page_size = int(page_size)
        if page_size <= 0:
            raise ValueError("Page size must be >= 1")
        if page_size > 100:
            page_size = 100

        if language and language not in self.valid_list_languages:
            raise ValueError("Invalid language specified. Valid options are " + str(self.valid_list_languages))

        if kernel_type and kernel_type not in self.valid_list_kernel_types:
            raise ValueError("Invalid kernel type specified. Valid options are " + str(self.valid_list_kernel_types))

        if output_type and output_type not in self.valid_list_output_types:
            raise ValueError("Invalid output type specified. Valid options are " + str(self.valid_list_output_types))

        if sort_by:
            if sort_by not in self.valid_list_sort_by:
                raise ValueError("Invalid sort by type specified. Valid options are " + str(self.valid_list_sort_by))
            if sort_by == "relevance" and search == "":
                raise ValueError("Cannot sort by relevance without a search term.")
            sort_by_val = self.lookup_enum(KernelsListSortType, KernelsListSortType.HOTNESS, sort_by)
        else:
            sort_by_val = KernelsListSortType.HOTNESS

        self.validate_dataset_string(dataset)
        self.validate_kernel_string(parent_kernel)

        group = "everyone"
        if mine:
            group = "profile"
        group_val = self.lookup_enum(KernelsListViewType, KernelsListViewType.EVERYONE, group)

        filter_names = self._KERNELS_LIST_FILTER_NAMES
        with self.build_kaggle_client() as kaggle:
            request = ApiListKernelsRequest()
            self._set_paging(request, page_size, page_token, page)
            request.group = group_val
            request.user = user or ""
            request.language = filter_names[language or "all"]
            request.kernel_type = filter_names[kernel_type or "all"]
            request.output_type = filter_names[output_type or "all"]
            request.sort_by = sort_by_val
            request.dataset = dataset or ""
            request.competition = competition or ""
            request.parent_kernel = parent_kernel or ""
            request.search = search or ""
            return kaggle.kernels.kernels_api_client.list_kernels(request)

    def kernels_list_cli(
        self,
        mine=False,
        page=None,
        page_size=20,
        page_token=None,
        search=None,
        csv_display=False,
        parent=None,
        competition=None,
        dataset=None,
        user=None,
        language=None,
        kernel_type=None,
        output_type=None,
        sort_by=None,
        output_format=None,
    ):
        """A client wrapper for kernels_list.

        This method is a client wrapper for the kernels_list function.
        Please see the kernels_list function for a description of the arguments.

        Args:
            mine: If True, return personal kernels.
            page_size: The number of results per page (default is 20).
            page_token: The page token for pagination.
            search: A custom search string to pass to the list query.
            csv_display: If True, print comma-separated values instead of a table.
            parent: If defined, filter to those with the specified parent.
            competition: If defined, filter to this competition (default is None).
            dataset: If defined, filter to this dataset (default is None).
            user: Filter results to a specific user.
            language: The programming language of the kernel.
            kernel_type: The type of kernel, one of valid_list_kernel_types.
            output_type: The output type, one of valid_list_output_types.
            sort_by: How to sort the result, see valid_list_sort_by for options.
            output_format: The output format to use.
        """
        if page is not None and page_token is not None:
            raise ValueError("Cannot specify both page and page_token")

        response = self.kernels_list_with_response(
            page=page,
            page_size=page_size,
            page_token=page_token,
            search=search,
            mine=mine,
            dataset=dataset,
            competition=competition,
            parent_kernel=parent,
            user=user,
            language=language,
            kernel_type=kernel_type,
            output_type=output_type,
            sort_by=sort_by,
        )
        kernels = response.kernels if response else None
        if response and response.next_page_token:
            print("Next Page Token = {}".format(response.next_page_token))
        fields = ["ref", "title", "author", "lastRunTime", "totalVotes"]
        if kernels:
            self.print_results(
                kernels,
                fields,
                csv_display=csv_display,
                output_format=output_format,
            )
        else:
            print("Not found")

    def quota_view(self):
        """Fetches the current user's weekly GPU and TPU accelerator quota.

        Returns:
            An ApiGetAcceleratorQuotaStatisticsResponse with quota_refresh_time,
            gpu_quota, and tpu_quota fields.
        """
        with self.build_kaggle_client() as kaggle:
            return kaggle.kernels.kernels_api_client.get_accelerator_quota_statistics(
                ApiGetAcceleratorQuotaStatisticsRequest()
            )

    def quota_view_cli(self, csv_display=False, output_format=None):
        """A client wrapper for quota_view.

        Args:
            csv_display: If True, print comma-separated values instead of a table.
            output_format: The output format to use.
        """
        response = self.quota_view()
        refresh_time = response.quota_refresh_time
        if refresh_time is not None and refresh_time.utcoffset() is None:
            # The SDK returns UTC timestamps without timezone information.
            refresh_time = refresh_time.replace(tzinfo=timezone.utc)
        refresh = refresh_time.isoformat() if refresh_time is not None else ""
        rows = []
        for name, quota in (("GPU", response.gpu_quota), ("TPU", response.tpu_quota)):
            if quota is None:
                continue
            used_hours = quota.time_used.total_seconds() / 3600
            total_hours = quota.total_time_allowed.total_seconds() / 3600
            rows.append(
                SimpleNamespace(
                    resource=name,
                    used=f"{used_hours:.2f}h",
                    remaining=f"{max(0.0, total_hours - used_hours):.2f}h",
                    total=f"{total_hours:.2f}h",
                    refresh_at=refresh,
                )
            )
        if not rows:
            print("No quota information available")
            return
        fields = ["resource", "used", "remaining", "total", "refreshAt"]
        self.print_results(
            rows,
            fields,
            csv_display=csv_display,
            output_format=output_format,
        )

    def search(
        self,
        query: str,
        document_types: Optional[list[str]] = None,
        sort_by: Optional[str] = None,
        mine: bool = False,
        page_size: int = 20,
        page_token: Optional[str] = None,
    ) -> ListEntitiesResponse:
        """Searches across Kaggle content using a single unified query.

        Searches competitions, datasets, notebooks, models, users, and
        discussions in one request and returns a page of ranked results.

        Args:
            query (str): The free-text search query (required).
            document_types (Optional[list[str]]): The content types to restrict results
                to. Valid values are in valid_search_document_types. If omitted, all
                CLI-supported content types are searched (rather than every backend
                document type such as comments, blogs, or courses).
            sort_by (Optional[str]): How to sort results, one of valid_search_sort_by
                (default is "relevance").
            mine (bool): If True, restrict the search to the current user's own content.
            page_size (int): The number of results per page (default is 20, max is 100).
            page_token (Optional[str]): The page token for pagination.

        Returns:
            ListEntitiesResponse: The response with documents and next_page_token.
        """
        query = query.strip() if query else ""
        if not query:
            raise ValueError("A search query must be specified")

        page_size = int(page_size)
        if page_size <= 0:
            raise ValueError("Page size must be >= 1")
        if page_size > 100:
            page_size = 100

        # Default to the CLI-supported content types (rather than sending an empty
        # filter, which would let the backend include unrenderable types such as
        # comments, blogs, and courses). The backend's canonical ranking still
        # orders the mixed results; we only constrain which types are in the pool.
        if not document_types:
            document_types = self.valid_search_document_types
        resolved_types = self._resolve_search_document_types(document_types)
        order_by = self._resolve_search_sort_by(sort_by)

        with self.build_kaggle_client() as kaggle:
            request = ListEntitiesRequest()
            self._set_paging(request, page_size, page_token)
            request.canonical_order_by = order_by
            filters = ListEntitiesFilters()
            filters.query = query
            filters.document_types = resolved_types
            if mine:
                filters.list_type = ApiListType.API_LIST_TYPE_YOUR_WORK
            request.filters = filters
            return kaggle.search.search_api_client.list_entities(request)

    def search_cli(
        self,
        query,
        document_type=None,
        sort_by=None,
        mine=False,
        page_size=20,
        page_token=None,
        csv_display=False,
        output_format=None,
    ):
        """A client wrapper for search.

        Args:
            query: The free-text search query (required).
            document_type: A comma-separated list of content types to restrict to.
            sort_by: How to sort results, one of valid_search_sort_by.
            mine: If True, restrict the search to the current user's own content.
            page_size: The number of results per page (default is 20).
            page_token: The page token for pagination.
            csv_display: If True, print comma-separated values instead of a table.
            output_format: The output format to use.
        """
        document_types = document_type.split(",") if document_type else None
        response = self.search(
            query=query,
            document_types=document_types,
            sort_by=sort_by,
            mine=mine,
            page_size=page_size,
            page_token=page_token,
        )
        documents = response.documents if response else None
        if response and response.next_page_token:
            print("Next Page Token = {}".format(response.next_page_token))
        if documents:
            rows = [self._search_document_to_row(document) for document in documents]
            fields = ["type", "ref", "title", "owner", "votes"]
            self.print_results(
                rows,
                fields,
                csv_display=csv_display,
                output_format=output_format,
            )
        else:
            print("No matches found")

    def _resolve_search_document_types(self, document_types: Optional[list[str]]) -> list[DocumentType]:
        """Resolves user-supplied content-type names to DocumentType enum values.

        Args:
            document_types (Optional[list[str]]): The list of type names to resolve.

        Returns:
            list[DocumentType]: The resolved, de-duplicated enum values (empty for all types).
        """
        if not document_types:
            return []
        # notebook/kernel and discussion are CLI names that don't match their
        # DocumentType members (KERNEL, TOPIC); everything else is resolved by
        # lookup_enum. The supported set gates out backend types the CLI cannot
        # render (comment, blog, course, ...).
        aliases = {"notebook": "kernel", "kernel": "kernel", "discussion": "topic"}
        supported = set(self.valid_search_document_types) | set(aliases)
        resolved: list[DocumentType] = []
        for raw in document_types:
            key = raw.strip().lower()
            if key.endswith("s"):
                key = key[:-1]
            if key not in supported:
                raise ValueError(
                    "Invalid document type '%s' specified. Valid options are %s"
                    % (raw.strip(), str(self.valid_search_document_types))
                )
            value = self.lookup_enum(DocumentType, DocumentType.DOCUMENT_TYPE_UNSPECIFIED, aliases.get(key, key))
            if value not in resolved:
                resolved.append(value)
        return resolved

    def _resolve_search_sort_by(self, sort_by: Optional[str]) -> ListSearchContentOrderBy:
        """Resolves a user-supplied sort name to a ListSearchContentOrderBy enum value.

        Args:
            sort_by (Optional[str]): The sort name to resolve (default is "relevance").

        Returns:
            ListSearchContentOrderBy: The resolved enum value.
        """
        if not sort_by:
            sort_by = "relevance"
        if sort_by not in self.valid_search_sort_by:
            raise ValueError(
                "Invalid sort by '%s' specified. Valid options are %s" % (sort_by, str(self.valid_search_sort_by))
            )
        if sort_by == "relevance":
            # ListSearchContentOrderBy has no RELEVANCE member; UNSPECIFIED is the
            # backend's default relevance ranking.
            return ListSearchContentOrderBy.LIST_SEARCH_CONTENT_ORDER_BY_UNSPECIFIED
        return self.lookup_enum(
            ListSearchContentOrderBy,
            ListSearchContentOrderBy.LIST_SEARCH_CONTENT_ORDER_BY_UNSPECIFIED,
            sort_by,
        )

    def _search_document_to_row(self, document: ListEntitiesDocument) -> "SimpleNamespace":
        """Normalizes a mixed-type search document into a flat row for display.

        Args:
            document (ListEntitiesDocument): A single search result document.

        Returns:
            SimpleNamespace: A row with type, ref, title, owner, and votes attributes.
        """
        owner = self._search_document_owner(document)
        return SimpleNamespace(
            type=self._search_document_type_label(document.document_type),
            ref=self._search_document_ref(document, owner),
            title=document.title or "",
            owner=owner or "-",
            votes=document.votes if document.votes is not None else 0,
        )

    def _search_document_owner(self, document: ListEntitiesDocument) -> Optional[str]:
        """Extracts the owner handle for a search document, if any.

        Args:
            document (ListEntitiesDocument): A single search result document.

        Returns:
            Optional[str]: The owner user name or organization slug, or None.
        """
        if document.document_type == DocumentType.USER:
            return None
        if document.owner_user is not None and document.owner_user.user_name:
            return document.owner_user.user_name
        if document.owner_organization is not None and document.owner_organization.slug:
            return document.owner_organization.slug
        return None

    def _search_document_ref(self, document: ListEntitiesDocument, owner: Optional[str]) -> str:
        """Builds a CLI-usable reference for a search document.

        Datasets, notebooks, and models are referenced as ``owner/slug``; competitions
        and users are referenced by their slug alone.

        Args:
            document (ListEntitiesDocument): A single search result document.
            owner (Optional[str]): The pre-computed owner handle for the document.

        Returns:
            str: The reference string.
        """
        slug = document.slug or ""
        owner_slug_types = (
            DocumentType.DATASET,
            DocumentType.KERNEL,
            DocumentType.MODEL,
            DocumentType.BENCHMARK,
        )
        if document.document_type in owner_slug_types and owner and slug:
            return "%s/%s" % (owner, slug)
        if slug:
            return slug
        return str(document.id) if document.id else ""

    def _search_document_type_label(self, document_type: DocumentType) -> str:
        """Returns a friendly, user-facing label for a document type.

        Args:
            document_type (DocumentType): The document type enum value.

        Returns:
            str: A lowercase label such as "notebook" or "discussion".
        """
        # Only KERNEL and TOPIC need a user-facing label that differs from their
        # enum name; everything else uses the built-in enum name.
        overrides = {DocumentType.KERNEL: "notebook", DocumentType.TOPIC: "discussion"}
        if document_type in overrides:
            return overrides[document_type]
        return document_type.name.replace("DOCUMENT_TYPE_", "").lower()

    def kernels_list_files(self, kernel, page_token=None, page_size=20):
        """Lists files for a kernel.

        Args:
            kernel: The string identifier of the kernel, in the format owner/kernel-slug or owner/kernel-slug/version.
            page_token: The page token for pagination.
            page_size: The number of items per page.
        """
        if kernel is None:
            raise ValueError("A kernel must be specified")
        user_name, kernel_slug, kernel_version_number = self.parse_kernel_string(kernel)

        with self.build_kaggle_client() as kaggle:
            request = ApiListKernelFilesRequest()
            request.kernel_slug = kernel_slug
            request.user_name = user_name
            if kernel_version_number:
                request.version_label = self._kernel_version_label(kernel_version_number)
            self._set_paging(request, page_size, page_token)
            return kaggle.kernels.kernels_api_client.list_kernel_files(request)

    def kernels_list_files_cli(
        self, kernel, kernel_opt=None, csv_display=False, page_token=None, page_size=20, output_format=None
    ):
        """A client wrapper for kernel_list_files.

        Args:
            kernel: The string identifier of the kernel, in the format owner/kernel-slug or owner/kernel-slug/version.
            kernel_opt: An alternative option to providing a kernel.
            csv_display: If True, print comma-separated values instead of a table.
            page_token: The page token for pagination.
            page_size: The number of items per page.
            output_format: The output format to use.
        """
        kernel = kernel or kernel_opt
        result = self.kernels_list_files(kernel, page_token, page_size)

        if result is None:
            print("No files found")
            return

        next_page_token = result.nextPageToken
        if next_page_token:
            print("Next Page Token = {}".format(next_page_token))
        fields = ["name", "size", "creationDate"]
        self.print_results(
            result.files,
            fields,
            csv_display=csv_display,
            output_format=output_format,
        )

    def kernels_initialize(self, folder: str) -> str:
        """Initializes a new kernel in a specified folder from a template.

        This method creates a new kernel in a specified folder from a template,
        including JSON metadata that is populated with values from the configuration.

        Args:
            folder (str): The path to the folder.

        Returns:
            str: The path to the newly created metadata file.
        """
        if not os.path.isdir(folder):
            raise ValueError("Invalid folder: " + folder)

        resources = []
        resource = {"path": "INSERT_SCRIPT_PATH_HERE"}
        resources.append(resource)

        username = cast(str, self.get_config_value(self.CONFIG_NAME_USER))
        meta_data: Dict[str, Union[str, List[str]]] = {
            "id": username + "/INSERT_KERNEL_SLUG_HERE",
            "title": "INSERT_TITLE_HERE",
            "code_file": "INSERT_CODE_FILE_PATH_HERE",
            "language": "python",
            "kernel_type": "Pick one of: {" + ",".join(x for x in self.valid_push_kernel_types) + "}",
            "is_private": "true",
            "enable_gpu": "false",
            "enable_tpu": "false",
            "enable_internet": "true",
            "machine_shape": "",
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        meta_file = os.path.join(folder, self.KERNEL_METADATA_FILE)
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(meta_data, f, indent=2)

        return meta_file

    def kernels_initialize_cli(self, folder=None):
        """A client wrapper for kernels_initialize.

        If the folder is not provided, it defaults to the current working directory.

        Args:
            folder: The path to the folder (defaults to the current working directory).
        """
        folder = folder or os.getcwd()
        meta_file = self.kernels_initialize(folder)
        print("Kernel metadata template written to: " + meta_file)

    def kernels_push(
        self, folder: str, timeout: Optional[str] = None, acc: Optional[str] = None, no_run: bool = False
    ) -> ApiSaveKernelResponse:
        """Pushes a kernel to Kaggle.

        This method reads the metadata file and kernel files from a notebook,
        validates both, and uses the Kernel API to push the kernel to Kaggle.

        Args:
            folder (str): The path to the folder.
            timeout (Optional[str]): The maximum run time in seconds.
            acc (Optional[str]): The type of accelerator to use for the kernel run. If set, this value overrides boolean
                settings for GPU/TPU found in the metadata file. Retired shapes such as "NvidiaTeslaP100"
                are accepted but warn, since the server runs the session on a replacement instead.
            no_run (bool): Save a new version without executing the notebook, the equivalent of Quick Save in
                the web UI. The default is to save and run.

        Returns:
            ApiSaveKernelResponse: An ApiSaveKernelResponse object.
        """
        if not os.path.isdir(folder):
            raise ValueError("Invalid folder: " + folder)

        meta_file = os.path.join(folder, self.KERNEL_METADATA_FILE)
        if not os.path.isfile(meta_file):
            raise ValueError("Metadata file not found: " + str(meta_file))

        with open(meta_file, encoding="utf-8-sig") as f:
            meta_data = _load_metadata_json(f)

        title = self.get_or_default(meta_data, "title", None)
        if title and len(cast(str, title)) < 5:
            raise ValueError("Title must be at least five characters")

        code_path = self.get_or_default(meta_data, "code_file", "")
        if not code_path:
            raise ValueError("A source file must be specified in the metadata")

        code_file = os.path.join(folder, cast(str, code_path))
        if not os.path.isfile(code_file):
            raise ValueError("Source file not found: " + str(code_file))

        slug = meta_data.get("id")
        id_no = meta_data.get("id_no")
        if not slug and not id_no:
            raise ValueError("ID or slug must be specified in the metadata")
        if slug:
            owner, kernel_slug, version = self.parse_kernel_string(slug)
            if version is not None:
                raise ValueError("Kernel metadata 'id' (slug) cannot contain a version")

            if title:
                as_slug = slugify(cast(str, title))
                if kernel_slug.lower() != as_slug:
                    print(
                        "Your kernel title does not resolve to the specified "
                        "id. This may result in surprising behavior. We "
                        "suggest making your title something that resolves to "
                        "the specified id. See %s for more information on "
                        "how slugs are determined." % "https://en.wikipedia.org/wiki/Clean_URL#Slug"
                    )

        language = self.get_or_default(meta_data, "language", "")
        if language not in self.valid_push_language_types:
            raise ValueError(
                "A valid language must be specified in the metadata. Valid "
                "options are " + str(self.valid_push_language_types)
            )

        kernel_type = self.get_or_default(meta_data, "kernel_type", "")
        if kernel_type not in self.valid_push_kernel_types:
            raise ValueError(
                "A valid kernel type must be specified in the metadata. Valid "
                "options are " + str(self.valid_push_kernel_types)
            )

        dataset_sources = cast(List[str], self.get_or_default(meta_data, "dataset_sources", []))
        for source in dataset_sources:
            self.validate_dataset_string(source)

        kernel_sources = cast(List[str], self.get_or_default(meta_data, "kernel_sources", []))
        for source in kernel_sources:
            self.validate_kernel_string(source)

        model_sources = cast(List[str], self.get_or_default(meta_data, "model_sources", []))
        for source in model_sources:
            self.validate_model_instance_version_string(source)

        docker_pinning_type = self.get_or_default(meta_data, "docker_image_pinning_type", None)
        if docker_pinning_type is not None and docker_pinning_type not in self.valid_push_pinning_types:
            raise ValueError(
                "If specified, the docker_image_pinning_type must be " "one of " + str(self.valid_push_pinning_types)
            )

        with open(code_file, encoding="utf-8") as f:
            script_body = f.read()

        machine_shape = acc if acc else self.get_or_default(meta_data, "machine_shape", None)
        if acc:
            enable_tpu = acc.lower().startswith("tpu")
        else:
            enable_tpu = self.get_bool(meta_data, "enable_tpu", False) or (
                isinstance(machine_shape, str) and machine_shape.lower().startswith("tpu")
            )
        if kernel_type == "notebook":
            json_body = json.loads(script_body)
            if "cells" in json_body:
                for cell in json_body["cells"]:
                    if "outputs" in cell and cell["cell_type"] == "code":
                        cell["outputs"] = []
                    # The spec allows a list of strings,
                    # but the server expects just one
                    if "source" in cell and isinstance(cell["source"], list):
                        cell["source"] = "".join(cell["source"])
            if enable_tpu:
                notebook_metadata = json_body.get("metadata")
                kaggle_metadata = notebook_metadata.get("kaggle") if isinstance(notebook_metadata, dict) else None
                if isinstance(kaggle_metadata, dict):
                    kaggle_metadata.pop("dockerImageVersionId", None)
            script_body = json.dumps(json_body)

        with self.build_kaggle_client() as kaggle:
            request = ApiSaveKernelRequest()
            request.id = id_no
            request.slug = slug
            request.new_title = self.get_or_default(meta_data, "title", None)  # type: ignore[assignment]
            request.text = script_body
            request.language = language
            request.kernel_type = kernel_type
            request.is_private = self.get_bool(meta_data, "is_private", True)
            request.enable_gpu = self.get_bool(meta_data, "enable_gpu", False)
            request.enable_tpu = enable_tpu
            request.enable_internet = self.get_bool(meta_data, "enable_internet", True)
            request.dataset_data_sources = dataset_sources
            request.competition_data_sources = self.get_or_default(meta_data, "competition_sources", [])
            request.kernel_data_sources = kernel_sources
            request.model_data_sources = model_sources
            request.category_ids = self.get_or_default(meta_data, "keywords", [])
            request.docker_image_pinning_type = docker_pinning_type  # type: ignore[assignment]
            request.docker_image = None if enable_tpu else self.get_or_default(meta_data, "docker_image", None)
            if timeout:
                request.session_timeout_seconds = int(timeout)
            # The allowed names are in an enum that is not currently included in kagglesdk.
            request.machine_shape = machine_shape
            _warn_if_retired_accelerator(request.machine_shape)
            if no_run:
                request.kernel_execution_type = KernelExecutionType.QUICK_SAVE
            # Without the type hint, mypy thinks save_kernel() has type Any when checking warn_return_any.
            response: ApiSaveKernelResponse = kaggle.kernels.kernels_api_client.save_kernel(request)
            return response

    def kernels_push_cli(self, folder, timeout, acc, no_run=False):
        """A client wrapper for kernels_push.

        Args:
            folder: The path to the folder.
            timeout: The maximum run time in seconds.
            acc: The accelerator to use.
            no_run: Save a new version without running the notebook.
        """
        folder = folder or os.getcwd()
        result = self.kernels_push(folder, timeout, acc, no_run)

        if result is None:
            print("Kernel push error: see previous output")
        elif not result.error:
            if result.invalidTags:
                print(
                    "The following are not valid tags and could not be added "
                    "to the kernel: " + str(result.invalidTags)
                )
            if result.invalidDatasetSources:
                print(
                    "The following are not valid dataset sources and could not "
                    "be added to the kernel: " + str(result.invalidDatasetSources)
                )
            if result.invalidCompetitionSources:
                print(
                    "The following are not valid competition sources and could "
                    "not be added to the kernel: " + str(result.invalidCompetitionSources)
                )
            if result.invalidKernelSources:
                print(
                    "The following are not valid kernel sources and could not "
                    "be added to the kernel: " + str(result.invalidKernelSources)
                )

            # A quick save never starts the notebook, so pointing at run progress would be wrong.
            if no_run:
                outcome, where = "saved without running", "See"
            else:
                outcome, where = "pushed", "Please check progress at"

            if result.versionNumber:
                print("Kernel version %s successfully %s.  %s %s" % (result.versionNumber, outcome, where, result.url))
            else:
                # Shouldn't happen but didn't test exhaustively
                print("Kernel version successfully %s.  %s %s" % (outcome, where, result.url))
        else:
            raise ValueError("Kernel push error: " + result.error)

    def kernels_pull(self, kernel, path, metadata=False, quiet=True):
        """Pulls a kernel to a specified path.

        This method pulls a kernel, including a metadata file (if metadata is True)
        and associated files, to a specified path.

        Args:
            kernel: The kernel to pull.
            path: The path to which to pull the files.
            metadata: If True, also pull the metadata.
            quiet: Suppress verbose output (default is True).
        """
        existing_metadata = None
        if kernel is None:
            if path is None:
                existing_metadata_path = os.path.join(os.getcwd(), self.KERNEL_METADATA_FILE)
            else:
                existing_metadata_path = os.path.join(path, self.KERNEL_METADATA_FILE)
            if os.path.exists(existing_metadata_path):
                with open(existing_metadata_path, encoding="utf-8-sig") as f:
                    existing_metadata = _load_metadata_json(f)
                    kernel = existing_metadata["id"]
                    if "INSERT_KERNEL_SLUG_HERE" in kernel:
                        raise ValueError("A kernel must be specified")
                    else:
                        print("Using kernel " + kernel)

        owner_slug, kernel_slug, version = self.parse_kernel_string(kernel)

        if path is None:
            effective_path = self.get_default_download_dir("kernels", owner_slug, kernel_slug)
        else:
            effective_path = path

        if not os.path.exists(effective_path):
            os.makedirs(effective_path)

        with self.build_kaggle_client() as kaggle:
            request = ApiGetKernelRequest()
            request.user_name = owner_slug
            request.kernel_slug = kernel_slug
            if version:
                request.version_label = self._kernel_version_label(version)

            response = kaggle.kernels.kernels_api_client.get_kernel(request)

        blob = response.blob

        if os.path.isfile(effective_path):
            effective_dir = os.path.dirname(effective_path)
        else:
            effective_dir = effective_path
        metadata_path = os.path.join(effective_dir, self.KERNEL_METADATA_FILE)

        if not os.path.isfile(effective_path):
            language = blob.language.lower()
            kernel_type = blob.kernel_type.lower()

            file_name = None
            if existing_metadata:
                file_name = existing_metadata["code_file"]
            elif os.path.isfile(metadata_path):
                with open(metadata_path, encoding="utf-8-sig") as f:
                    local_metadata = _load_metadata_json(f)
                # Reuse code_file only if the folder holds this same kernel; another kernel's file would be overwritten.
                local_id = str(local_metadata.get("id", "")).lower().split("/")[:2]
                if local_id == [owner_slug.lower(), kernel_slug.lower()]:
                    file_name = local_metadata["code_file"]

            if not file_name or file_name == "INSERT_CODE_FILE_PATH_HERE":
                extension = None
                if kernel_type == "script":
                    if language == "python":
                        extension = ".py"
                    elif language == "r":
                        extension = ".R"
                    elif language == "rmarkdown":
                        extension = ".Rmd"
                    elif language == "sqlite":
                        extension = ".sql"
                    elif language == "julia":
                        extension = ".jl"
                elif kernel_type == "notebook":
                    if language == "python":
                        extension = ".ipynb"
                    elif language == "r":
                        extension = ".irnb"
                    elif language == "julia":
                        extension = ".ijlnb"
                if extension:
                    file_name = blob.slug + extension
                else:
                    file_name = None

            if file_name is None:
                print(
                    "Unknown language %s + kernel type %s - please report this "
                    "on the kaggle-cli github issues" % (language, kernel_type)
                )
                print("Saving as a python file, even though this may not be the " "correct language")
                file_name = "script.py"
            script_path = os.path.join(effective_path, file_name)
        else:
            script_path = effective_path
            file_name = os.path.basename(effective_path)

        with open(script_path, "w", encoding="utf-8") as f:
            f.write(blob.source)

        if metadata:
            data = {}
            server_metadata = response.metadata
            data["id"] = server_metadata.ref
            data["id_no"] = server_metadata.id
            data["title"] = server_metadata.title
            data["code_file"] = file_name
            data["language"] = server_metadata.language
            data["kernel_type"] = server_metadata.kernel_type
            data["is_private"] = server_metadata.is_private
            data["enable_gpu"] = server_metadata.enable_gpu
            data["enable_tpu"] = server_metadata.enable_tpu
            data["enable_internet"] = server_metadata.enable_internet
            data["keywords"] = server_metadata.category_ids
            data["dataset_sources"] = server_metadata.dataset_data_sources
            data["kernel_sources"] = server_metadata.kernel_data_sources
            data["competition_sources"] = server_metadata.competition_data_sources
            data["model_sources"] = server_metadata.model_data_sources
            data["docker_image"] = server_metadata.docker_image
            data["machine_shape"] = server_metadata.machine_shape
            with open(metadata_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)

            return effective_dir
        else:
            return script_path

    def kernels_pull_cli(self, kernel, kernel_opt=None, path=None, metadata=False):
        """Client wrapper for kernels_pull."""
        kernel = kernel or kernel_opt
        effective_path = self.kernels_pull(kernel, path=path, metadata=metadata, quiet=False)
        if metadata:
            print("Source code and metadata downloaded to " + effective_path)
        else:
            print("Source code downloaded to " + effective_path)

    def _kernel_access_denied_error(
        self,
        owner_slug: str,
        kernel_slug: str,
        version: Optional[str] = None,
        action: str = "access",
    ) -> ValueError:
        """Build the error for a 401/403 answer to a kernel request.

        The API gives the same answer for a slug that does not exist and for a notebook the caller is not
        allowed to see, so the message names the kernel as it was resolved (a bare slug is resolved to the
        configured user, and a version given in the reference is kept) and the account the request was made
        as, and lists both causes.
        """
        user = (getattr(self, "config_values", None) or {}).get(self.CONFIG_NAME_USER)
        account = f"'{user}'" if user else "the account in your credentials"
        kernel_ref = f"{owner_slug}/{kernel_slug}" if owner_slug else kernel_slug
        if version:
            kernel_ref = f"{kernel_ref}/{version}"
        return ValueError(
            f"Cannot {action} kernel '{kernel_ref}' (Permission 'kernels.get' was denied). "
            "Either no notebook has this slug or your account may not see it. "
            "Check the slug against the notebook URL (kaggle.com/code/OWNER/KERNEL-SLUG); for a benchmark task, "
            "the benchmark_task_slug from get_benchmark_leaderboard can differ from it, so use the URL. "
            f"A private notebook must be owned by or shared with {account}."
        )

    def kernels_output(
        self,
        kernel: str,
        path: str,
        file_pattern: Optional[str] = None,
        force: bool = False,
        quiet: bool = True,
        page_token: Optional[str] = None,
        page_size: int = 20,
    ) -> Tuple[List[str], str]:
        """Retrieves the output for a specified kernel.

        Args:
            kernel (str): The kernel for which to retrieve the output.
            path (str): The path to which to pull the files.
            file_pattern (str): Optional regex pattern to match against filenames. Only files matching the pattern will be downloaded.
            force (bool): If True, force an overwrite if the output already exists (default is False).
            quiet (bool): Suppress verbose output (default is True).
            page_token (str): Optional page token for downloading a specific page of output files.
            page_size (int): The number of items to request per page.

        Returns:
            Tuple[List[str], str]: A tuple containing a list of output files and a string indicating the response status.
        """
        if kernel is None:
            raise ValueError("A kernel must be specified")
        owner_slug, kernel_slug, version = self.parse_kernel_string(kernel)

        if path is None:
            target_dir = self.get_default_download_dir("kernels", owner_slug, kernel_slug, "output")
        else:
            target_dir = path

        if not os.path.exists(target_dir):
            os.makedirs(target_dir)

        if not os.path.isdir(target_dir):
            raise ValueError("You must specify a directory for the kernels output")

        if file_pattern is not None:
            try:
                compiled_pattern = re.compile(file_pattern)
            except re.error as e:
                raise ValueError(f"Invalid regex pattern '{file_pattern}': {e}")
        else:
            compiled_pattern = None

        token = page_token
        with self.build_kaggle_client() as kaggle:
            request = ApiListKernelSessionOutputRequest()
            request.user_name = owner_slug
            request.kernel_slug = kernel_slug
            if version:
                request.version_label = self._kernel_version_label(version)
            self._set_paging(request, page_size, token)
            try:
                response = kaggle.kernels.kernels_api_client.list_kernel_session_output(request)
            except HTTPError as e:
                if e.response.status_code in (401, 403):
                    raise self._kernel_access_denied_error(owner_slug, kernel_slug, version)
                raise
            token = response.next_page_token

        outfiles = []
        target_root = os.path.realpath(target_dir)
        for item in response.files or []:
            if compiled_pattern and not compiled_pattern.search(item.file_name):
                continue

            outfile = os.path.join(target_dir, item.file_name)
            # The name is relayed from the notebook's own output listing, so it is
            # not trusted: a "../" or absolute name must not escape the target directory.
            if not _is_within_directory(target_root, os.path.realpath(outfile)):
                raise ValueError(
                    f"Refusing to download '{item.file_name}': resolves outside destination '{target_dir}'"
                )
            outfiles.append(outfile)
            download_response = requests.get(item.url, stream=True, timeout=300)
            # A failed fetch (e.g. an expired signed URL) still has a body, so
            # writing it would save the error page as the output file and still
            # report success. Fail loudly instead, like every other download.
            download_response.raise_for_status()
            # Every version's output is saved under the same names, so when a version is
            # pinned a newer local copy may be another version's; only an exact match counts.
            if force or self.download_needed(download_response, outfile, quiet, exact=bool(version)):
                # Same path as dataset and competition files: streamed in chunks
                # rather than held in memory, checked against Content-Length, and
                # resumed if the connection drops. download_file does not use the
                # client, and the one opened above is already closed.
                self.download_file(download_response, outfile, None, quiet, not force)
                if not quiet:
                    print("Output file downloaded to %s" % outfile)

        while token and page_token is None:
            page_outfiles, token = self.kernels_output(
                kernel,
                path,
                file_pattern=file_pattern,
                force=force,
                quiet=quiet,
                page_token=token,
                page_size=page_size,
            )
            outfiles.extend(page_outfiles)

        log = response.log
        if log and page_token is None:
            outfile = os.path.join(target_dir, kernel_slug + ".log")
            outfiles.append(outfile)
            with open(outfile, "w", encoding="utf-8") as out:
                out.write(log)
            if not quiet:
                print("Kernel log downloaded to %s " % outfile)

        return outfiles, token  # Breaking change, we need to get the token to the UI

    def kernels_output_cli(
        self,
        kernel,
        kernel_opt=None,
        path=None,
        force=False,
        quiet=False,
        file_pattern=None,
        page_token=None,
        page_size=20,
    ):
        """A client wrapper for kernels_output.

        This method is a client wrapper for the kernels_output function.
        Please see the kernels_output function for a description of the arguments.

        Args:
            kernel: The kernel for which to retrieve the output.
            kernel_opt: An alternative option to providing a kernel.
            path: The path to which to pull the files.
            force: If True, force an overwrite if the output already exists (default is False).
            quiet: Suppress verbose output (default is False).
            file_pattern: Regex pattern to match against filenames. Only files matching the pattern will be downloaded.
            page_token: Page token for downloading a specific page of output files.
            page_size: The number of items to request per page.
        """
        kernel = kernel or kernel_opt
        _, token = self.kernels_output(
            kernel, path, file_pattern, force, quiet, page_token=page_token, page_size=page_size
        )
        if token:
            print(f"Next page token: {token}")

    def kernels_status(self, kernel):
        """Gets the status of a kernel.

        Args:
            kernel: The kernel for which to get the status.

        Returns:
            The status of the kernel.
        """
        if kernel is None:
            raise ValueError("A kernel must be specified")
        owner_slug, kernel_slug, version = self.parse_kernel_string(kernel)

        with self.build_kaggle_client() as kaggle:
            request = ApiGetKernelSessionStatusRequest()
            request.user_name = owner_slug
            request.kernel_slug = kernel_slug
            if version:
                request.version_label = self._kernel_version_label(version)
            try:
                return kaggle.kernels.kernels_api_client.get_kernel_session_status(request)
            except HTTPError as e:
                if e.response.status_code in (401, 403):
                    raise self._kernel_access_denied_error(owner_slug, kernel_slug, version)
                raise

    def kernels_status_cli(self, kernel, kernel_opt=None):
        """A client wrapper for kernel_status.

        Args:
            kernel: The kernel for which to get the status.
            kernel_opt: An additional option from the client, if the kernel is not defined.
        """
        kernel = kernel or kernel_opt
        response = self.kernels_status(kernel)
        status = response.status
        message = response.failure_message
        if message:
            print('%s has status "%s"' % (kernel, status))
            print('Failure message: "%s"' % message)
        else:
            print('%s has status "%s"' % (kernel, status))

    def kernels_logs(self, kernel: str | None) -> str:
        """Retrieves the execution log for a specified kernel.

        Args:
            kernel (str): The kernel identifier in the format owner/kernel-slug or owner/kernel-slug/version.

        Returns:
            str: The log content from the requested version's session, or the latest session
                when no version is given.
        """
        if kernel is None:
            raise ValueError("A kernel must be specified")
        owner_slug, kernel_slug, version = self.parse_kernel_string(kernel)

        with self.build_kaggle_client() as kaggle:
            request = ApiListKernelSessionOutputRequest()
            request.user_name = owner_slug
            request.kernel_slug = kernel_slug
            if version:
                request.version_label = self._kernel_version_label(version)
            try:
                response = kaggle.kernels.kernels_api_client.list_kernel_session_output(request)
            except HTTPError as e:
                if e.response.status_code in (401, 403):
                    raise self._kernel_access_denied_error(owner_slug, kernel_slug, version)
                raise
        return response.log or ""

    # Sentinel value emitted by the streaming endpoint to signal end-of-stream.
    _LOG_STREAM_END_SENTINEL = "END_OF_LOG"

    def kernels_logs_stream(self, kernel: str | None) -> Iterator[Dict[str, str]]:
        """Stream execution logs for a kernel via the midtier logs endpoint.

        `GET /api/v1/kernels/logs/stream/{owner}/{slug}` adapts to the session
        state: while the session is running it proxies the upstream SSE feed
        (`Content-Type: text/event-stream`, JSON `{stream_name, time, data}`
        events terminated by an `END_OF_LOG` sentinel); once the session is
        done it returns the persisted log blob from GCS with a non-SSE
        content type. We branch on `Content-Type` and yield uniform
        `{"data": ...}` events either way.

        Args:
            kernel: The kernel identifier in the format owner/kernel-slug or owner/kernel-slug/version.

        Yields:
            Dict[str, str]: Parsed event payloads.
        """
        if kernel is None:
            raise ValueError("A kernel must be specified")
        owner_slug, kernel_slug, version = self.parse_kernel_string(kernel)
        # This endpoint takes the version as a query parameter; putting it in the path returns 404.
        params = {"versionLabel": self._kernel_version_label(version)} if version else None

        with self.build_kaggle_client() as kaggle:
            http = kaggle._http_client
            http._init_session()
            base = http._endpoint if http._env == KaggleEnv.PROD else f"{http._endpoint}/api"
            url = f"{base}/v1/kernels/logs/stream/{owner_slug}/{kernel_slug}"

            headers = dict(http._session.headers)
            headers["Accept"] = "text/event-stream, */*"
            headers.pop("Content-Type", None)

            try:
                response = http._session.get(url, stream=True, headers=headers, auth=http._session.auth, params=params)
                response.raise_for_status()
            except HTTPError as e:
                if e.response is not None and e.response.status_code in (401, 403):
                    raise self._kernel_access_denied_error(owner_slug, kernel_slug, version, action="stream logs for")
                raise

            try:
                content_type = (response.headers.get("Content-Type") or "").lower()
                if content_type.startswith("text/event-stream"):
                    yield from self._iter_sse_events(response)
                else:
                    yield from self._iter_blob_lines(response)
            finally:
                response.close()

    def _iter_sse_events(self, response) -> Iterator[Dict[str, str]]:
        """Parse `data:` lines from a live SSE response, stopping on the sentinel."""
        for raw_line in response.iter_lines(decode_unicode=True):
            if not raw_line or not raw_line.startswith("data:"):
                continue
            payload = raw_line[len("data:") :].lstrip()
            if payload == self._LOG_STREAM_END_SENTINEL:
                return
            try:
                yield json.loads(payload)
            except json.JSONDecodeError:
                yield {"data": payload}

    def _iter_blob_lines(self, response) -> Iterator[Dict[str, str]]:
        """Yield events from a non-SSE blob (completed session fallback).

        The midtier serves the persisted GCS log as a JSON array of
        `{stream_name, time, data}` objects — the same shape as live SSE
        events. Parsing and yielding each entry lets the CLI render
        completed-session output the same way as a live stream (one
        `data` value per line) instead of dumping raw JSON. Unknown
        blob formats fall back to line-by-line so callers still see
        something readable.
        """
        body = response.text
        try:
            payload = json.loads(body)
        except (json.JSONDecodeError, ValueError):
            for line in body.splitlines():
                if line:
                    yield {"data": line}
            return

        events = payload if isinstance(payload, list) else [payload]
        for event in events:
            if isinstance(event, dict):
                yield event

    # `--follow` reconnects on transient network drops (e.g. load-balancer
    # idle timeouts). On reconnect the server replays the stream from the
    # beginning, so we dedup by counting events handled so far.
    _LOG_STREAM_MAX_FAILURES = 5
    _LOG_STREAM_RECONNECT_DELAY_SEC = 1

    def kernels_logs_cli(self, kernel, kernel_opt=None, follow=False, interval=None):
        """Print kernel execution logs to stdout.

        In one-shot mode (default) prints the persisted log blob for the
        requested version's session, or the latest one when no version is
        given. In `--follow` mode attaches to the midtier
        SSE log stream and prints log lines as they are produced by the
        running session, exiting when the server signals end-of-stream.
        Transient connection drops are retried transparently; the server
        replays from the beginning on reconnect and already-seen events
        are skipped.

        Args:
            kernel: The kernel for which to retrieve the logs.
            kernel_opt: An alternative option to providing a kernel.
            follow: If True, attach to the live log stream.
            interval: Deprecated; retained for CLI backwards compatibility.
        """
        del interval  # No longer used; live streaming is push-based.
        kernel = kernel or kernel_opt

        if not follow:
            log = self.kernels_logs(kernel)
            print(log)
            if not log:
                # A queued or running session has no saved log yet; it can only be streamed.
                print(
                    "The log is empty. A queued or running session has no saved log yet; "
                    f"to stream it, run: kaggle kernels logs {kernel} -f",
                    file=sys.stderr,
                )
            return

        seen_count = 0
        failures_without_progress = 0

        while True:
            seen_before = seen_count
            try:
                for index, event in enumerate(self.kernels_logs_stream(kernel)):
                    if index < seen_count:
                        continue
                    seen_count = index + 1
                    data = event.get("data")
                    if data is None:
                        continue
                    print(data, flush=True, end="" if data.endswith("\n") else "\n")
                return
            except (
                requests.exceptions.ChunkedEncodingError,
                requests.exceptions.ConnectionError,
                urllib3_exceptions.ProtocolError,
            ):
                if seen_count == seen_before:
                    failures_without_progress += 1
                else:
                    failures_without_progress = 0
                if failures_without_progress >= self._LOG_STREAM_MAX_FAILURES:
                    print(
                        f"Log stream connection failed {self._LOG_STREAM_MAX_FAILURES} "
                        "times with no new data; giving up.",
                        file=sys.stderr,
                    )
                    return
                # Stay quiet on the first reconnect — the load balancer cuts
                # idle SSE connections every few minutes, so a single retry is
                # the common case and shouldn't be reported as noise.
                if failures_without_progress > 1:
                    print("Log stream connection lost, reconnecting...", file=sys.stderr)
                time.sleep(self._LOG_STREAM_RECONNECT_DELAY_SEC)

    def model_get(self, model: str) -> ApiModel:
        """Gets a model.

        Args:
            model (str): The string identifier of the model, in the format [owner]/[model-name].

        Returns:
            ApiModel: An ApiModel object.
        """
        owner_slug, model_slug = self.split_model_string(model)

        with self.build_kaggle_client() as kaggle:
            request = ApiGetModelRequest()
            request.owner_slug = cast(str, owner_slug)
            request.model_slug = model_slug
            return cast(ApiModel, kaggle.models.model_api_client.get_model(request))

    def model_get_cli(self, model, folder=None):
        """A client wrapper for model_get.

        This method is a client wrapper for the model_get function, with an
        additional option to get a model from the API.

        Args:
            model: The string identifier of the model, in the format [owner]/[model-name].
            folder: The folder in which to download the model metadata file.
        """
        model = self.model_get(model)
        if folder is None:
            self.print_obj(model)
        else:
            meta_file = os.path.join(folder, self.MODEL_METADATA_FILE)

            data = {}
            data["id"] = model.id
            model_ref_split = model.ref.split("/")
            data["ownerSlug"] = model_ref_split[0]
            data["slug"] = model_ref_split[1]
            data["title"] = model.title
            data["subtitle"] = model.subtitle
            data["isPrivate"] = model.is_private  # TODO Test to ensure True default
            data["description"] = model.description
            data["publishTime"] = model.publish_time

            with open(meta_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            print("Metadata file written to {}".format(meta_file))

    def model_list(
        self,
        sort_by: Optional[str] = None,
        search: Optional[str] = None,
        owner: Optional[str] = None,
        page_size: int = 20,
        page_token: Optional[str] = None,
    ) -> list[ApiModel | None] | None:
        """Returns a list of models.

        Args:
            sort_by (Optional[str]): How to sort the result, see valid_model_sort_bys for options.
            search (Optional[str]): A search term to use (default is empty string).
            owner (Optional[str]): The username or organization slug to which to filter the search.
            page_size (int): The page size to return (default is 20).
            page_token (Optional[str]): The page token for pagination.

        Returns:
            Union[List[ApiModel, None], None]: A list of ApiModel objects.
        """
        sort_by_val = ListModelsOrderBy.LIST_MODELS_ORDER_BY_HOTNESS
        if sort_by:
            if sort_by not in self.valid_model_sort_bys:
                raise ValueError("Invalid sort by specified. Valid options are " + str(self.valid_model_sort_bys))
            sort_by_val = self.lookup_enum(ListModelsOrderBy, sort_by_val, sort_by)

        if int(page_size) <= 0:
            raise ValueError("Page size must be >= 1")

        with self.build_kaggle_client() as kaggle:
            request = ApiListModelsRequest()
            request.sort_by = sort_by_val
            request.search = search or ""
            request.owner = owner or ""
            self._set_paging(request, page_size, page_token)
            response = kaggle.models.model_api_client.list_models(request)
            if response.next_page_token:
                print("Next Page Token = {}".format(response.next_page_token))
            result: list[ApiModel | None] | None = response.models
            return result

    def model_list_cli(
        self,
        sort_by=None,
        search=None,
        owner=None,
        page_size=20,
        page_token=None,
        csv_display=False,
        output_format=None,
    ):
        """A client wrapper for model_list.

        Args:
            sort_by: How to sort the result, see valid_model_sort_bys for options.
            search: A search term to use (default is empty string).
            owner: The username or organization slug to which to filter the search.
            page_size: The page size to return (default is 20).
            page_token: The page token for pagination.
            csv_display: If True, print comma-separated values instead of a table.
            output_format: The output format to use.
        """
        models = self.model_list(sort_by, search, owner, page_size, page_token)
        fields = ["id", "ref", "title", "subtitle", "author"]
        if models:
            self.print_results(
                models,
                fields,
                csv_display=csv_display,
                output_format=output_format,
            )
        else:
            print("No models found")

    def model_initialize(self, folder: str) -> str:
        """Initializes a folder with a model configuration (metadata) file.

        Args:
            folder (str): The folder in which to initialize the metadata file.

        Returns:
            str: The path to the newly created metadata file.
        """
        if not os.path.isdir(folder):
            raise ValueError("Invalid folder: " + folder)

        meta_data = {
            "ownerSlug": "INSERT_OWNER_SLUG_HERE",
            "title": "INSERT_TITLE_HERE",
            "slug": "INSERT_SLUG_HERE",
            "subtitle": "",
            "isPrivate": True,
            "description": """# Model Summary

# Model Characteristics

# Data Overview

# Evaluation Results
""",
            "publishTime": "",
            "provenanceSources": "",
        }
        meta_file = os.path.join(folder, self.MODEL_METADATA_FILE)
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(meta_data, f, indent=2)

        print("Model template written to: " + meta_file)
        return meta_file

    def model_initialize_cli(self, folder=None):
        folder = folder or os.getcwd()
        self.model_initialize(folder)

    def model_create_new(self, folder: str) -> ApiCreateModelResponse:
        """Creates a new model.

        Args:
            folder (str): The folder from which to get the metadata file.

        Returns:
            ApiCreateModelResponse: An ApiCreateModelResponse object.
        """
        if not os.path.isdir(folder):
            raise ValueError("Invalid folder: " + folder)

        meta_file = self.get_model_metadata_file(folder)

        # read json
        with open(meta_file, encoding="utf-8-sig") as f:
            meta_data = _load_metadata_json(f)
        owner_slug = self.get_or_fail(meta_data, "ownerSlug")
        slug = self.get_or_fail(meta_data, "slug")
        title = self.get_or_fail(meta_data, "title")
        subtitle = meta_data.get("subtitle")
        is_private = self.get_or_fail(meta_data, "isPrivate")
        description = self.sanitize_markdown(cast(str, self.get_or_fail(meta_data, "description")))
        publish_time = meta_data.get("publishTime")
        provenance_sources = meta_data.get("provenanceSources")

        # validations
        if owner_slug == "INSERT_OWNER_SLUG_HERE":
            raise ValueError("Default ownerSlug detected, please change values before uploading")
        if title == "INSERT_TITLE_HERE":
            raise ValueError("Default title detected, please change values before uploading")
        if slug == "INSERT_SLUG_HERE":
            raise ValueError("Default slug detected, please change values before uploading")
        self._validate_slug_syntax(owner_slug, allow_underscore=True)
        self._validate_slug_syntax(slug, allow_underscore=False)
        if not isinstance(is_private, bool):
            raise ValueError("model.isPrivate must be a boolean")

        if publish_time:
            self.validate_date(publish_time)
            publish_time = datetime.strptime(publish_time, "%Y-%m-%d")
        else:
            publish_time = None

        with self.build_kaggle_client() as kaggle:
            request = ApiCreateModelRequest()
            request.owner_slug = cast(str, owner_slug)
            request.slug = cast(str, slug)
            request.title = cast(str, title)
            request.subtitle = subtitle
            request.is_private = is_private
            request.description = description
            request.publish_time = publish_time
            request.provenance_sources = provenance_sources
            result: ApiCreateModelResponse = kaggle.models.model_api_client.create_model(request)
            return result

    def model_create_new_cli(self, folder=None):
        """A client wrapper for creating a new model.

        Args:
            folder: The folder from which to get the metadata file.
        """
        folder = folder or os.getcwd()
        result = self.model_create_new(folder)

        if result.id:
            print("Your model was created. Id={}. Url={}".format(result.id, result.url))
        else:
            raise ValueError("Model creation error: " + result.error)

    def model_delete(self, model: str, no_confirm: bool) -> Optional[ApiDeleteModelResponse]:
        """Deletes a model.

        Args:
            model (str): The string identifier of the model, in the format [owner]/[model-name].
            no_confirm (bool): If True, skip confirmation (default is False).

        Returns:
            Optional[ApiDeleteModelResponse]: The delete response, or None if cancelled.
        """
        owner_slug, model_slug = self.split_model_string(model)

        if not no_confirm:
            if not self.confirmation(f"delete the model {model}"):
                print("Deletion cancelled")
                return None

        with self.build_kaggle_client() as kaggle:
            request = ApiDeleteModelRequest()
            request.owner_slug = cast(str, owner_slug)
            request.model_slug = model_slug
            result: ApiDeleteModelResponse = kaggle.models.model_api_client.delete_model(request)
            return result

    def model_delete_cli(self, model, no_confirm):
        """A client wrapper for deleting a model.

        Args:
            model: The string identifier of the model, in the format [owner]/[model-name].
            no_confirm: If True, automatically confirm the deletion.
        """
        result = self.model_delete(model, no_confirm)
        if result is None:
            return

        if result.error:
            raise ValueError("Model deletion error: " + result.error)
        else:
            print("The model was deleted.")

    def model_update(self, folder):
        """Updates a model.

        Args:
            folder: The folder from which to get the metadata file.
        """
        if not os.path.isdir(folder):
            raise ValueError("Invalid folder: " + folder)

        meta_file = self.get_model_metadata_file(folder)

        # read json
        with open(meta_file, encoding="utf-8-sig") as f:
            meta_data = _load_metadata_json(f)
        owner_slug = self.get_or_fail(meta_data, "ownerSlug")
        slug = self.get_or_fail(meta_data, "slug")
        title = self.get_or_default(meta_data, "title", None)
        subtitle = self.get_or_default(meta_data, "subtitle", None)
        is_private = self.get_or_default(meta_data, "isPrivate", None)
        description = self.get_or_default(meta_data, "description", None)
        publish_time = self.get_or_default(meta_data, "publishTime", None)
        provenance_sources = self.get_or_default(meta_data, "provenanceSources", None)

        # validations
        if owner_slug == "INSERT_OWNER_SLUG_HERE":
            raise ValueError("Default ownerSlug detected, please change values before uploading")
        if slug == "INSERT_SLUG_HERE":
            raise ValueError("Default slug detected, please change values before uploading")
        self._validate_slug_syntax(owner_slug, allow_underscore=True)
        self._validate_slug_syntax(slug, allow_underscore=False)
        if is_private != None and not isinstance(is_private, bool):
            raise ValueError("model.isPrivate must be a boolean")
        if publish_time:
            self.validate_date(publish_time)

        # mask
        update_mask: Dict[str, List[str]] = {"paths": []}
        if title != None:
            update_mask["paths"].append("title")
        if subtitle != None:
            update_mask["paths"].append("subtitle")
        if is_private != None:
            update_mask["paths"].append("is_private")
        else:
            is_private = True  # default value, not updated
        if description != None:
            description = self.sanitize_markdown(description)
            update_mask["paths"].append("description")

        if publish_time != None and len(publish_time) > 0:
            update_mask["paths"].append("publish_time")
            publish_time = datetime.strptime(publish_time, "%Y-%m-%d")
        else:
            publish_time = None

        if provenance_sources != None and len(provenance_sources) > 0:
            update_mask["paths"].append("provenance_sources")
        else:
            provenance_sources = None

        with self.build_kaggle_client() as kaggle:
            fm = field_mask_pb2.FieldMask(paths=update_mask["paths"])
            request = ApiUpdateModelRequest()
            request.owner_slug = owner_slug
            request.model_slug = slug
            request.title = title  # type: ignore[assignment]
            request.subtitle = subtitle  # type: ignore[assignment]
            request.is_private = is_private
            request.description = description  # type: ignore[assignment]
            request.publish_time = publish_time
            request.provenance_sources = provenance_sources
            request.update_mask = fm if len(update_mask["paths"]) > 0 else None  # type: ignore[assignment]
            return kaggle.models.model_api_client.update_model(request)

    def model_update_cli(self, folder=None):
        """A client wrapper for updating a model.

        Args:
            folder: The folder from which to get the metadata file.
        """
        folder = folder or os.getcwd()
        result = self.model_update(folder)

        if result.id:
            print("Your model was updated. Id={}. Url={}".format(result.id, result.url))
        else:
            raise ValueError("Model update error: " + result.error)

    def model_instance_get(self, model_instance: str) -> ApiModelInstance:
        """Gets a model instance.

        Args:
            model_instance (str): The string identifier of the model instance, in the format [owner]/[model-name]/[framework]/[instance-slug].

        Returns:
            ApiModelInstance: An ApiModelInstance object.
        """
        if model_instance is None:
            raise ValueError("A model instance must be specified")
        owner_slug, model_slug, framework, instance_slug = self.split_model_instance_string(model_instance)

        with self.build_kaggle_client() as kaggle:
            request = ApiGetModelInstanceRequest()
            request.owner_slug = owner_slug
            request.model_slug = model_slug
            request.framework = self.lookup_enum(ModelFramework, ModelFramework.MODEL_FRAMEWORK_API, framework)
            request.instance_slug = instance_slug
            result: ApiModelInstance = kaggle.models.model_api_client.get_model_instance(request)
            return result

    def model_instance_get_cli(self, model_instance, folder=None):
        """A client wrapper for model_instance_get.

        Args:
            model_instance: The string identifier of the model instance, in the format
                [owner]/[model-name]/[framework]/[instance-slug].
            folder: The folder in which to download the model metadata file.
        """
        mi = self.model_instance_get(model_instance)
        if folder is None:
            self.print_obj(mi)
        else:
            meta_file = os.path.join(folder, self.MODEL_INSTANCE_METADATA_FILE)

            owner_slug, model_slug, framework, instance_slug = self.split_model_instance_string(model_instance)

            framework = mi.framework.name
            if not framework.startswith("ModelFramework."):
                framework = "ModelFramework." + framework
            inst_type = mi.model_instance_type.name
            if not inst_type.startswith("ModelInstanceType"):
                inst_type = "ModelInstanceType." + inst_type
            data = {
                "id": mi.id,
                "ownerSlug": owner_slug,
                "modelSlug": model_slug,
                "instanceSlug": mi.slug,
                "framework": self.short_enum_name(framework),
                "overview": mi.overview,
                "usage": mi.usage,
                "licenseName": mi.license_name,
                "fineTunable": mi.fine_tunable,
                "trainingData": mi.training_data,
                "versionId": mi.version_id,
                "versionNumber": mi.version_number,
                "modelInstanceType": self.short_enum_name(inst_type),
            }
            if mi.base_model_instance_information is not None:
                # TODO Test this.
                data["baseModelInstance"] = "{}/{}/{}/{}".format(
                    cast(Owner, mi.base_model_instance_information.owner).slug,
                    mi.base_model_instance_information.model_slug,
                    mi.base_model_instance_information.framework,
                    mi.base_model_instance_information.instance_slug,
                )
            data["externalBaseModelUrl"] = mi.external_base_model_url

            with open(meta_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            print("Metadata file written to {}".format(meta_file))

    def model_instance_initialize(self, folder: str) -> str:
        """Initializes a folder with a model instance configuration (metadata) file.

        Args:
            folder (str): The folder in which to initialize the metadata file.

        Returns:
            str: The path to the newly created metadata file.
        """
        if not os.path.isdir(folder):
            raise ValueError("Invalid folder: " + folder)

        meta_data = {
            "ownerSlug": "INSERT_OWNER_SLUG_HERE",
            "modelSlug": "INSERT_EXISTING_MODEL_SLUG_HERE",
            "instanceSlug": "INSERT_INSTANCE_SLUG_HERE",
            "framework": "INSERT_FRAMEWORK_HERE",
            "overview": "",
            "usage": """# Model Format

# Training Data

# Model Inputs

# Model Outputs

# Model Usage

# Fine-tuning

# Changelog
""",
            "licenseName": "Apache 2.0",
            "fineTunable": False,
            "trainingData": [],
            "modelInstanceType": "Unspecified",
            "baseModelInstanceId": 0,
            "externalBaseModelUrl": "",
        }
        meta_file = os.path.join(folder, self.MODEL_INSTANCE_METADATA_FILE)
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(meta_data, f, indent=2)

        print("Model Instance template written to: " + meta_file)
        return meta_file

    def model_instance_initialize_cli(self, folder):
        folder = folder or os.getcwd()
        self.model_instance_initialize(folder)

    def model_instance_create(
        self,
        folder: str,
        quiet: bool = False,
        dir_mode: str = "skip",
        ignore_patterns: Optional[List[str]] = None,
    ) -> ApiCreateModelResponse:
        """Creates a new model instance.

        Args:
            folder (str): The folder from which to get the metadata file.
            quiet (bool): Suppress verbose output (default is False).
            dir_mode (str): What to do with directories: "skip" - ignore; "zip" - compress and upload.

        Returns:
            ApiCreateModelResponse: An ApiCreateModelResponse object.
        """
        if not os.path.isdir(folder):
            raise ValueError("Invalid folder: " + folder)

        meta_file = self.get_model_instance_metadata_file(folder)

        # read json
        with open(meta_file, encoding="utf-8-sig") as f:
            meta_data = _load_metadata_json(f)
        owner_slug = self.get_or_fail(meta_data, "ownerSlug")
        model_slug = self.get_or_fail(meta_data, "modelSlug")
        instance_slug = self.get_or_fail(meta_data, "instanceSlug")
        framework = self.get_or_fail(meta_data, "framework")
        overview = self.sanitize_markdown(cast(str, self.get_or_default(meta_data, "overview", "")))
        usage = self.sanitize_markdown(cast(str, self.get_or_default(meta_data, "usage", "")))
        license_name = self.get_or_fail(meta_data, "licenseName")
        fine_tunable = self.get_or_default(meta_data, "fineTunable", False)
        training_data: Optional[List[str]] = self.get_or_default(meta_data, "trainingData", [])
        model_instance_type = cast(str, self.get_or_default(meta_data, "modelInstanceType", "Unspecified"))
        base_model_instance = cast(str, self.get_or_default(meta_data, "baseModelInstance", ""))
        external_base_model_url = cast(str, self.get_or_default(meta_data, "externalBaseModelUrl", ""))

        # validations
        if owner_slug == "INSERT_OWNER_SLUG_HERE":
            raise ValueError("Default ownerSlug detected, please change values before uploading")
        if model_slug == "INSERT_EXISTING_MODEL_SLUG_HERE":
            raise ValueError("Default modelSlug detected, please change values before uploading")
        if instance_slug == "INSERT_INSTANCE_SLUG_HERE":
            raise ValueError("Default instanceSlug detected, please change values before uploading")
        if framework == "INSERT_FRAMEWORK_HERE":
            raise ValueError("Default framework detected, please change values before uploading")
        if license_name == "":
            raise ValueError("Please specify a license")
        if not isinstance(fine_tunable, bool):
            raise ValueError("modelInstance.fineTunable must be a boolean")
        if not isinstance(training_data, list):
            raise ValueError("modelInstance.trainingData must be a list")

        body = ApiCreateModelInstanceRequestBody()
        body.framework = self.lookup_enum(ModelFramework, ModelFramework.MODEL_FRAMEWORK_API, framework)
        body.instance_slug = instance_slug
        body.overview = overview
        body.usage = usage
        body.license_name = license_name
        body.fine_tunable = fine_tunable
        body.training_data = training_data
        body.model_instance_type = self.lookup_enum(
            ModelInstanceType, ModelInstanceType.MODEL_INSTANCE_TYPE_UNSPECIFIED, model_instance_type
        )
        body.base_model_instance = base_model_instance
        body.external_base_model_url = external_base_model_url
        body.files = []

        with self.build_kaggle_client() as kaggle:
            request = ApiCreateModelInstanceRequest()
            request.owner_slug = owner_slug
            request.model_slug = model_slug
            request.body = body
            message = kaggle.models.model_api_client.create_model_instance
            with ResumableUploadContext() as upload_context:
                self.upload_files(
                    body,
                    None,
                    folder,
                    ApiBlobType.MODEL,
                    upload_context,
                    quiet,
                    dir_mode,
                    ignore_patterns,
                )
                response = cast(ApiCreateModelResponse, self.with_retry(message)(request))
                return response

    def model_instance_create_cli(self, folder, quiet=False, dir_mode="skip", ignore_patterns=None):
        """A client wrapper for creating a new model instance.

        Args:
            folder: The folder from which to get the metadata file.
            quiet: Suppress verbose output (default is False).
            dir_mode: What to do with directories: "skip" - ignore; "zip" - compress and upload.
            ignore_patterns: Patterns of files/dirs to ignore.
        """
        folder = folder or os.getcwd()
        result = self.model_instance_create(folder, quiet, dir_mode, ignore_patterns)

        if result.id:
            print("Your model instance was created. Id={}. Url={}".format(result.id, result.url))
        else:
            raise ValueError("Model instance creation error: " + result.error)

    def model_instance_delete(self, model_instance: str, no_confirm: bool = False) -> Optional[ApiDeleteModelResponse]:
        """Deletes a model instance.

        Args:
            model_instance (str): The string identifier of the model instance, in the format [owner]/[model-name]/[framework]/[instance-slug].
            no_confirm (bool): If True, skip confirmation (default is False).

        Returns:
            Optional[ApiDeleteModelResponse]: The delete response, or None if cancelled.
        """
        if model_instance is None:
            raise ValueError("A model instance must be specified")
        owner_slug, model_slug, framework, instance_slug = self.split_model_instance_string(model_instance)

        if not no_confirm:
            if not self.confirmation(f"delete the variation {model_instance}"):
                print("Deletion cancelled")
                return None

        with self.build_kaggle_client() as kaggle:
            request = ApiDeleteModelInstanceRequest()
            request.owner_slug = owner_slug
            request.model_slug = model_slug
            request.framework = self.lookup_enum(ModelFramework, ModelFramework.MODEL_FRAMEWORK_API, framework)
            request.instance_slug = instance_slug
            result: ApiDeleteModelResponse = kaggle.models.model_api_client.delete_model_instance(request)
            return result

    def model_instance_delete_cli(self, model_instance, no_confirm):
        """A client wrapper for model_instance_delete.

        Args:
            model_instance: The string identifier of the model instance, in the format
                [owner]/[model-name]/[framework]/[instance-slug].
            no_confirm: If True, automatically confirm the deletion.
        """
        result = self.model_instance_delete(model_instance, no_confirm)
        if result is None:
            return

        if len(result.error) > 0:
            raise ValueError("Model instance deletion error: " + result.error)
        else:
            print("The model instance was deleted.")

    def model_instance_files(
        self,
        model_instance: str | None,
        page_token: Union[str, None] = None,
        page_size: int = 20,
        csv_display: bool = False,
    ) -> FileList:
        """Lists files for the current version of a model instance.

        Args:
            model_instance (str): The string identifier of the model instance, in the format [owner]/[model-name]/[framework]/[instance-slug].
            page_token (Union[str, None]): The token for pagination.
            page_size (int): The number of items per page.
            csv_display (bool): If True, print comma-separated values instead of a table.

        Returns:
            FileList: A FileList object.
        """
        if model_instance is None:
            raise ValueError("A model_instance must be specified")

        self.validate_model_instance_string(model_instance)
        urls = model_instance.split("/")
        [owner_slug, model_slug, framework, instance_slug] = urls

        with self.build_kaggle_client() as kaggle:
            request = ApiListModelInstanceVersionFilesRequest()
            request.owner_slug = owner_slug
            request.model_slug = model_slug
            request.framework = self.lookup_enum(ModelFramework, ModelFramework.MODEL_FRAMEWORK_API, framework)
            request.instance_slug = instance_slug
            self._set_paging(request, page_size, page_token)
            response = kaggle.models.model_api_client.list_model_instance_version_files(request)

            if response:
                next_page_token = response.next_page_token
                if next_page_token:
                    print("Next Page Token = {}".format(next_page_token))
                return FileList.from_response(response)
            else:
                print("No files found")
                return FileList({"files": [], "nextPageToken": ""})

    def model_instance_files_cli(
        self, model_instance, page_token=None, page_size=20, csv_display=False, output_format=None
    ):
        """A client wrapper for model_instance_files.

        Args:
            model_instance: The string identifier of the model instance, in the format
                [owner]/[model-name]/[framework]/[instance-slug].
            page_token: The token for pagination.
            page_size: The number of items per page.
            csv_display: If True, print comma-separated values instead of a table.
            output_format: The output format to use.
        """
        result = self.model_instance_files(
            model_instance, page_token=page_token, page_size=page_size, csv_display=csv_display
        )
        if result and result.files is not None:
            self.print_results(
                result.files,
                self.dataset_file_fields,
                csv_display=csv_display,
                output_format=output_format,
            )

    def model_instances_list(self, model_instance, page_size=20, page_token=None) -> ApiListModelInstancesResponse:
        owner_slug, model_slug = self.split_model_string(model_instance)
        with self.build_kaggle_client() as kaggle:
            request = ApiListModelInstancesRequest()
            request.owner_slug = owner_slug
            request.model_slug = model_slug
            self._set_paging(request, page_size, page_token)
            return kaggle.models.model_api_client.list_model_instances(request)

    def model_instances_list_cli(
        self, model_instance, csv_display=False, page_size=20, page_token=None, output_format=None
    ):
        """A client wrapper for model_instances_list.

        Args:
            model_instance: The string identifier of the model instance.
            csv_display: If True, print comma-separated values instead of a table.
            page_size: The number of items per page.
            page_token: The page token for pagination.
            output_format: The output format to use.
        """
        response = self.model_instances_list(model_instance, page_size, page_token)
        if response.next_page_token:
            print("Next Page Token = {}".format(response.next_page_token))
        instances = response.instances
        if instances:
            self.print_results(
                instances,
                self.model_instance_fields,
                self.model_instance_labels,
                csv_display=csv_display,
                output_format=output_format,
            )
        else:
            print("No instances found")

    def model_instance_update(self, folder):
        """Updates a model instance.

        Args:
            folder: The folder from which to get the metadata file.
        """
        if not os.path.isdir(folder):
            raise ValueError("Invalid folder: " + folder)

        meta_file = self.get_model_instance_metadata_file(folder)

        # read json
        with open(meta_file, encoding="utf-8-sig") as f:
            meta_data = _load_metadata_json(f)
        owner_slug = self.get_or_fail(meta_data, "ownerSlug")
        model_slug = self.get_or_fail(meta_data, "modelSlug")
        framework = self.get_or_fail(meta_data, "framework")
        instance_slug = self.get_or_fail(meta_data, "instanceSlug")
        overview = self.get_or_default(meta_data, "overview", None)
        usage = self.get_or_default(meta_data, "usage", None)
        license_name = self.get_or_default(meta_data, "licenseName", None)
        fine_tunable = self.get_or_default(meta_data, "fineTunable", None)
        training_data = self.get_or_default(meta_data, "trainingData", None)
        model_instance_type = self.get_or_default(meta_data, "modelInstanceType", None)
        base_model_instance = self.get_or_default(meta_data, "baseModelInstance", None)
        external_base_model_url = self.get_or_default(meta_data, "externalBaseModelUrl", None)

        # validations
        if owner_slug == "INSERT_OWNER_SLUG_HERE":
            raise ValueError("Default ownerSlug detected, please change values before uploading")
        if model_slug == "INSERT_SLUG_HERE":
            raise ValueError("Default model slug detected, please change values before uploading")
        if instance_slug == "INSERT_INSTANCE_SLUG_HERE":
            raise ValueError("Default instance slug detected, please change values before uploading")
        if framework == "INSERT_FRAMEWORK_HERE":
            raise ValueError("Default framework detected, please change values before uploading")
        if fine_tunable != None and not isinstance(fine_tunable, bool):
            raise ValueError("modelInstance.fineTunable must be a boolean")
        if training_data != None and not isinstance(training_data, list):
            raise ValueError("modelInstance.trainingData must be a list")
        if model_instance_type:
            model_instance_type = self.lookup_enum(
                ModelInstanceType, ModelInstanceType.MODEL_INSTANCE_TYPE_UNSPECIFIED, model_instance_type
            )

        # mask
        update_mask: Dict[str, List[str]] = {"paths": []}
        if overview != None:
            overview = self.sanitize_markdown(overview)
            update_mask["paths"].append("overview")
        if usage != None:
            usage = self.sanitize_markdown(usage)
            update_mask["paths"].append("usage")
        if license_name != None:
            update_mask["paths"].append("license_name")
        else:
            license_name = "Apache 2.0"  # default value even if not updated
        if fine_tunable != None:
            update_mask["paths"].append("fine_tunable")
        if training_data != None:
            update_mask["paths"].append("training_data")
        if model_instance_type != None:
            update_mask["paths"].append("model_instance_type")
        if base_model_instance != None:
            update_mask["paths"].append("base_model_instance")
        if external_base_model_url != None:
            update_mask["paths"].append("external_base_model_url")

        with self.build_kaggle_client() as kaggle:
            fm = field_mask_pb2.FieldMask(paths=update_mask["paths"])
            request = ApiUpdateModelInstanceRequest()
            request.owner_slug = owner_slug
            request.model_slug = model_slug
            request.framework = self.lookup_enum(ModelFramework, ModelFramework.MODEL_FRAMEWORK_API, framework)
            request.instance_slug = instance_slug
            request.overview = overview
            request.usage = usage
            request.license_name = license_name
            request.fine_tunable = fine_tunable  # type: ignore[assignment]
            request.training_data = training_data
            request.model_instance_type = model_instance_type
            request.base_model_instance = base_model_instance  # type: ignore[assignment]
            request.external_base_model_url = external_base_model_url  # type: ignore[assignment]
            request.update_mask = fm
            request.update_mask = fm if len(update_mask["paths"]) > 0 else None  # type: ignore[assignment]
            return kaggle.models.model_api_client.update_model_instance(request)

    def model_instance_update_cli(self, folder=None):
        """A client wrapper for updating a model instance.

        Args:
            folder: The folder from which to get the metadata file.
        """
        folder = folder or os.getcwd()
        result = self.model_instance_update(folder)

        if len(result.error) == 0:
            print("Your model instance was updated. Id={}. Url={}".format(result.id, result.url))
        else:
            raise ValueError("Model update error: " + result.error)

    def model_instance_version_create(
        self,
        model_instance: str,
        folder: str,
        version_notes: str = "",
        quiet: bool = False,
        dir_mode: str = "skip",
        ignore_patterns: Optional[List[str]] = None,
    ) -> ApiCreateModelResponse:
        """Creates a new model instance version.

        Args:
            model_instance (str): The string identifier of the model instance, in the format [owner]/[model-name]/[framework]/[instance-slug].
            folder (str): The folder from which to get the metadata file.
            version_notes (str): The version notes to record for this new version.
            quiet (bool): Suppress verbose output (default is False).
            dir_mode (str): What to do with directories: "skip" - ignore; "zip" - compress and upload.

        Returns:
            ApiCreateModelResponse: An ApiCreateModelResponse object.
        """
        owner_slug, model_slug, framework, instance_slug = self.split_model_instance_string(model_instance)

        request = ApiCreateModelInstanceVersionRequest()
        request.owner_slug = owner_slug
        request.model_slug = model_slug
        request.framework = self.lookup_enum(ModelFramework, ModelFramework.MODEL_FRAMEWORK_API, framework)
        request.instance_slug = instance_slug
        body = ApiCreateModelInstanceVersionRequestBody()
        body.version_notes = version_notes
        request.body = body
        with self.build_kaggle_client() as kaggle:
            message = kaggle.models.model_api_client.create_model_instance_version
            with ResumableUploadContext() as upload_context:
                self.upload_files(
                    body,
                    None,
                    folder,
                    ApiBlobType.MODEL,
                    upload_context,
                    quiet,
                    dir_mode,
                    ignore_patterns,
                )
                response = cast(ApiCreateModelResponse, self.with_retry(message)(request))
                return response

    def model_instance_version_create_cli(
        self,
        model_instance,
        folder,
        version_notes="",
        quiet=False,
        dir_mode="skip",
        ignore_patterns=None,
    ):
        """A client wrapper for creating a new version of a model instance.

        Args:
            model_instance: The string identifier of the model instance, in the format
                [owner]/[model-name]/[framework]/[instance-slug].
            folder: The folder from which to get the metadata file.
            version_notes: The version notes to record for this new version.
            quiet: Suppress verbose output (default is False).
            dir_mode: What to do with directories: "skip" - ignore; "zip" - compress and upload.
            ignore_patterns: Patterns of files/dirs to ignore.
        """
        result = self.model_instance_version_create(
            model_instance, folder, version_notes, quiet, dir_mode, ignore_patterns
        )

        if result.id != 0:
            print("Your model instance version was created. Url={}".format(result.url))
        else:
            raise ValueError("Model instance version creation error: " + result.error)

    def model_instance_version_download(
        self,
        model_instance_version: str | None,
        path: Optional[str] = None,
        force: bool = False,
        quiet: bool = True,
        untar: bool = False,
    ) -> str:
        """Downloads all files for a model instance version.

        Args:
            model_instance_version (str): The string identifier of the model instance version, in format [owner]/[model-name]/[framework]/[instance-slug]/[version-number].
            path (Optional[str]): The path to which to download the model instance version.
            force (bool): Force the download if the file already exists (default is False).
            quiet (bool): Suppress verbose output (default is True).
            untar (bool): If True, untar files upon download (default is False).

        Returns:
            str: The path to the downloaded file.
        """
        if model_instance_version is None:
            raise ValueError("A model_instance_version must be specified")

        self.validate_model_instance_version_string(model_instance_version)
        urls = model_instance_version.split("/")
        owner_slug = urls[0]
        model_slug = urls[1]
        framework = urls[2]
        instance_slug = urls[3]
        version_number = urls[4]

        if path is None:
            effective_path = self.get_default_download_dir(
                "models", owner_slug, model_slug, framework, instance_slug, version_number
            )
        else:
            effective_path = path

        request = ApiDownloadModelInstanceVersionRequest()
        request.owner_slug = owner_slug
        request.model_slug = model_slug
        request.framework = self.lookup_enum(ModelFramework, ModelFramework.MODEL_FRAMEWORK_API, framework)
        request.instance_slug = instance_slug
        request.version_number = int(version_number)
        with self.build_kaggle_client() as kaggle:
            response = kaggle.models.model_api_client.download_model_instance_version(request)

        outfile = os.path.join(effective_path, model_slug + ".tar.gz")
        # Every framework, variation and version is saved under this one name, so a
        # newer local copy may be a different one; only an exact match is the same.
        if force or self.download_needed(response, outfile, quiet, exact=True):
            self.download_file(response, outfile, kaggle.http_client(), quiet, not force)
            downloaded = True
        else:
            downloaded = False

        if downloaded or untar:
            if untar:
                try:
                    with tarfile.open(outfile, mode="r:gz") as t:
                        safe_extract_tar(t, effective_path)
                except Exception as e:
                    raise ValueError(
                        "Error extracting the tar.gz file, please report on " "www.github.com/kaggle/kaggle-cli", e
                    )

                try:
                    os.remove(outfile)
                except OSError as e:
                    print("Could not delete tar file, got %s" % e)
        return outfile

    def model_instance_version_download_cli(
        self, model_instance_version, path=None, untar=False, force=False, quiet=False
    ):
        """A client wrapper for model_instance_version_download.

        Args:
            model_instance_version: The string identifier of the model instance version,
                in the format [owner]/[model-name]/[framework]/[instance-slug]/[version-number].
            path: The path to which to download the model instance version.
            force: Force the download if the file already exists (default is False).
            quiet: Suppress verbose output (default is False).
            untar: If True, untar files upon download (default is False).
        """
        return self.model_instance_version_download(
            model_instance_version, path=path, untar=untar, force=force, quiet=quiet
        )

    def model_instance_version_files(
        self,
        model_instance_version: str | None,
        page_token: Union[str, None] = None,
        page_size: int = 20,
        csv_display: bool = False,
    ) -> Union[ApiListModelInstanceVersionFilesResponse, None]:
        """Lists all files for a model instance version.

        Args:
            model_instance_version (str): The string identifier of the model instance version, in format [owner]/[model-name]/[framework]/[instance-slug]/[version-number].
            page_token (Union[str, None]): The token for pagination.
            page_size (int): The number of items per page.
            csv_display (bool): If True, print comma-separated values instead of a table.

        Returns:
            Union[ApiListModelInstanceVersionFilesResponse, None]: An ApiListModelInstanceVersionFilesResponse object or None.
        """
        if model_instance_version is None:
            raise ValueError("A model_instance_version must be specified")

        self.validate_model_instance_version_string(model_instance_version)
        urls = model_instance_version.split("/")
        [owner_slug, model_slug, framework, instance_slug, version_number] = urls

        request = ApiListModelInstanceVersionFilesRequest()
        request.owner_slug = owner_slug
        request.model_slug = model_slug
        request.framework = self.lookup_enum(ModelFramework, ModelFramework.MODEL_FRAMEWORK_API, framework)
        request.instance_slug = instance_slug
        request.version_number = int(version_number)
        self._set_paging(request, page_size, page_token)
        with self.build_kaggle_client() as kaggle:
            response = kaggle.models.model_api_client.list_model_instance_version_files(request)

        if response:
            next_page_token = response.next_page_token
            if next_page_token:
                print("Next Page Token = {}".format(next_page_token))
            return cast(ApiListModelInstanceVersionFilesResponse, response)
        else:
            print("No files found")
            return None

    def model_instance_version_files_cli(
        self, model_instance_version, page_token=None, page_size=20, csv_display=False, output_format=None
    ):
        """A client wrapper for model_instance_version_files.

        Args:
            model_instance_version: The string identifier of the model instance version,
                in the format [owner]/[model-name]/[framework]/[instance-slug]/[version-number].
            page_token: The token for pagination.
            page_size: The number of items per page.
            csv_display: If True, print comma-separated values instead of a table.
            output_format: The output format to use.
        """
        result = self.model_instance_version_files(
            model_instance_version, page_token=page_token, page_size=page_size, csv_display=csv_display
        )
        if result and result.files is not None:
            fields = ["name", "size", "creation_date"]
            labels = ["name", "size", "creationDate"]
            self.print_results(
                result.files,
                fields,
                labels,
                csv_display=csv_display,
                output_format=output_format,
            )

    def model_instance_versions_list(
        self, model_instance, page_size=20, page_token=None
    ) -> ApiListModelInstanceVersionsResponse:
        owner_slug, model_slug, framework, instance_slug = self.split_model_instance_string(model_instance)
        with self.build_kaggle_client() as kaggle:
            request = ApiListModelInstanceVersionsRequest()
            request.owner_slug = owner_slug
            request.model_slug = model_slug
            request.framework = self.lookup_enum(ModelFramework, ModelFramework.MODEL_FRAMEWORK_UNSPECIFIED, framework)
            request.instance_slug = instance_slug
            self._set_paging(request, page_size, page_token)
            return kaggle.models.model_api_client.list_model_instance_versions(request)

    def model_instance_versions_list_cli(
        self, model_instance, csv_display=False, page_size=20, page_token=None, output_format=None
    ):
        """A client wrapper for model_instance_versions_list.

        Args:
            model_instance: The string identifier of the model instance.
            csv_display: If True, print comma-separated values instead of a table.
            page_size: The number of items per page.
            page_token: The page token for pagination.
            output_format: The output format to use.
        """
        response = self.model_instance_versions_list(model_instance, page_size, page_token)
        if response.next_page_token:
            print("Next Page Token = {}".format(response.next_page_token))
        versions = response.version_list
        if versions:
            self.print_results(
                versions.versions,
                self.model_instance_version_fields,
                self.model_instance_version_labels,
                csv_display=csv_display,
                output_format=output_format,
            )
        else:
            print("No versions found")

    def model_instance_version_delete(
        self, model_instance_version: str, no_confirm: bool = False
    ) -> Optional[ApiDeleteModelResponse]:
        """Deletes a model instance version.

        Args:
            model_instance_version (str): The string identifier of the model instance version, in format [owner]/[model-name]/[framework]/[instance-slug]/[version-number].
            no_confirm (bool): If True, skip confirmation (default is False).

        Returns:
            Optional[ApiDeleteModelResponse]: The delete response, or None if cancelled.
        """
        if model_instance_version is None:
            raise ValueError("A model instance version must be specified")

        self.validate_model_instance_version_string(model_instance_version)
        urls = model_instance_version.split("/")
        owner_slug = urls[0]
        model_slug = urls[1]
        framework = urls[2]
        instance_slug = urls[3]
        version_number = urls[4]

        if not no_confirm:
            if not self.confirmation(f"delete the version {model_instance_version}"):
                print("Deletion cancelled")
                return None

        request = ApiDeleteModelInstanceVersionRequest()
        request.owner_slug = owner_slug
        request.model_slug = model_slug
        request.framework = self.lookup_enum(ModelFramework, ModelFramework.MODEL_FRAMEWORK_API, framework)
        request.instance_slug = instance_slug
        request.version_number = int(version_number)
        with self.build_kaggle_client() as kaggle:
            response = kaggle.models.model_api_client.delete_model_instance_version(request)
            result: ApiDeleteModelResponse = response
            return result

    def model_instance_version_delete_cli(self, model_instance_version, no_confirm):
        """A client wrapper for model_instance_version_delete.

        Args:
            model_instance_version: The string identifier of the model instance version,
                in the format [owner]/[model-name]/[framework]/[instance-slug]/[version-number].
            no_confirm: If True, automatically confirm the deletion.
        """
        result = self.model_instance_version_delete(model_instance_version, no_confirm)
        if result is None:
            return

        if len(result.error) > 0:
            raise ValueError("Model instance version deletion error: " + result.error)
        else:
            print("The model instance version was deleted.")

    def files_upload_cli(self, local_paths, inbox_path, no_resume, no_compress):
        if len(local_paths) > self.MAX_NUM_INBOX_FILES_TO_UPLOAD:
            print("Cannot upload more than %d files!" % self.MAX_NUM_INBOX_FILES_TO_UPLOAD)
            return

        files_to_create = []
        with ResumableUploadContext(no_resume) as upload_context:
            for local_path in local_paths:
                upload_file, file_name = self.file_upload_cli(local_path, inbox_path, no_compress, upload_context)
                if upload_file is None:
                    continue

                create_inbox_file_request = CreateInboxFileRequest()
                create_inbox_file_request.virtual_directory = inbox_path
                create_inbox_file_request.blob_file_token = upload_file.token
                files_to_create.append((create_inbox_file_request, file_name))

            with self.build_kaggle_client() as kaggle:
                create_inbox_file = kaggle.admin.inbox_file_client.create_inbox_file
                for create_inbox_file_request, file_name in files_to_create:
                    self.with_retry(create_inbox_file)(create_inbox_file_request)
                    print("Inbox file created:", file_name)

    def file_upload_cli(self, local_path, inbox_path, no_compress, upload_context):
        full_path = os.path.abspath(local_path)
        parent_path = os.path.dirname(full_path)
        file_or_folder_name = os.path.basename(full_path)
        dir_mode = "tar" if no_compress else "zip"

        upload_file = self._upload_file_or_folder(
            parent_path, file_or_folder_name, ApiBlobType.INBOX, upload_context, dir_mode
        )
        return upload_file, file_or_folder_name

    def print_obj(self, obj, indent=2):
        pretty = json.dumps(obj.to_dict(), indent=indent)
        print(pretty)

    def download_needed(self, response: Response, outfile: str, quiet: bool = True, exact: bool = False) -> bool:
        """Determines if a download is needed based on the timestamp.

        Args:
            response (Response): The response from the API.
            outfile (str): The output file to which to write.
            quiet (bool): Suppress verbose output (default is True).
            exact (bool): The request pins a specific version, so only a local copy with the
                same timestamp and size counts as that version. Every version is saved under
                the same name, so a newer local copy may be a different version.

        Returns:
            bool: True if a download is needed (remote is newer), False otherwise.
        """
        try:
            last_modified = response.headers.get("Last-Modified")
            if last_modified is None:
                remote_date = datetime.now()
            else:
                remote_date = datetime.strptime(response.headers["Last-Modified"], "%a, %d %b %Y %H:%M:%S %Z")
            file_exists = os.path.isfile(outfile)
            if file_exists:
                local_date = datetime.fromtimestamp(os.path.getmtime(outfile))
                remote_size = int(response.headers["Content-Length"])
                local_size = os.path.getsize(outfile)
                if local_size < remote_size:
                    return True
                if exact and (local_size != remote_size or local_date != remote_date):
                    return True
                if remote_date <= local_date:
                    if not quiet:
                        print(
                            os.path.basename(outfile) + ": Skipping, found more recently modified local "
                            "copy (use --force to force download)"
                        )
                    return False
        except:
            pass
        return True

    def print_table(self, items, fields, labels=None):
        """Prints a table of items for a defined set of fields.

        Args:
            items: A list of items to print.
            fields: A list of fields to select from the items.
            labels: The labels for the fields (defaults to fields).
        """
        if labels is None:
            labels = fields
        formats = []
        borders = []
        if len(items) == 0:
            return
        for f, label in zip(fields, labels):
            length = max(len(f), len(label), max([len(self.string(getattr(i, self.camel_to_snake(f)))) for i in items]))
            justify = (
                ">"
                if isinstance(getattr(items[0], self.camel_to_snake(f)), int) or f == "size" or f == "reward"
                else "<"
            )
            formats.append("{:" + justify + self.string(length + 2) + "}")
            borders.append("-" * length + "  ")
        row_format = "".join(formats)
        headers = [f + "  " for f in labels]
        print(row_format.format(*headers))
        print(row_format.format(*borders))
        for i in items:
            i_fields = [self.string(getattr(i, self.camel_to_snake(f))) + "  " for f in fields]
            try:
                print(row_format.format(*i_fields))
            except UnicodeEncodeError:
                print(row_format.format(*i_fields).encode("utf-8"))

    def print_csv(self, items, fields, labels=None):
        """Prints a set of fields from a set of items using a CSV writer.

        Args:
            items: A list of items to print.
            fields: A list of fields to select from the items.
            labels: The labels for the fields (defaults to fields).
        """
        if labels is None:
            labels = fields
        writer = csv.writer(sys.stdout)
        writer.writerow(labels)
        for i in items:
            i_fields = [self.string(getattr(i, self.camel_to_snake(f))) for f in fields]
            writer.writerow(i_fields)

    def get_json_serializable(self, items, fields, labels=None):
        """Converts a set of fields from a set of items into a JSON-serializable list of dicts.

        Args:
            items: A list of items to convert.
            fields: A list of fields to select from the items.
            labels: The labels for the fields (defaults to fields).

        Returns:
            list: A list of dictionaries containing the selected fields.
        """
        if labels is None:
            labels = fields
        json_items = []
        for i in items:
            item_dict = {}
            for f, label in zip(fields, labels):
                val = getattr(i, self.camel_to_snake(f))
                if isinstance(val, datetime):
                    val = val.isoformat()
                elif not isinstance(val, (int, float, bool, str)) and val is not None:
                    val = str(val)
                item_dict[label] = val
            json_items.append(item_dict)
        return json_items

    def print_json(self, items, fields, labels=None):
        """Prints a set of fields from a set of items in JSON format.

        Args:
            items: A list of items to print.
            fields: A list of fields to select from the items.
            labels: The labels for the fields (defaults to fields).
        """
        print(json.dumps(self.get_json_serializable(items, fields, labels), indent=2))

    def print_results(self, items, fields, labels=None, csv_display=False, output_format=None):
        """Prints results in the selected format, applying projection if present.

        Args:
            items: A list of items to print.
            fields: A list of fields to select from the items.
            labels: The labels for the fields (defaults to fields).
            csv_display: If True, print CSV (legacy option).
            output_format: The format option value, e.g. "json(field1,field2)".
        """
        output_fmt = self._get_output_format(csv_display, output_format)
        resolved_fields, resolved_labels = self._resolve_projection(output_format, fields, labels)

        if output_fmt == OutputFormat.CSV:
            self.print_csv(items, resolved_fields, resolved_labels)
        elif output_fmt == OutputFormat.JSON:
            self.print_json(items, resolved_fields, resolved_labels)
        else:
            self.print_table(items, resolved_fields, resolved_labels)

    def string(self, item):
        return item if isinstance(item, str) else str(item)

    def get_or_fail(self, data: Mapping[str, T], key: str) -> T:
        if key in data:
            return data[key]
        raise ValueError("Key " + key + " not found in data")

    def get_or_default(self, data: Dict[str, T], key: str, default: Optional[T]) -> Optional[T]:
        if key in data:
            return data[key]
        return default

    def get_bool(self, data: Dict[str, Union[str, bool]], key: str, default: bool) -> bool:
        if key in data:
            val = data[key]
            if isinstance(val, str):
                val = val.lower()
                if val == "true":
                    return True
                elif val == "false":
                    return False
                else:
                    raise ValueError("Invalid boolean value: " + val)
            if isinstance(val, bool):
                return val
            raise ValueError("Invalid boolean value: " + val)
        return default

    def get_dataset_metadata_file(self, folder: str) -> str:
        meta_file = os.path.join(folder, self.DATASET_METADATA_FILE)
        if not os.path.isfile(meta_file):
            meta_file = os.path.join(folder, self.OLD_DATASET_METADATA_FILE)
            if not os.path.isfile(meta_file):
                raise ValueError("Metadata file not found: " + self.DATASET_METADATA_FILE)
        return meta_file

    def get_model_metadata_file(self, folder: str) -> str:
        meta_file = os.path.join(folder, self.MODEL_METADATA_FILE)
        if not os.path.isfile(meta_file):
            raise ValueError("Metadata file not found: " + self.MODEL_METADATA_FILE)
        return meta_file

    def get_model_instance_metadata_file(self, folder: str) -> str:
        meta_file = os.path.join(folder, self.MODEL_INSTANCE_METADATA_FILE)
        if not os.path.isfile(meta_file):
            raise ValueError("Metadata file not found: " + self.MODEL_INSTANCE_METADATA_FILE)
        return meta_file

    def is_up_to_date(self, server_version):
        """Determines if the client is up to date with the server.

        Args:
            server_version: The server version string to compare to the client.

        Returns:
            True if the client is up to date, False otherwise.
        """
        client_split = kaggle.__version__.split(".")
        client_len = len(client_split)
        server_split = server_version.split(".")
        server_len = len(server_split)

        # Make both lists the same length
        for i in range(client_len, server_len):
            client_split.append("0")
        for i in range(server_len, client_len):
            server_split.append("0")

        for i in range(0, client_len):
            if "a" in client_split[i] or "b" in client_split[i]:
                # Using a alpha/beta version, don't check
                return True
            client = int(client_split[i])
            server = int(server_split[i])
            if client < server:
                return False
            elif server < client:
                return True

        return True

    def upload_files(
        self,
        request: Union[
            ApiCreateDatasetVersionRequestBody,
            ApiCreateModelInstanceRequestBody,
            ApiCreateDatasetRequest,
            ApiCreateModelInstanceVersionRequestBody,
        ],
        resources: Optional[List[Dict[str, Union[str, Dict[str, List[Dict[str, str]]]]]]],
        folder: str,
        blob_type: ApiBlobType,
        upload_context: ResumableUploadContext,
        quiet: bool = False,
        dir_mode: str = "skip",
        ignore_patterns: Optional[List[str]] = None,
    ) -> None:
        """Uploads files in a folder.

        Args:
            request (Union[ApiCreateDatasetVersionRequestBody, ApiCreateModelInstanceRequestBody, ApiCreateDatasetRequest, ApiCreateModelInstanceVersionRequestBody]): The prepared request.
            resources (Optional[List[Dict[str, Union[str, Dict[str, List[Dict[str, str]]]]]]]): The files to upload.
            folder (str): The folder from which to upload.
            blob_type (ApiBlobType): The entity to which the file/blob refers.
            upload_context (ResumableUploadContext): The context for resumable uploads.
            quiet (bool): Suppress verbose output (default is False).
            dir_mode (str): What to do with directories: "skip" - ignore; "zip" - compress and upload.
            ignore_patterns (Optional[List[str]]): Patterns of files/dirs to ignore.

        Returns:
            None:

        Raises:
            ValueError: If any file could not be uploaded. The request is left
                incomplete, so callers must not go on to create the dataset/model
                version.
        """
        patterns = DEFAULT_IGNORE_PATTERNS + (ignore_patterns or [])
        for file_name in os.listdir(folder):
            if file_name in [
                self.DATASET_METADATA_FILE,
                self.OLD_DATASET_METADATA_FILE,
                *self.DATASET_COVER_IMAGE_FILES,
                self.KERNEL_METADATA_FILE,
                self.MODEL_METADATA_FILE,
                self.MODEL_INSTANCE_METADATA_FILE,
            ]:
                continue

            full_path = os.path.join(folder, file_name)
            is_dir = os.path.isdir(full_path)
            if should_ignore(file_name, is_dir, patterns):
                continue

            upload_file = self._upload_file_or_folder(
                folder,
                file_name,
                blob_type,
                upload_context,
                dir_mode,
                quiet,
                resources,
                patterns,
            )
            # None means the entry was intentionally skipped (e.g., a folder without
            # --dir-mode); a failed upload raises instead of being skipped.
            if upload_file is not None:
                files = request.files
                if files is not None:
                    files.append(self._new_file(upload_file))

    def _new_file(self, file: UploadFile) -> ApiDatasetNewFile:
        new_file = ApiDatasetNewFile()
        new_file.token = file.token
        new_file.description = file.description
        if file.columns:
            new_file.columns = [ApiDatasetColumn.from_dict(file.to_dict()) for file in file.columns]
        return new_file

    def _upload_file_or_folder(
        self,
        parent_path: str,
        file_or_folder_name: str,
        blob_type: ApiBlobType,
        upload_context: ResumableUploadContext,
        dir_mode: str,
        quiet: bool = False,
        resources: Optional[List[Dict[str, Union[str, Dict[str, List[Dict[str, str]]]]]]] = None,
        ignore_patterns: Optional[List[str]] = None,
    ) -> Union[UploadFile, None]:
        full_path = os.path.join(parent_path, file_or_folder_name)
        upload_file = None
        if os.path.isfile(full_path):
            upload_file = self._upload_file(
                file_or_folder_name,
                full_path,
                blob_type,
                upload_context,
                quiet,
                resources,
            )
        elif os.path.isdir(full_path):
            if dir_mode in ["zip", "tar"]:
                with DirectoryArchive(full_path, dir_mode, ignore_patterns=ignore_patterns) as archive:
                    upload_file = self._upload_file(
                        archive.name,
                        archive.path,
                        blob_type,
                        upload_context,
                        quiet,
                        resources,
                    )
            elif not quiet:
                print("Skipping folder: " + file_or_folder_name + "; use '--dir-mode' to upload folders")
        else:
            if not quiet:
                print("Skipping: " + file_or_folder_name)
        return upload_file

    def _upload_file(
        self,
        file_name: str,
        full_path: str,
        blob_type: ApiBlobType,
        upload_context: ResumableUploadContext,
        quiet: bool,
        resources: Optional[List[Dict[str, Union[str, Dict[str, List[Dict[str, str]]]]]]],
        content_type: Optional[str] = None,
    ) -> UploadFile:
        """A helper function to upload a single file.

        Args:
            file_name (str): The name of the file to upload.
            full_path (str): The path to the file to upload.
            blob_type (ApiBlobType): The entity to which the file/blob refers.
            upload_context (ResumableUploadContext): The context for resumable uploads.
            quiet (bool): Suppress verbose output.
            resources (Optional[List[Dict[str, Union[str, Dict[str, List[Dict[str, str]]]]]]]): Optional file metadata.
            content_type (str): Optional MIME content type, e.g. "text/plain", "image/png"

        Returns:
            UploadFile: An UploadFile object for the uploaded file.

        Raises:
            ValueError: If the file could not be uploaded. Callers must not create
                the dataset/model version in that case, or it would be missing a file.
        """

        if not quiet:
            print("Starting upload for file " + file_name)

        content_length = os.path.getsize(full_path)
        token = self._upload_blob(full_path, quiet, blob_type, upload_context, content_type)
        if token is None:
            # Never swallowed, even when quiet: silently dropping the file here would
            # produce a dataset/model version that is missing it. The underlying error
            # was already printed by upload_complete.
            raise ValueError("Upload unsuccessful: " + file_name)
        if not quiet:
            print("Upload successful: " + file_name + " (" + File.get_size(content_length) + ")")
        upload_file = UploadFile()
        upload_file.token = token
        if resources:
            for item in resources:
                if file_name == item.get("path"):
                    upload_file.description = item.get("description")
                    if "schema" in item:
                        schema = cast(dict[str, list], item["schema"])  # type: ignore[type-arg]
                        fields = cast(list, self.get_or_default(schema, "fields", []))  # type: ignore[type-arg]
                        processed = []
                        count = 0
                        for field in fields:
                            processed.append(self.process_column(field))
                            processed[count].order = count
                            count += 1
                        upload_file.columns = processed
        return upload_file

    def process_column(self, column):
        """Processes a column, checks for the type, and returns the processed column.

        Args:
            column: A list of values in a column to be processed.

        Returns:
            An ApiDatasetColumn object.
        """
        processed_column = ApiDatasetColumn()
        processed_column.name = self.get_or_fail(column, "name")
        processed_column.description = self.get_or_default(
            column, "description", self.get_or_default(column, "title", "")
        )

        if "type" in column:
            original_type = column["type"].lower()
            processed_column.original_type = original_type
            if (
                original_type == "string"
                or original_type == "date"
                or original_type == "time"
                or original_type == "yearmonth"
                or original_type == "duration"
                or original_type == "geopoint"
                or original_type == "geojson"
            ):
                processed_column.type = "string"
            elif original_type == "numeric" or original_type == "number" or original_type == "year":
                processed_column.type = "numeric"
            elif original_type == "boolean":
                processed_column.type = "boolean"
            elif original_type == "datetime":
                processed_column.type = "datetime"
            else:
                # Possibly extended data type - not going to try to track those
                # here. Will set the type and let the server handle it.
                processed_column.type = original_type
        return processed_column

    def upload_complete(self, path, url, quiet, resume=False):
        """Completes an upload to retrieve a path from a URL.

        Args:
            path: The path for the upload that is read in.
            url: The URL to which to send the POST request.
            quiet: Suppress verbose output (default is False).
            resume: Whether to resume an existing upload.
        """
        file_size = os.path.getsize(path)
        resumable_upload_result = ResumableUploadResult.Incomplete()

        try:
            if resume:
                resumable_upload_result = self._resume_upload(path, url, file_size, quiet)
                if resumable_upload_result.result != ResumableUploadResult.INCOMPLETE:
                    return resumable_upload_result.result

            start_at = resumable_upload_result.start_at
            upload_size = file_size - start_at

            with tqdm(total=upload_size, unit="B", unit_scale=True, unit_divisor=1024, disable=quiet) as progress_bar:
                with io.open(path, "rb", buffering=0) as fp:
                    session = requests.Session()
                    if start_at > 0:
                        fp.seek(start_at)
                        session.headers.update(
                            {
                                "Content-Length": "%d" % upload_size,
                                "Content-Range": "bytes %d-%d/%d" % (start_at, file_size - 1, file_size),
                            }
                        )
                    reader = TqdmBufferedReader(fp, progress_bar)
                    retries = Retry(total=10, backoff_factor=0.5)
                    adapter = HTTPAdapter(max_retries=retries)
                    session.mount("http://", adapter)
                    session.mount("https://", adapter)
                    response = session.put(url, data=reader)
                    if self._is_upload_successful(response):
                        return ResumableUploadResult.COMPLETE
                    if response.status_code == 503:
                        return ResumableUploadResult.INCOMPLETE
                    # Server returned a non-resumable error so give up.
                    return ResumableUploadResult.FAILED
        except Exception as error:
            print(error)
            # There is probably some weird bug in our code so try to resume the upload
            # in case it works on the next try.
            return ResumableUploadResult.INCOMPLETE

    def _resume_upload(self, path, url, content_length, quiet):
        # Documentation: https://developers.google.com/drive/api/guides/manage-uploads#resume-upload
        session = requests.Session()
        session.headers.update(
            {
                "Content-Length": "0",
                "Content-Range": "bytes */%d" % content_length,
            }
        )

        response = session.put(url)

        if self._is_upload_successful(response):
            return ResumableUploadResult.Complete()
        if response.status_code == 404:
            # Upload expired so need to start from scratch.
            if not quiet:
                print("Upload of %s expired. Restarting the upload." % path)
            return ResumableUploadResult.Expired()
        if response.status_code == 308:  # Resume Incomplete
            bytes_uploaded = self._get_bytes_already_uploaded(response, quiet)
            if bytes_uploaded is None:
                # There is an error with the Range header so need to start from scratch.
                return ResumableUploadResult.Expired()
            result = ResumableUploadResult.Incomplete(bytes_uploaded)
            if not quiet:
                print("Already uploaded %d bytes. Will resume upload at %d." % (result.bytes_uploaded, result.start_at))
            return result
        else:
            if not quiet:
                print("Server returned %d. Please try again." % response.status_code)
            return ResumableUploadResult.Failed()

    def _is_upload_successful(self, response):
        return response.status_code == 200 or response.status_code == 201

    def _get_bytes_already_uploaded(self, response, quiet):
        range_val = response.headers.get("Range")
        if range_val is None:
            return -1  # This means server hasn't received anything before.
        items = range_val.split("-")  # Example: bytes=0-1000 => ['0', '1000']
        if len(items) != 2:
            if not quiet:
                print("Invalid Range header format: %s. Will try again." % range_val)
            return None  # Shouldn't happen, something's wrong with Range header format.
        bytes_uploaded_str = items[-1]  # Example: ['0', '1000'] => '1000'
        try:
            return int(bytes_uploaded_str)  # Example: '1000' => 1000
        except ValueError:
            if not quiet:
                print("Invalid Range header format: %s. Will try again." % range_val)
            return None  # Shouldn't happen, something's wrong with Range header format.

    def validate_dataset_string(self, dataset: Optional[str]) -> None:
        """Validates a dataset string.

        A dataset string is valid if it is in the format
        {username}/{dataset-slug} or {username}/{dataset-slug}/{version-number}.

        Args:
            dataset (Optional[str]): The dataset name to validate.

        Returns:
            None:
        """
        if dataset:
            if "/" not in dataset:
                raise ValueError("Dataset must be specified in the form of " "'{username}/{dataset-slug}'")

            split = dataset.split("/")
            if not split[0] or not split[1] or len(split) > 3:
                raise ValueError("Invalid dataset specification " + dataset)

    def split_dataset_string(self, dataset):
        """Splits a dataset string into owner_slug, dataset_slug, and an optional version_number.

        Args:
            dataset: The dataset name to split.

        Returns:
            A tuple containing the owner_slug, dataset_slug, and an optional version_number.
        """
        if "/" in dataset:
            self.validate_dataset_string(dataset)
            urls = dataset.split("/")
            if len(urls) == 3:
                return urls[0], urls[1], urls[2]
            else:
                return urls[0], urls[1], None
        else:
            return self.get_config_value(self.CONFIG_NAME_USER), dataset, None

    def validate_model_string(self, model: str) -> None:
        """Validates a model string.

        A model string is valid if it is in the format {owner}/{model-slug}.

        Args:
            model (str): The model name to validate.

        Returns:
            None:
        """
        if model:
            if model.count("/") != 1:
                raise ValueError("Model must be specified in the form of " "'{owner}/{model-slug}'")

            split = model.split("/")
            if not split[0] or not split[1]:
                raise ValueError("Invalid model specification " + model)

    def _validate_slug_syntax(self, slug: str, allow_underscore: bool = False) -> None:
        if allow_underscore:
            pattern = r"^[a-z0-9]+(?:[_-][a-z0-9]+)*$"
            error_msg = (
                f"Invalid owner slug: {slug}. Owner slugs must be lowercase, "
                "alphanumeric, and may contain hyphens and underscores, but "
                "not start or end with them, nor contain consecutive ones."
            )
        else:
            pattern = r"^[a-z0-9]+(?:-[a-z0-9]+)*$"
            error_msg = (
                f"Invalid slug: {slug}. Slugs must be lowercase, alphanumeric, "
                "and may contain hyphens, but not start or end with them, nor "
                "contain consecutive ones."
            )

        if not re.match(pattern, slug):
            raise ValueError(error_msg)

    def split_model_string(self, model: str) -> Tuple[Union[str, None], str]:
        """Splits a model string into owner_slug and model_slug.

        Args:
            model (str): The model name to split.

        Returns:
            Tuple[Union[str, None], str]: A tuple containing the owner_slug and model_slug.
        """
        if "/" in model:
            self.validate_model_string(model)
            model_urls = model.split("/")
            return model_urls[0], model_urls[1]
        else:
            return self.get_config_value(self.CONFIG_NAME_USER), model

    def validate_benchmark_string(self, benchmark: str) -> None:
        """Validates a benchmark string.

        A benchmark string is valid if it is in the format {owner}/{benchmark-slug}.

        Args:
            benchmark (str): The benchmark name to validate.

        Returns:
            None:
        """
        if benchmark:
            if benchmark.count("/") != 1:
                raise ValueError("Benchmark must be specified in the form of " "'{owner}/{benchmark-slug}'")

            split = benchmark.split("/")
            if not split[0] or not split[1]:
                raise ValueError("Invalid benchmark specification " + benchmark)

    def split_benchmark_string(self, benchmark: str) -> Tuple[Union[str, None], str]:
        """Splits a benchmark string into owner_slug and benchmark_slug.

        Args:
            benchmark (str): The benchmark name to split.

        Returns:
            Tuple[Union[str, None], str]: A tuple containing the owner_slug and benchmark_slug.
        """
        if "/" in benchmark:
            self.validate_benchmark_string(benchmark)
            benchmark_urls = benchmark.split("/")
            return benchmark_urls[0], benchmark_urls[1]
        else:
            return self.get_config_value(self.CONFIG_NAME_USER), benchmark

    def validate_model_instance_string(self, model_instance: str) -> None:
        """Validates a model instance string.

        A model instance string is valid if it is in the format
        {owner}/{model-slug}/{framework}/{instance-slug}.

        Args:
            model_instance (str): The model instance name to validate.

        Returns:
            None:
        """
        if model_instance:
            if model_instance.count("/") != 3:
                raise ValueError(
                    "Model instance must be specified in the form of "
                    "'{owner}/{model-slug}/{framework}/{instance-slug}'"
                )

            split = model_instance.split("/")
            if not split[0] or not split[1] or not split[2] or not split[3]:
                raise ValueError("Invalid model instance specification " + model_instance)

    def split_model_instance_string(self, model_instance: str) -> Tuple[str, str, str, str]:
        """Splits a model instance string into its components.

        Args:
            model_instance (str): The model instance name to validate.

        Returns:
            Tuple[str, str, str, str]: A tuple containing the owner_slug, model_slug, framework, and instance_slug.
        """
        self.validate_model_instance_string(model_instance)
        urls = model_instance.split("/")
        return urls[0], urls[1], urls[2], urls[3]

    def validate_model_instance_version_string(self, model_instance_version: str) -> None:
        """Validates a model instance version string.

        A model instance version string is valid if it is in the format
        {owner}/{model-slug}/{framework}/{instance-slug}/{version-number}.

        Args:
            model_instance_version (str): The model instance version name to validate.

        Returns:
            None:
        """
        if model_instance_version:
            if model_instance_version.count("/") != 4:
                raise ValueError(
                    "Model instance version must be specified in the form of "
                    "'{owner}/{model-slug}/{framework}/{instance-slug}/{version-number}'"
                )

            split = model_instance_version.split("/")
            if not split[0] or not split[1] or not split[2] or not split[3] or not split[4]:
                raise ValueError("Invalid model instance version specification " + model_instance_version)

            try:
                version_number = int(split[4])
            except:
                raise ValueError("Model instance version's version-number must be an integer")

    def validate_kernel_string(self, kernel: Optional[str]) -> None:
        """Validates a kernel string.

        A kernel string is valid if it is in the format {username}/{kernel-slug}
        or {username}/{kernel-slug}/{version}.

        Args:
            kernel (Optional[str]): The kernel name to validate.

        Returns:
            None:
        """
        if kernel:
            if "/" not in kernel:
                raise ValueError(
                    "Kernel must be specified in the form of "
                    "'{username}/{kernel-slug}' or '{username}/{kernel-slug}/{version}'"
                )

            split = kernel.split("/")
            if len(split) > 3:
                raise ValueError(
                    "Kernel must be specified in the form of "
                    "'{username}/{kernel-slug}' or '{username}/{kernel-slug}/{version}'"
                )

            if not split[0] or not split[1]:
                raise ValueError(
                    "Kernel must be specified in the form of "
                    "'{username}/{kernel-slug}' or '{username}/{kernel-slug}/{version}'"
                )

            if len(split[1]) < 5:
                raise ValueError("Kernel slug must be at least five characters")

            if len(split) == 3:
                if not split[2]:
                    raise ValueError("Kernel version cannot be empty if specified")

    def parse_kernel_string(self, kernel: str) -> Tuple[str, str, Optional[str]]:
        """Parses a kernel string.

        Args:
            kernel: The kernel string to parse. Can be 'slug', 'owner/slug', or 'owner/slug/version'.

        Returns:
            A tuple of (owner, slug, version).
        """
        if not kernel:
            raise ValueError("A kernel must be specified")

        if "/" in kernel:
            self.validate_kernel_string(kernel)
            parts = kernel.split("/")
            owner = parts[0]
            slug = parts[1]
            version = parts[2] if len(parts) > 2 else None
            return owner, slug, version
        else:
            owner = self.get_config_value(self.CONFIG_NAME_USER) or ""
            return owner, kernel, None

    @staticmethod
    def _kernel_version_label(version: str) -> str:
        """Formats a kernel version for the API's `version_label` field.

        `kernels push` reports versions as plain numbers, but the API expects them written as
        `v<N>` and returns 404 for the bare number. A number is prefixed; anything else, including
        a value that already reads `v2`, is passed through unchanged.
        """
        return f"v{version}" if version.isdigit() else version

    def validate_resources(
        self, folder: str, resources: List[Dict[str, Union[str, Dict[str, List[Dict[str, str]]]]]]
    ) -> None:
        """Validates the existence and uniqueness of resource files in a folder.

        This method is a wrapper that validates the existence of files and ensures
        that there are no duplicates for a given folder and set of resources.

        Args:
            folder (str): The folder to validate.
            resources (List[Dict[str, Union[str, Dict[str, List[Dict[str, str]]]]]]): One or more resources to validate within the folder.

        Returns:
            None:
        """
        self.validate_files_exist(folder, resources)
        self.validate_no_duplicate_paths(resources)

    def validate_files_exist(
        self, folder: str, resources: List[Dict[str, Union[str, Dict[str, List[Dict[str, str]]]]]]
    ) -> None:
        """Ensures that one or more resource files exist in a folder.

        Args:
            folder (str): The folder to validate.
            resources (List[Dict[str, Union[str, Dict[str, List[Dict[str, str]]]]]]): One or more resources to validate within the folder.

        Returns:
            None:
        """
        for item in resources:
            file_name = cast(str, item.get("path"))
            full_path = os.path.join(folder, file_name)
            if not os.path.isfile(full_path):
                raise ValueError("%s does not exist" % full_path)

    def validate_no_duplicate_paths(
        self, resources: List[Dict[str, Union[str, Dict[str, List[Dict[str, str]]]]]]
    ) -> None:
        """Ensures that the user has not provided duplicate paths in a list of resources.

        Args:
            resources (List[Dict[str, Union[str, Dict[str, List[Dict[str, str]]]]]]): One or more resources to validate for duplicate paths.

        Returns:
            None:
        """
        paths = set()
        for item in resources:
            file_name = item.get("path")
            if file_name in paths:
                raise ValueError("%s path was specified more than once in the metadata" % file_name)
            paths.add(cast(str, file_name))

    def convert_to_dataset_file_metadata(self, file_data, path):
        """Converts a set of file_data to a metadata file at a given path.

        Args:
            file_data: A dictionary of file data to write to the file.
            path: The path to which to write the metadata.

        Returns:
            A dictionary representing the metadata.
        """
        as_metadata = {"path": os.path.join(path, file_data["name"]), "description": file_data["description"]}

        schema = {}
        fields = []
        for column in file_data["columns"]:
            field = {"name": column["name"], "title": column["description"], "type": column["type"]}
            fields.append(field)
        schema["fields"] = fields
        as_metadata["schema"] = schema

        return as_metadata

    def validate_date(self, date):
        datetime.strptime(date, "%Y-%m-%d")

    def sanitize_markdown(self, markdown: str) -> str:
        return bleach.clean(markdown)

    def confirmation(self, action: str = "", default_to_yes: bool = False):
        if len(action):
            question = f"Are you sure you want to {action}?"
        else:
            question = "Are you sure?"
        prompt = "[Y/n]" if default_to_yes else "[yes/no]"
        options = {"yes": True, "y": True, "no": False, "n": False}
        if default_to_yes:
            options[""] = True
        while True:
            sys.stdout.write("{} {} ".format(question, prompt))
            try:
                choice = input().strip().lower()
            except EOFError:
                # Closed stdin can never produce a valid answer; treat it as "no" rather than looping.
                sys.stdout.write("\n")
                return False
            if choice in options:
                return options[choice]
            sys.stdout.write("Please respond with 'y' or 'n'.\n")

    def _check_response_version(self, response: Response):
        if self.already_printed_version_warning:
            return
        latest_version_str = response.headers.get("X-Kaggle-APIVersion")
        if latest_version_str:
            current_version = parse(kaggle.__version__)
            latest_version = parse(latest_version_str)
            if latest_version > current_version:
                print(
                    "Warning: Looks like you're using an outdated `kaggle` "
                    f"version (installed: {current_version}), please consider "
                    f"upgrading to the latest version ({latest_version_str})"
                )
                self.already_printed_version_warning = True

    def get_response_processor(self):
        return self._check_response_version

    # ---- Benchmarks CLI ----

    # -- Constants --

    _TERMINAL_RUN_STATES = {
        BenchmarkTaskRunState.BENCHMARK_TASK_RUN_STATE_COMPLETED,
        BenchmarkTaskRunState.BENCHMARK_TASK_RUN_STATE_ERRORED,
    }

    _PENDING_CREATION_STATES = {
        BenchmarkTaskVersionCreationState.BENCHMARK_TASK_VERSION_CREATION_STATE_QUEUED,
        BenchmarkTaskVersionCreationState.BENCHMARK_TASK_VERSION_CREATION_STATE_RUNNING,
    }

    _TASK_CREATION_COMPLETED = BenchmarkTaskVersionCreationState.BENCHMARK_TASK_VERSION_CREATION_STATE_COMPLETED
    _TASK_CREATION_ERRORED = BenchmarkTaskVersionCreationState.BENCHMARK_TASK_VERSION_CREATION_STATE_ERRORED

    # -- Static helpers --

    @staticmethod
    def _make_task_slug(task: str, version: Optional[int] = None) -> ApiBenchmarkTaskSlug:
        """Build an ApiBenchmarkTaskSlug from a (pre-normalized) task string.

        Supports the ``owner/task`` format: when the string contains a ``/``,
        the part before it is used as ``owner_slug`` and the part after as
        ``task_slug``. Without a ``/`` only ``task_slug`` is set and the owner
        defaults to the current user on the server. When ``version`` is None or 0
        the server uses the task's latest version.
        """
        slug = ApiBenchmarkTaskSlug()
        if "/" in task:
            owner, task_slug = task.split("/", 1)
            slug.owner_slug = owner
            slug.task_slug = task_slug
        else:
            slug.task_slug = task
        # Versions are 1-based. The SDK reads an unset version back as 0, and setting 0
        # explicitly would send "versionNumber": 0, which the server looks up literally.
        if version:
            slug.version_number = version
        return slug

    @staticmethod
    def _slugify_task(task: str) -> str:
        """Slugify a task name while preserving the ``owner/task`` separator.

        The generic ``slugify()`` replaces ``/`` with ``-``, which destroys
        the owner/task structure that ``_make_task_slug`` relies on.  This
        helper slugifies each segment independently so that
        ``owner/my-task`` becomes ``owner/my-task``
        instead of ``owner-my-task``.

        Raises:
            ValueError: If either the owner or task segment is empty
                (e.g. ``/task``, ``owner/``, ``/``).
        """
        parts = task.split("/", 1)
        slugified = [slugify(p) for p in parts]
        if len(slugified) == 2 and not all(slugified):
            raise ValueError(f"Invalid task format '{task}'. Use 'task-name' or 'owner/task-name'.")
        return "/".join(slugified)

    @staticmethod
    def _normalize_model_slug(slug: str) -> str:
        """Normalize a model slug (possibly in proxy/provider format) to the database format.

        e.g. 'xai/grok-4.3' -> 'grok-4.3'
             'anthropic/claude-sonnet-4-6@default' -> 'claude-sonnet-4-6-default'
        """
        slug = slug.split("/")[-1] if "/" in slug else slug
        return slug.replace("@", "-")

    @staticmethod
    def _normalize_model_list(model) -> list:
        """Normalize a model argument (str, list, or None) into a list of normalized slugs."""
        if isinstance(model, list):
            raw_list = model
        else:
            raw_list = [model] if model else []
        return [KaggleApi._normalize_model_slug(m) for m in raw_list]

    @staticmethod
    def _paginate(fetch_page, get_items):
        """Exhaust a paginated API, returning all items."""
        items = []
        page_token = ""
        while True:
            response = fetch_page(page_token)
            items.extend(get_items(response))
            page_token = getattr(response, "next_page_token", None) or ""
            if not page_token:
                break
        return items

    @staticmethod
    def _clean_enum_str(s: str) -> str:
        """Remove long prefixes from enum strings for display."""
        s = str(s)
        s = s.replace("BenchmarkTaskVersionCreationState.BENCHMARK_TASK_VERSION_CREATION_STATE_", "")
        s = s.replace("BenchmarkTaskRunState.BENCHMARK_TASK_RUN_STATE_", "")
        return s

    @staticmethod
    def _format_state(state) -> str:
        """Render an enum state in Titlecase (e.g. ``Completed``, ``Kernel_Without_Run``)."""
        return KaggleApi._clean_enum_str(state).title()

    @staticmethod
    def _ansi(code: str, text: str, stream=None) -> str:
        """Wrap text in ANSI escape codes, stripping them for non-TTY output."""
        if stream is None:
            stream = sys.stdout
        if not hasattr(stream, "isatty") or not stream.isatty():
            return text
        return f"\033[{code}m{text}\033[0m"

    @classmethod
    def _bold(cls, text: str) -> str:
        """Bold text, TTY-aware."""
        return cls._ansi("1", text)

    @classmethod
    def _warn(cls, text: str, stream=None) -> str:
        """Yellow warning text, TTY-aware."""
        return cls._ansi("1;33", text, stream or sys.stderr)

    @classmethod
    def _warn_detail(cls, text: str, stream=None) -> str:
        """Yellow detail text (non-bold), TTY-aware."""
        return cls._ansi("33", text, stream or sys.stderr)

    @classmethod
    def _error(cls, text: str) -> str:
        """Red error text, TTY-aware."""
        return cls._ansi("1;31", text)

    @classmethod
    def _error_detail(cls, text: str) -> str:
        """Red detail text (non-bold), TTY-aware."""
        return cls._ansi("31", text)

    @staticmethod
    def _format_time(t) -> str:
        """Format a timestamp to seconds precision for display."""
        if isinstance(t, datetime):
            return t.strftime("%Y-%m-%d %H:%M:%S")
        return str(t).split(".")[0] if t else ""

    @staticmethod
    def _print_task_table(tasks):
        """Print a list of benchmark tasks in a aligned table."""
        max_task_len = max((len(t.slug.task_slug) for t in tasks), default=40)
        max_task_len = max(max_task_len, 40)

        print(f"{'Task':<{max_task_len}} {'Status':<20} {'Created':<20}")
        print(f"{'─' * max_task_len} {'─' * 20} {'─' * 20}")
        for t in tasks:
            print(
                f"{t.slug.task_slug:<{max_task_len}}"
                f" {KaggleApi._clean_enum_str(t.creation_state).title():<20} {KaggleApi._format_time(t.create_time):<20}"
            )

    @staticmethod
    def _print_run_table(runs):
        """Print a list of benchmark task runs in an aligned table."""
        model_col = max((len(KaggleApi._normalize_model_slug(r.model_version_slug)) for r in runs), default=20)
        model_col = max(model_col, 20)
        time_col = 19  # exact width of "%Y-%m-%d %H:%M:%S"
        print(f"{'Model':<{model_col}} {'Status':<15} {'Started':<{time_col}} {'Ended':<{time_col}}")
        print(f"{'─' * model_col} {'─' * 15} {'─' * time_col} {'─' * time_col}")
        errors = []
        for r in runs:
            slug = KaggleApi._normalize_model_slug(r.model_version_slug)
            print(
                f"{slug:<{model_col}} {KaggleApi._clean_enum_str(r.state).title():<15} "
                f"{KaggleApi._format_time(r.start_time):<{time_col}} {KaggleApi._format_time(r.end_time):<{time_col}}"
            )
            if r.state == BenchmarkTaskRunState.BENCHMARK_TASK_RUN_STATE_ERRORED and r.error_message:
                errors.append((slug, r.error_message))

        if errors:
            print()
            print(f"{KaggleApi._error('Errors:')}")
            for slug, msg in errors:
                # Server-captured error_message may include a full Python traceback. The actual
                # exception line is last; everything above is stack noise. Show just that line.
                last_line = next((ln for ln in reversed(msg.strip().splitlines()) if ln.strip()), msg.strip())
                print(f"{KaggleApi._error(f'  [{slug}]')} {KaggleApi._error_detail(last_line.strip())}")

    @staticmethod
    def _strip_ipython_magics(source: str) -> str:
        """Remove IPython/Jupyter magic lines so ast.parse() can handle them.

        Replaces magic lines with blank lines to preserve line numbers for
        accurate AST node positions.  Handles cell magics (%%cmd), line
        magics (%cmd), and shell escapes (!cmd).

        Note: jupytext's ``comment_magics`` only comments the magic line, not
        the cell body, so non-Python content still breaks ``ast.parse()``.
        """

        def _to_blank_lines(m: re.Match) -> str:
            """Replace matched content with the same number of newlines."""
            return "\n" * m.group().count("\n")

        # Cell magics: %%magic ... spanning to the next blank line or EOF.
        source = re.sub(
            r"^[ \t]*%%\w[^\n]*\n(?:[ \t]*\S[^\n]*\n)*",
            _to_blank_lines,
            source,
            flags=re.MULTILINE,
        )
        # Line magics (%cmd ...) and shell escapes (!cmd ...).
        source = re.sub(
            r"^[ \t]*(?:%(?!%)|!)\w[^\n]*$",
            _to_blank_lines,
            source,
            flags=re.MULTILINE,
        )
        return source

    @staticmethod
    def _get_task_names_from_file(file_content: str) -> List[str]:
        """Extract task names from a Python file."""
        import ast

        task_names: list[str] = []
        cleaned = KaggleApi._strip_ipython_magics(file_content)
        try:
            tree = ast.parse(cleaned)
        except SyntaxError:
            return []

        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue

            for decorator in node.decorator_list:
                func = decorator.func if isinstance(decorator, ast.Call) else decorator

                if not (
                    (isinstance(func, ast.Name) and func.id == "task")
                    or (isinstance(func, ast.Attribute) and func.attr == "task")
                ):
                    continue

                name = None
                if isinstance(decorator, ast.Call):
                    # Check keyword: @task(name="...")
                    name = next(
                        (
                            k.value.value
                            for k in decorator.keywords
                            if k.arg == "name" and isinstance(k.value, ast.Constant)
                        ),
                        None,
                    )
                    # Check first positional arg: @task("...")
                    if name is None and decorator.args and isinstance(decorator.args[0], ast.Constant):
                        name = decorator.args[0].value

                task_names.append(str(name) if name else node.name.title().replace("_", " "))

        return task_names

    @staticmethod
    def _validate_task_in_file(task: str, file: str, file_content: str):
        """Validate that the task name is defined in the Python file.

        Comparison is done on slugified names so that "my_task", "My Task",
        and "my-task" all match the same task.
        """
        task_names = KaggleApi._get_task_names_from_file(file_content)
        if not task_names:
            raise ValueError(
                f"No @task decorators found in '{file}'. Add at least one @task decorator to define a task."
            )
        task_slug = slugify(task)
        slugified_names = {slugify(n): n for n in task_names}
        if task_slug not in slugified_names:
            raise ValueError(f"Task '{task}' not found in '{file}'. Available tasks: {', '.join(slugified_names)}")

    @staticmethod
    def _convert_py_to_notebook(source: str) -> str:
        """Convert a percent-format .py file to .ipynb JSON string."""
        import jupytext

        notebook = jupytext.reads(source, fmt="py:percent")
        notebook.metadata["kernelspec"] = {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        }
        return jupytext.writes(notebook, fmt="ipynb")

    @staticmethod
    def _full_task_url(url: str) -> str:
        """Ensure a task URL is absolute."""
        return f"https://www.kaggle.com{url}" if url.startswith("/") else url

    # -- Instance helpers (API calls) --

    def _get_benchmark_task(self, task: str, kaggle, allow_not_found=False, version: Optional[int] = None):
        """Get benchmark task details from the server.

        Args:
            task: A pre-normalized task slug string.
            allow_not_found: If True, returns None on 403/404 instead of raising.
                If False (default), raises ValueError with a friendly message.
            version: Task version number to fetch; the latest version when None.
        """
        request = ApiGetBenchmarkTaskRequest()
        request.slug = self._make_task_slug(task, version)
        try:
            return self.with_retry(kaggle.benchmarks.benchmark_tasks_api_client.get_benchmark_task)(request)
        except HTTPError as e:
            if e.response.status_code in (403, 404):
                if allow_not_found:
                    return None
                label = f"'{task}'" if version is None else f"'{task}' version {version}"
                raise ValueError(
                    f"Task {label} not found. Verify the name or run 'kaggle benchmarks tasks list' to see available tasks."
                ) from None
            raise

    def _fetch_task_runs(self, kaggle, task, models=None):
        """Fetch all runs for a task, optionally filtered by models."""
        request = ApiListBenchmarkTaskRunsRequest()
        request.task_slug = self._make_task_slug(task)
        models = self._normalize_model_list(models)
        if models:
            request.model_version_slugs = models

        def _fetch(page_token):
            self._set_paging(request, None, page_token)
            return self.with_retry(kaggle.benchmarks.benchmark_tasks_api_client.list_benchmark_task_runs)(request)

        runs = self._paginate(_fetch, lambda r: r.runs or [])

        # Client-side filter as fallback since the server may ignore model_version_slugs.
        if models:
            model_set = set(models)
            runs = [r for r in runs if self._normalize_model_slug(r.model_version_slug) in model_set]

        return runs

    def _fetch_all_benchmark_models(self, kaggle):
        """Fetch all available benchmark models from the server."""

        def _fetch_page(page_token):
            req = ApiListBenchmarkModelsRequest()
            if page_token:
                req.page_token = page_token
            return self.with_retry(kaggle.benchmarks.benchmarks_api_client.list_benchmark_models)(req)

        return self._paginate(_fetch_page, lambda r: r.benchmark_models)

    def _select_models_interactively(self, kaggle, page_size=20):
        """Prompt the user to pick benchmark models from a paginated list."""
        available = self._fetch_all_benchmark_models(kaggle)
        if not available:
            raise ValueError("No benchmark models available. Cannot schedule runs.")

        total = len(available)
        total_pages = math.ceil(total / page_size)
        current_page = 0
        num_width = len(str(total))

        modality_max = 20
        modalities = [
            self._truncate(self._format_modalities(getattr(m, "version", None)), modality_max) for m in available
        ]
        labels = [f"{i + 1:>{num_width}}. {m.display_name}" for i, m in enumerate(available)]
        slugs = [m.version.slug for m in available]
        model_col = max(len("Model"), max(len(label) for label in labels))
        slug_col = max(len("Slug"), max((len(s) for s in slugs), default=4))
        modality_col = max(len("Modality"), max((len(m) for m in modalities), default=8))

        while True:
            start = current_page * page_size
            end = min(start + page_size, total)
            print(f"\nShowing {start + 1}-{end} of {total} models available:\n")
            print(f"{'Model':<{model_col}} {'Slug':<{slug_col}} {'Modality':<{modality_col}}")
            print(f"{'─' * model_col} {'─' * slug_col} {'─' * modality_col}")
            for i in range(start, end):
                print(f"{labels[i]:<{model_col}} {slugs[i]:<{slug_col}} {modalities[i]:<{modality_col}}")

            nav_hints = []
            if total_pages > 1:
                print(f"[Page {current_page + 1}/{total_pages}]")
                if current_page < total_pages - 1:
                    nav_hints.append("'n'= next")
                if current_page > 0:
                    nav_hints.append("'p'= prev")

            prompt_parts = ["\nEnter model numbers (comma-separated)"]
            if nav_hints:
                prompt_parts.extend(nav_hints)
            try:
                selection = input(", ".join(prompt_parts) + ": ").strip().lower()
            except EOFError:
                raise ValueError(
                    "No model specified and no input received. "
                    "Pass one or more models with -m/--model, or use "
                    "'kaggle benchmarks tasks models' to list available models."
                ) from None

            if selection == "n" and current_page < total_pages - 1:
                current_page += 1
            elif selection == "p" and current_page > 0:
                current_page -= 1
            else:
                try:
                    indices = [int(s) for s in selection.split(",")]
                    return [available[i - 1].version.slug for i in indices]
                except (ValueError, IndexError):
                    raise ValueError(f"'{selection}' is not a valid choice. Enter a list of numbers (e.g., 1,3,4).")

    @staticmethod
    def _truncate(s: str, max_len: int) -> str:
        """Truncate *s* to *max_len* characters, appending an ellipsis when shortened."""
        return s if len(s) <= max_len else s[: max_len - 1] + "…"

    @staticmethod
    def _format_modalities(version) -> str:
        """Render a model version's modalities as ``Input-to-Output`` (e.g., ``Image-Text-to-Text``)."""

        def names(mods):
            try:
                out = []
                for m in mods or []:
                    name = getattr(m, "name", "")
                    if name and "UNSPECIFIED" not in name:
                        out.append(name.replace("MODALITY_", "").title())
                return sorted(set(out))
            except TypeError:
                return []

        in_names = names(getattr(version, "input_modalities", None))
        out_names = names(getattr(version, "output_modalities", None))
        if not in_names and not out_names:
            return ""
        if in_names == out_names and len(in_names) >= 3:
            return "Any-to-Any"
        return f"{'-'.join(in_names) or 'Unknown'}-to-{'-'.join(out_names) or 'Unknown'}"

    _ADAPTIVE_POLL_START = 5  # Initial adaptive polling interval in seconds
    # Lower bound for --poll-interval. Tied to the adaptive start: polling more
    # frequently than the backoff's own starting interval would just hammer
    # Kaggle's servers with no benefit, so 5s is the sane minimum.
    _MIN_POLL_INTERVAL = _ADAPTIVE_POLL_START  # 5s
    # Default --wait timeout. A Kaggle notebook runs for at most 12 hours, so an
    # unbounded wait can never outlast the submission; cap it at that maximum.
    _DEFAULT_WAIT_TIMEOUT = 12 * 60 * 60  # 12 hours, in seconds

    @staticmethod
    def _adaptive_sleep(current_interval, poll_interval, verbose=False):
        """Sleep for the current interval and return the next adaptive interval.

        The interval increases by 50% each call, capped at poll_interval.
        """
        if verbose:
            print(f"  Adaptive polling sleep: {current_interval}s")
        time.sleep(current_interval)
        return min(poll_interval, int(current_interval * 1.5))

    def _poll_task_creation(self, kaggle, task, wait, poll_interval, verbose=False):
        """Poll task creation status until terminal or timeout. Returns True on completion, False on timeout."""
        start_time = time.time()
        current_interval = min(self._ADAPTIVE_POLL_START, poll_interval)
        while True:
            task_info = self._get_benchmark_task(task, kaggle)
            state = task_info.creation_state

            if state == BenchmarkTaskVersionCreationState.BENCHMARK_TASK_VERSION_CREATION_STATE_COMPLETED:
                return True
            elif state not in self._PENDING_CREATION_STATES:
                error_msg = f"Task '{task}' creation failed (status: {self._clean_enum_str(state)})."
                error = getattr(task_info, "error", None) or getattr(task_info, "creation_error_message", None)
                if error:
                    error_msg += f"\n  Error: {error}"
                raise ValueError(error_msg)

            print(f"   Task status: {self._clean_enum_str(state)}...")

            if wait > 0 and (time.time() - start_time) > wait:
                print(
                    f"Timed out after {wait}s waiting for task creation.\n"
                    f"Check status with: kaggle b t status {task}"
                )
                return False

            current_interval = self._adaptive_sleep(current_interval, poll_interval, verbose)

    def _poll_runs(self, kaggle, task, models, wait, poll_interval, verbose=False):
        """Poll run status until all runs are terminal or timeout."""
        print("Waiting for run(s) to complete...")
        start_time = time.time()
        current_interval = min(self._ADAPTIVE_POLL_START, poll_interval)
        while True:
            all_runs = self._fetch_task_runs(kaggle, task, models)

            if all_runs and all(r.state in self._TERMINAL_RUN_STATES for r in all_runs):
                print("All runs completed:")
                for r in all_runs:
                    print(f"  {self._normalize_model_slug(r.model_version_slug)}: {self._clean_enum_str(r.state)}")

                errored = [r for r in all_runs if r.state == BenchmarkTaskRunState.BENCHMARK_TASK_RUN_STATE_ERRORED]
                if errored:
                    details = []
                    for r in errored:
                        slug = self._normalize_model_slug(r.model_version_slug)
                        msg = (getattr(r, "error_message", None) or "").strip() or "No error message"
                        details.append(f"  [{slug}]\n    {msg}")
                    raise ValueError(f"{len(errored)} run(s) failed. Details below:\n" + "\n".join(details))
                return

            pending = sum(1 for r in all_runs if r.state not in self._TERMINAL_RUN_STATES)
            print(f"  {pending} run(s) still in progress...")

            if wait > 0 and (time.time() - start_time) > wait:
                print(f"Timed out after {wait}s waiting for runs.\nCheck status with: kaggle b t status {task}")
                return

            current_interval = self._adaptive_sleep(current_interval, poll_interval, verbose)

    # -- Public CLI methods --

    @staticmethod
    def _translate_model_proxy_error(e):
        """Re-raise a Model Proxy HTTPError as a ValueError with actionable causes.

        Args:
            e: The HTTPError raised by a Model Proxy endpoint.

        Raises:
            ValueError: For 404 and 403 responses, which have known causes.
            HTTPError: The original error, for any other status.
        """
        status = e.response.status_code if e.response is not None else None
        if status == 404:
            raise ValueError(
                "Endpoint not found (404). Possible causes:\n"
                "  1. Kaggle Benchmarks is currently in beta and isn't enabled on your account.\n"
                "     Request access from the Kaggle Benchmarks team and try again once enabled.\n"
                "  2. Your Kaggle CLI may be out of date.\n"
                "     Upgrade with `pip install --upgrade kaggle` and re-run this command."
            ) from None
        if status == 403:
            raise ValueError(
                "Authentication failed (403). Possible causes:\n"
                "  1. Your account is missing phone or identity verification.\n"
                "     Verify at https://www.kaggle.com/settings.\n"
                "  2. Your Kaggle API credentials are stale or invalid.\n"
                "     Regenerate at https://www.kaggle.com/settings/api and replace ~/.kaggle/access_token (or kaggle.json)."
            ) from None
        raise e

    def _fetch_model_proxy_env(self, source):
        with self.build_kaggle_client() as kaggle:
            # Tag this request so kaggle-analytics can distinguish
            # `kaggle benchmarks init` from `kaggle benchmarks auth` — both hit
            # the same endpoint via this helper and would otherwise be
            # indistinguishable in request logs.
            kaggle.http_client()._session.headers["X-Kaggle-CLI-Source"] = f"benchmarks-{source}"
            request = ApiCreateDefaultModelProxyTokenRequest()
            try:
                response = kaggle.models.model_proxy_api_client.create_default_model_proxy_token(request)
            except HTTPError as e:
                self._translate_model_proxy_error(e)
        return {
            "MODEL_PROXY_URL": response.base_uri,
            "MODEL_PROXY_API_KEY": response.token,
            "MODEL_PROXY_EXPIRY_TIME": response.expiry_time.isoformat() + "Z" if response.expiry_time else "",
        }

    def _write_benchmarks_env(self, env_vars, no_confirm, env_file, quiet=False):
        env_file_abs = os.path.abspath(env_file)

        print("The following configuration will be set:")

        api_key = env_vars.get("MODEL_PROXY_API_KEY", "")
        if api_key:
            # Showing the last 4 chars of a high-entropy token is industry standard (Stripe, GitHub, AWS)
            # for letting users identify which credential is in use without disclosing recoverable bits.
            print(f"  API Key  (ends in ...{api_key[-4:]})")  # lgtm[py/clear-text-logging-sensitive-data]
        expiry_iso = env_vars.get("MODEL_PROXY_EXPIRY_TIME", "")
        if expiry_iso:
            print(f"  Expires: {self._format_expiry(expiry_iso)}")

        label_width = 17
        defaults = [
            ("Default LLM", env_vars.get("LLM_DEFAULT")),
            ("Default Judge", env_vars.get("LLM_DEFAULT_EVAL")),
        ]
        defaults = [(label, value) for label, value in defaults if value]
        for i, (label, value) in enumerate(defaults):
            prefix = "\n" if i == 0 else ""
            print(f"{prefix}  {label.ljust(label_width)}{value}")

        llms_available = env_vars.get("LLMS_AVAILABLE", "")
        if llms_available:
            llms = [llm.strip() for llm in llms_available.split(",") if llm.strip()]
            if llms:
                label = "LLMs Available".ljust(label_width)
                print(f"\n  {label}{llms[0]}")
                continuation = " " * (2 + label_width)
                for llm in llms[1:]:
                    print(f"{continuation}{llm}")

        print()

        if not no_confirm:
            if not self.confirmation(f"write these settings to {os.path.basename(env_file_abs)}", default_to_yes=True):
                return False

        # Upsert in place rather than append so reruns don't stack duplicates
        # in the user's .env and don't silently shadow any hand-edited values.
        for key, value in env_vars.items():
            dotenv.set_key(env_file_abs, key, value, quote_mode="never")

        if not quiet:
            print(f"Environment variables have been written to {env_file_abs}.")
        return True

    @staticmethod
    def _format_expiry(iso_timestamp):
        try:
            expiry = datetime.fromisoformat(iso_timestamp.rstrip("Z")).replace(tzinfo=timezone.utc)
        except ValueError:
            return iso_timestamp
        total = int((expiry - datetime.now(timezone.utc)).total_seconds())
        if total <= 0:
            return "Expired"
        if total < 3600:
            n = max(1, total // 60)
            return f"In {n} minute{'s' if n != 1 else ''}"
        if total < 86400:
            n = total // 3600
            return f"In {n} hour{'s' if n != 1 else ''}"
        n = total // 86400
        return f"In {n} day{'s' if n != 1 else ''}"

    def _write_benchmarks_example(self, example_file, quiet=False):
        example_file = os.path.abspath(example_file)
        if os.path.exists(example_file):
            if not quiet:
                print(f"Example file already exists at '{example_file}', skipping.", file=sys.stderr)
            return

        with open(example_file, "w", encoding="utf-8") as f:
            f.write(BENCHMARKS_EXAMPLE_TASK)

        if not quiet:
            print(f"Example benchmark task file has been written to {example_file}.")

    def _write_benchmarks_reference(self, directory, quiet=False):
        ref_file = os.path.join(os.path.abspath(directory), "kaggle_benchmarks_reference.md")
        if os.path.exists(ref_file):
            if not quiet:
                print(f"Reference file already exists at '{ref_file}', skipping.", file=sys.stderr)
            return

        with open(ref_file, "w", encoding="utf-8") as f:
            f.write(BENCHMARKS_SYNTAX_REF)

        if not quiet:
            print(f"Syntax reference has been written to {ref_file}.")

    def benchmarks_auth_cli(self, no_confirm=False, env_file=".env"):
        env_vars = self._fetch_model_proxy_env(source="auth")
        self._write_benchmarks_env(env_vars, no_confirm, env_file)

    def benchmarks_quota(self):
        """Fetches the current user's Model Proxy (AI inference) quota balances.

        Returns:
            An ApiGetModelProxyQuotasResponse with a quota_balances field holding
            one balance per refill period (daily and monthly).
        """
        with self.build_kaggle_client() as kaggle:
            try:
                return kaggle.models.model_proxy_api_client.get_model_proxy_quotas(ApiGetModelProxyQuotasRequest())
            except HTTPError as e:
                self._translate_model_proxy_error(e)

    def benchmarks_quota_cli(self, csv_display=False, output_format=None):
        """A client wrapper for benchmarks_quota.

        Args:
            csv_display: If True, print comma-separated values instead of a table.
            output_format: The output format to use.
        """
        response = self.benchmarks_quota()
        rows = []
        for balance in response.quota_balances or []:
            used = balance.quota_used
            total = balance.total_quota_allowed
            rows.append(
                SimpleNamespace(
                    period=self._format_refill_period(balance.refill_period),
                    used=f"${used:.2f}",
                    remaining=f"${max(0.0, total - used):.2f}",
                    total=f"${total:.2f}",
                    refill_at=balance.refill_time.isoformat() if balance.refill_time else "",
                )
            )
        if not rows:
            print("No quota information available")
            return
        fields = ["period", "used", "remaining", "total", "refillAt"]
        self.print_results(
            rows,
            fields,
            csv_display=csv_display,
            output_format=output_format,
        )

    @staticmethod
    def _format_refill_period(refill_period):
        """Renders a ModelProxyQuotaRefillPeriod as a display label."""
        labels = {
            ModelProxyQuotaRefillPeriod.DAILY: "Daily",
            ModelProxyQuotaRefillPeriod.MONTHLY: "Monthly",
        }
        return labels.get(refill_period, "Unknown")

    def benchmarks_init_cli(self, no_confirm=False, env_file=".env", example_file="example_task.py"):
        print("Initializing Kaggle Benchmarks environment")
        print(f"  Target:  {os.path.abspath(env_file)}\n")
        env_vars = self._fetch_model_proxy_env(source="init")
        env_vars.update(
            {
                "LLM_DEFAULT": "google/gemini-3-flash-preview",
                "LLM_DEFAULT_EVAL": "google/gemini-3-flash-preview",
                "LLMS_AVAILABLE": "anthropic/claude-sonnet-5@default,deepseek-ai/deepseek-r1-0528,google/gemini-3-flash-preview,google/gemini-3.1-flash-lite-preview,ibm/granite-4.0-h-small,openai/gpt-5.4-nano-2026-03-17,openai/gpt-oss-120b,qwen/qwen3-next-80b-a3b-instruct",
            }
        )
        if not self._write_benchmarks_env(env_vars, no_confirm, env_file, quiet=True):
            return
        self._write_benchmarks_example(example_file, quiet=True)
        self._write_benchmarks_reference(os.path.dirname(os.path.abspath(example_file)), quiet=True)

        env_name = os.path.basename(os.path.abspath(env_file))
        example_name = os.path.basename(os.path.abspath(example_file))
        ref_name = "kaggle_benchmarks_reference.md"
        col_width = max(len(env_name), len(example_name), len(ref_name)) + 3

        print("\nEnvironment initialized!")
        print("\nFiles created in ./:")
        print(f"  {env_name.ljust(col_width)}(API keys & configuration)")
        print(f"  {example_name.ljust(col_width)}(Starter template)")
        print(f"  {ref_name.ljust(col_width)}(Syntax guide)")
        print("\nNext step:")
        print("  Run your first task using the example file:")
        print(f"  $ kaggle b t push what-is-kaggle -f {example_name} --wait")

    def benchmarks_tasks_push_cli(self, task, file, wait=None, poll_interval=60, verbose=False, kaggle_datasets=None):
        if poll_interval is not None and poll_interval <= 0:
            raise ValueError("--poll-interval must be a positive integer")
        if not os.path.isfile(file):
            raise ValueError(f"File '{file}' does not exist.")
        if not file.endswith(".py"):
            raise ValueError(f"File '{file}' must be a Python (.py) file.")

        try:
            with open(file, encoding="utf-8-sig") as f:
                content = f.read()
        except UnicodeDecodeError as e:
            raise ValueError(f"{file} is not UTF-8 encoded, please re-save it as UTF-8") from e
        self._validate_task_in_file(task, file, content)

        task_slug = slugify(task)
        if task_slug != task:
            msg1 = self._warn(f"⚠ Warning: task name {task!r} was normalized to slug {task_slug!r}.")
            msg2 = self._warn_detail(f"  Use {task_slug!r} in future commands.")
            print(f"\n{msg1}\n{msg2}\n", file=sys.stderr)

        notebook_content = self._convert_py_to_notebook(content)

        with self.build_kaggle_client() as kaggle:
            # If a previous push is still being created, wait or error.
            task_info = self._get_benchmark_task(task_slug, kaggle, allow_not_found=True)
            is_new_version = task_info is not None
            if task_info and task_info.creation_state in self._PENDING_CREATION_STATES:
                if wait is None:
                    raise ValueError(
                        f"Task '{task_slug}' creation is still pending. "
                        f"Run again with the --wait flag to wait for completion."
                    )
                print(f"Task '{task_slug}' is already being created. Waiting for it to finish...")
                self._poll_task_creation(kaggle, task_slug, wait, poll_interval, verbose=verbose)

            # Warn if re-pushing without datasets when previous version had them
            if task_info and not kaggle_datasets:
                prev_options = getattr(task_info, "options", None)
                if prev_options and prev_options.dataset_data_sources:
                    prev_sources = ", ".join(prev_options.dataset_data_sources)
                    msg1 = self._warn(
                        f"⚠ Warning: The previous version of '{task_slug}' had attached "
                        f"Kaggle datasets: {prev_sources}"
                    )
                    msg2 = self._warn_detail("  Re-pushing without --kaggle-dataset / -d will detach them.")
                    msg3 = self._warn_detail(
                        f"  To keep them, add: {' '.join(f'-d {s}' for s in prev_options.dataset_data_sources)}"
                    )
                    print(f"{msg1}\n{msg2}\n{msg3}", file=sys.stderr)

            request = ApiCreateBenchmarkTaskRequest()
            request.slug = task_slug
            request.text = notebook_content

            # Attach Kaggle datasets if specified
            if kaggle_datasets:
                options = BenchmarkTaskOptions()
                options.dataset_data_sources = kaggle_datasets
                request.options = options

            response = self.with_retry(kaggle.benchmarks.benchmark_tasks_api_client.create_benchmark_task)(request)
            error = getattr(response, "error", None)
            if error:
                raise ValueError(f"Failed to push task. Error: {error}")

            url = self._full_task_url(response.url)
            model_output_url = re.sub(r"/\d+/?$", "", url) + "?compare=true"
            banner_subject = f"new version of {task_slug}" if is_new_version else task_slug
            print(f"\nPushed {banner_subject}")
            print(f"   Task Details:  {url}")

            if wait is None:
                print(f"   Model Output:  {model_output_url}")
                self._print_attach_result(response, kaggle_datasets)
                print("\nNext steps:")
                print("   Check creation status:")
                print(f"   $ kaggle b t status {task_slug}\n")
                print("   Select models to run (or use -m to skip the menu):")
                print(f"   $ kaggle b t run {task_slug}")
            else:
                print("\nStatus")
                completed = self._poll_task_creation(kaggle, task_slug, wait, poll_interval, verbose=verbose)
                if completed:
                    print("\nCompleted")
                    print(f"   Model Output:  {model_output_url}")
                self._print_attach_result(response, kaggle_datasets)
                if completed:
                    print("\nNext step:")
                    print("   Select models to run (or use -m to skip the menu):")
                    print(f"   $ kaggle b t run {task_slug}")

    def _print_attach_result(self, response, kaggle_datasets):
        if not kaggle_datasets:
            return
        attached = getattr(response, "options", None)
        if attached and attached.dataset_data_sources:
            print(f"Attached Kaggle dataset(s): {', '.join(attached.dataset_data_sources)}")
        invalid = getattr(response, "invalid_dataset_sources", None)
        if invalid:
            msg = self._warn(f"⚠ Warning: The following Kaggle datasets could not be resolved: {', '.join(invalid)}")
            print(msg, file=sys.stderr)

    def benchmarks_tasks_run_cli(self, task, model=None, wait=None, poll_interval=60, verbose=False):
        if poll_interval is not None and poll_interval <= 0:
            raise ValueError("--poll-interval must be a positive integer")
        models = self._normalize_model_list(model)
        task = self._slugify_task(task)

        with self.build_kaggle_client() as kaggle:
            # Verify the task exists and is ready to run
            task_info = self._get_benchmark_task(task, kaggle)
            state = task_info.creation_state
            if state != self._TASK_CREATION_COMPLETED:
                error_msg = (
                    f"Task '{task}' is not ready to run (status: {self._clean_enum_str(state)}). "
                    f"Only completed tasks can be run."
                )
                if task_info.creation_error_message:
                    error_msg += f"\n  Error: {task_info.creation_error_message}"
                raise ValueError(error_msg)

            if not models:
                models = self._select_models_interactively(kaggle)
                print(f"Selected models: {models}")

            request = ApiBatchScheduleBenchmarkTaskRunsRequest()
            request.task_slugs = [self._make_task_slug(task)]
            request.model_version_slugs = models

            try:
                response = self.with_retry(
                    kaggle.benchmarks.benchmark_tasks_api_client.batch_schedule_benchmark_task_runs
                )(request)
            except HTTPError as e:
                if e.response.status_code == 404:
                    raise ValueError(
                        f"Failed to schedule runs. Some model names may be invalid: {models}. "
                        f"Run 'kaggle benchmarks tasks run {task}' without -m to select from available models."
                    ) from None
                raise
            print(f"Submitted run(s) for task '{task}'.")
            for model_slug, res in zip(models, response.results):
                if res.run_scheduled:
                    print(f"  {model_slug}: Scheduled")
                else:
                    print(f"  {model_slug}: Skipped ({res.run_skipped_reason})")

            if wait is None:
                print("\nNext steps:")
                print("   Check run status:")
                print(f"   $ kaggle b t status {task}")
            else:
                self._poll_runs(kaggle, task, models, wait, poll_interval, verbose=verbose)

    def benchmarks_tasks_list_cli(self, name_regex=None, status=None, page_size=None, show_all=False):
        request = ApiListBenchmarkTasksRequest()
        if name_regex:
            request.regex_filter = name_regex
        if status:
            request.status_filter = status

        with self.build_kaggle_client() as kaggle:

            def _fetch(page_token):
                self._set_paging(request, None, page_token)
                return self.with_retry(kaggle.benchmarks.benchmark_tasks_api_client.list_benchmark_tasks)(request)

            all_tasks = self._paginate(_fetch, lambda r: r.tasks or [])
            if name_regex or status:
                empty_message = "No tasks found matching the given filters."
            else:
                empty_message = "No tasks found. Use 'kaggle b t push' to create one."
            if show_all:
                self._paginated_task_display(
                    all_tasks,
                    page_size=max(len(all_tasks), 1),
                    interactive=False,
                    empty_message=empty_message,
                )
            else:
                self._paginated_task_display(all_tasks, page_size=page_size or 20, empty_message=empty_message)

    def _paginated_task_display(self, tasks, page_size=20, interactive=True, empty_message="No tasks found."):
        """Display *tasks* one page at a time with an interactive n/p/q prompt."""
        total = len(tasks)
        if total == 0:
            print(empty_message)
            return

        # Extract owner username from a task URL of the form /benchmarks/tasks/{user}/{slug}/{ver}.
        username = None
        for t in tasks:
            parts = (getattr(t, "url", "") or "").strip("/").split("/")
            if len(parts) >= 3 and parts[0] == "benchmarks" and parts[1] == "tasks":
                username = parts[2]
                break

        total_pages = max(1, (total + page_size - 1) // page_size)
        page = 1
        while True:
            start = (page - 1) * page_size
            end = min(start + page_size, total)
            url_hint = f" (https://www.kaggle.com/benchmarks/tasks/{username}/)" if username else ""
            print(f"\nShowing {start + 1}-{end} of {total} tasks{url_hint}\n")
            self._print_task_table(tasks[start:end])

            if total_pages == 1 or not interactive:
                return

            print(f"\n[Page {page}/{total_pages}] [n]ext, [p]rev, [q]uit: ", end="", flush=True)
            try:
                choice = input().strip().lower()
            except EOFError:
                return
            if choice == "q":
                return
            if choice == "n" and page < total_pages:
                page += 1
            elif choice == "p" and page > 1:
                page -= 1

    def benchmarks_tasks_status_cli(self, task, model=None):
        task = self._slugify_task(task)
        with self.build_kaggle_client() as kaggle:
            task_info = self._get_benchmark_task(task, kaggle)
            print(f"Task:     {task_info.slug.task_slug}")
            version = task_info.slug.version_number or "unset"
            print(f"Version:  {version}")
            print(f"Status:   {self._format_state(task_info.creation_state)}")
            if task_info.creation_error_message:
                print(f"Error:    {task_info.creation_error_message}")
            print(f"Created:  {self._format_time(task_info.create_time)}")
            print(f"Public:   {getattr(task_info, 'is_public', False)}")
            url = getattr(task_info, "url", None)
            if url:
                print(f"Task URL: {self._full_task_url(url)}\n")
            options = getattr(task_info, "options", None)
            if options and options.dataset_data_sources:
                print(f"Datasets: {', '.join(options.dataset_data_sources)}")

            runs = self._fetch_task_runs(kaggle, task, model)

            if not runs:
                print(f"No runs yet. Use 'kaggle b t run {task}' to start one.")
                return

            self._print_run_table(runs)
            print(f"\nView logs: kaggle b t log {task} [-m <model>]")

    @staticmethod
    def _format_model_hint(model):
        """Format a human-readable model filter hint for error messages."""
        if isinstance(model, str):
            return f" for model '{model}'"
        if model:
            joined = "', '".join(model)
            return f" for model(s) '{joined}'"
        return ""

    def benchmarks_tasks_download_cli(
        self,
        task,
        model=None,
        output=None,
        include_source=False,
        force=False,
        trajectories=False,
        version=None,
        no_extract=False,
    ):
        """Download output files for completed/errored benchmark task runs.

        With ``trajectories``, download the task version's agent trajectories instead
        (see ``_download_task_trajectories``).
        """
        if trajectories:
            if model:
                raise ValueError(
                    "-m/--model can't be used with --trajectories: the trajectories download covers every "
                    "model's latest run."
                )
            if include_source:
                raise ValueError("-s/--include-source can't be used with --trajectories.")
            return self._download_task_trajectories(task, version, output, force, no_extract)
        if version is not None or no_extract:
            raise ValueError("-v/--version and --no-extract can only be used with --trajectories.")

        task = self._slugify_task(task)
        output = output or "."

        with self.build_kaggle_client() as kaggle:
            task_info = self._get_benchmark_task(task, kaggle)
            version = str(task_info.slug.version_number) if task_info.slug.version_number else "unset"
            runs = self._fetch_task_runs(kaggle, task, model)

            if not runs:
                model_hint = self._format_model_hint(model)
                print(f"No runs found for task '{task}'{model_hint}.")
                print(f"Use 'kaggle b t run {task}' to start one.")
                print(f"\nDone: 0 runs downloaded.")
                return

            downloadable = [r for r in runs if r.state in self._TERMINAL_RUN_STATES]
            if not downloadable:
                pending = len(runs)
                print(f"No downloadable runs yet — {pending} run(s) still in progress.")
                print(f"Use 'kaggle b t status {task}' to check progress.")
                print(f"\nDone: 0 runs downloaded.")
                return

            target_dir = os.path.join(output, task)
            print(f"Downloading output runs for {task}")
            print(f"Target directory:  {target_dir}/\n")

            display_files = [f"{self._normalize_model_slug(r.model_version_slug)}/{r.id}/" for r in downloadable]
            model_col = max((len(self._normalize_model_slug(r.model_version_slug)) for r in downloadable), default=20)
            model_col = max(model_col, 20)
            file_col = max((len(f) for f in display_files), default=40)
            file_col = max(file_col, 40)
            size_col = 10
            prog_col = 10

            print(f"{'Model':<{model_col}} {'File':<{file_col}} {'Size':<{size_col}} {'Progress':<{prog_col}}")
            print(f"{'─' * model_col} {'─' * file_col} {'─' * size_col} {'─' * prog_col}")

            downloaded, cached, cached_without_source = 0, 0, 0
            for r, display_file in zip(downloadable, display_files):
                slug = self._normalize_model_slug(r.model_version_slug)
                # Hierarchical layout: {output}/{task}/{version}/{model}/{run_id}/
                outdir = os.path.join(output, task, version, slug, str(r.id))
                row_prefix = f"{slug:<{model_col}} {display_file:<{file_col}}"

                if os.path.isdir(outdir) and os.listdir(outdir) and not force:
                    size_str = self._format_size(self._dir_size(outdir))
                    print(f"{row_prefix} {size_str:<{size_col}} {'Cached':<{prog_col}}")
                    cached += 1
                    # If the caller asked for source notebooks with -s but the cached dir
                    # was built without them, count it so we can emit a tip at the end.
                    # Skip detection requires --force to re-download.
                    if include_source and not any(
                        os.path.exists(os.path.join(outdir, n))
                        for n in ("__notebook__.ipynb", "__notebook_source__.ipynb")
                    ):
                        cached_without_source += 1
                    continue

                dl_request = ApiDownloadBenchmarkTaskRunOutputRequest()
                dl_request.run_id = r.id
                dl_request.include_source = include_source
                response = self.with_retry(
                    kaggle.benchmarks.benchmark_tasks_api_client.download_benchmark_task_run_output
                )(dl_request)
                zipfile_path = outdir + ".zip"
                size_str = ""
                # Download and extract to a staging directory, then swap on
                # success so a failed download doesn't destroy a previous
                # good output when using --force.
                tmp_outdir = outdir + ".download"
                if os.path.isdir(tmp_outdir):
                    shutil.rmtree(tmp_outdir)
                try:
                    # quiet=True: intermediate zip, extracted and removed below
                    self.download_file(response, zipfile_path, kaggle.http_client(), quiet=True)
                    # Note: extractall() is safe here because the zip originates from
                    # the trusted Kaggle server, not user-supplied input (zip-slip).
                    with zipfile.ZipFile(zipfile_path, "r") as zf:
                        os.makedirs(tmp_outdir, exist_ok=True)
                        zf.extractall(tmp_outdir)
                except zipfile.BadZipFile:
                    print(f"{row_prefix} {size_str:<{size_col}} {'Bad zip':<{prog_col}}")
                    if os.path.isdir(tmp_outdir):
                        shutil.rmtree(tmp_outdir)
                    continue
                except Exception:
                    # Clean up partial zip and staging dir on failure
                    if os.path.exists(zipfile_path):
                        os.remove(zipfile_path)
                    if os.path.isdir(tmp_outdir):
                        shutil.rmtree(tmp_outdir)
                    raise
                os.remove(zipfile_path)
                # Swap: remove old output only after new download succeeds
                if os.path.isdir(outdir):
                    shutil.rmtree(outdir)
                os.rename(tmp_outdir, outdir)
                # Report extracted on-disk size, matching the cached branch above.
                size_str = self._format_size(self._dir_size(outdir))
                downloaded += 1
                print(f"{row_prefix} {size_str:<{size_col}} {'Done':<{prog_col}}")

            parts = [f"{n} run(s) {label}" for n, label in ((downloaded, "downloaded"), (cached, "cached")) if n]
            print(f"\nDone: {', '.join(parts) or '0 runs downloaded'}.")

            # Tip: -s alone won't backfill source notebooks into already-cached dirs.
            # The check that gates re-download (os.path.isdir(outdir)) doesn't peek inside,
            # so the cached row stays untouched even though it lacks the requested files.
            if cached_without_source:
                print(
                    f"\nTip: {cached_without_source} cached run(s) lack source notebooks. "
                    f"Re-run with -f -s to fetch them."
                )

    def _download_task_trajectories(self, task, version, output, force, no_extract):
        """Download the agent trajectories of a benchmark task version (``download --trajectories``).

        The server returns a zip holding each candidate model's latest-run trajectory
        files (``{candidate}/{trial}/...``) plus a ``runs.json`` manifest. It is
        written to ``{output}/{task}/{version}/trajectories/`` (extracted), or kept as
        ``{output}/{task}/{version}/trajectories.zip`` with ``no_extract``.
        """
        if version is not None and version <= 0:
            raise ValueError("--version must be a positive integer")
        task = self._slugify_task(task)
        output = output or "."

        with self.build_kaggle_client() as kaggle:
            # Resolve the version up front so the local path names a concrete version
            # (a "latest" directory would silently go stale after the next push) and
            # so a missing task gets the same friendly error as the other commands.
            task_info = self._get_benchmark_task(task, kaggle, version=version)
            # The SDK reads an omitted version as 0; fall back to an explicit -v (or None).
            resolved_version = task_info.slug.version_number or version
            # Same "unset" fallback as `download`, so both share <output>/<task>/<version>/.
            target = os.path.join(
                output, task, str(resolved_version or "unset"), "trajectories.zip" if no_extract else "trajectories"
            )
            display_target = target if no_extract else target + os.sep

            if not force and self._trajectories_present(target, no_extract):
                label = self._version_label(resolved_version)
                print(f"Trajectories for {task} ({label}) already downloaded: {display_target}")
                print("Use -f/--force to re-download.")
            else:
                self._download_trajectories(kaggle, task, resolved_version, target, no_extract)
                print(f"Saved trajectories to {display_target}")
            self._print_trajectories_summary(self._read_trajectories_manifest(target, no_extract))

    @staticmethod
    def _version_label(version) -> str:
        return f"version {version}" if version else "latest version"

    def _download_trajectories(self, kaggle, task, version, target, no_extract):
        """Fetch the trajectories zip to *target*, extracting it unless *no_extract*.

        Downloads (and extracts) into a staging path, then swaps it in on success so a
        failed download doesn't destroy a previous good copy when using --force.
        """
        version_label = self._version_label(version)
        request = ApiDownloadBenchmarkTaskTrajectoriesRequest()
        request.slug = self._make_task_slug(task, version)
        try:
            response = self.with_retry(
                kaggle.benchmarks.benchmark_tasks_api_client.download_benchmark_task_trajectories
            )(request)
        except HTTPError as e:
            status = getattr(e.response, "status_code", None)
            detail = str(e).strip()
            if status == 400:
                # FAILED_PRECONDITION: no result has a trajectory, or they exceed the size limit.
                raise ValueError(
                    f"Cannot download trajectories for task '{task}' ({version_label}): {detail}"
                ) from None
            if status in (403, 404):
                message = (
                    f"Unable to download trajectories for task '{task}' ({version_label}) (HTTP {status}).\n"
                    "  Trajectory downloads may not be enabled for your account yet, or you may not have\n"
                    "  permission to download this task's results."
                )
                if detail:
                    message += f"\n  Server message: {detail}"
                raise ValueError(message) from None
            raise

        print(f"Downloading trajectories for {task} ({version_label})")
        staging = target + ".download"
        staging_zip = staging if no_extract else target + ".zip.download"
        self._remove_path(staging)
        try:
            self.download_file(response, staging_zip, kaggle.http_client(), quiet=False)
            if no_extract:
                if not zipfile.is_zipfile(staging_zip):
                    raise _corrupt_zip_error(staging_zip)
            else:
                os.makedirs(staging, exist_ok=True)
                _extract_and_remove_zip(staging_zip, staging)
        except BaseException:
            self._remove_path(staging_zip, staging)
            self._clear_resume_marker(staging_zip)
            raise
        self._remove_path(target)
        os.rename(staging, target)

    @staticmethod
    def _remove_path(*paths):
        """Delete each of *paths* (file, directory or symlink, even a dangling one) if it exists."""
        for path in paths:
            if os.path.islink(path):
                os.unlink(path)
            elif os.path.isdir(path):
                shutil.rmtree(path)
            elif os.path.exists(path):
                os.remove(path)

    @staticmethod
    def _trajectories_present(target, no_extract) -> bool:
        if no_extract:
            return os.path.isfile(target)
        return os.path.isdir(target) and bool(os.listdir(target))

    @staticmethod
    def _read_trajectories_manifest(target, no_extract):
        """Return the parsed ``runs.json`` list from an extracted dir or a zip, or None."""
        try:
            if no_extract:
                with zipfile.ZipFile(target, "r") as zf:
                    raw = zf.read("runs.json")
            else:
                with open(os.path.join(target, "runs.json"), "rb") as f:
                    raw = f.read()
            runs = json.loads(raw)
        except (OSError, KeyError, ValueError, zipfile.BadZipFile):
            return None
        return runs if isinstance(runs, list) else None

    @classmethod
    def _print_trajectories_summary(cls, runs):
        """Print per-candidate trial counts and a total from a ``runs.json`` manifest."""
        if runs is None:
            print("No runs.json manifest found; unable to count trials.")
            return
        rows = [
            (str(r.get("candidate") or ""), len(r.get("trials") or []), cls._format_state(r.get("state") or ""))
            for r in runs
            if isinstance(r, dict)
        ]
        if rows:
            name_col = max(len("Model"), *(len(name) for name, _, _ in rows))
            print(f"\n{'Model':<{name_col}}  {'Trials':>6}  State")
            print(f"{'─' * name_col}  {'─' * 6}  {'─' * 10}")
            for name, trials, state in rows:
                print(f"{name:<{name_col}}  {trials:>6}  {state}")
        print(f"\nDone: {sum(trials for _, trials, _ in rows)} trial(s) across {len(rows)} run(s).")

    @staticmethod
    def _format_size(n) -> str:
        """Render a byte count as ``1.06KB`` / ``2.34MB`` / etc."""
        if n is None:
            return ""
        n = float(n)
        for unit in ("B", "KB", "MB", "GB", "TB"):
            if n < 1024 or unit == "TB":
                return f"{n:.2f}{unit}" if unit != "B" else f"{int(n)}B"
            n /= 1024
        return f"{n:.2f}PB"

    @staticmethod
    def _dir_size(path) -> int:
        total = 0
        for dirpath, _, filenames in os.walk(path):
            for f in filenames:
                fp = os.path.join(dirpath, f)
                if os.path.isfile(fp):
                    total += os.path.getsize(fp)
        return total

    @staticmethod
    def _print_log_entry(log_entry, flush=False):
        """Print a single log entry, returning (lines_printed, ended_with_newline).

        Log entries from the benchmark server are either:
        - dicts with a "data" key containing the log text, or
        - raw strings/values to print as-is.
        """
        if isinstance(log_entry, dict) and "data" in log_entry:
            text = log_entry["data"]
            print(text, end="", flush=flush)
            # Count visual lines: newlines, plus one for a partial trailing
            # line that is printed but has no newline terminator.
            lines = text.count("\n")
            if text and not text.endswith("\n"):
                lines += 1
            return lines, text.endswith("\n")
        if isinstance(log_entry, dict):
            text = json.dumps(log_entry)
        else:
            text = str(log_entry)
        print(text, flush=flush)
        return 1, True

    def benchmarks_tasks_log_cli(self, task, model=None):
        """Print execution logs for benchmark task run(s)."""
        task = self._slugify_task(task)

        with self.build_kaggle_client() as kaggle:
            self._get_benchmark_task(task, kaggle)
            runs = self._fetch_task_runs(kaggle, task, model)

            if not runs:
                model_hint = self._format_model_hint(model)
                print(f"No runs found for task '{task}'{model_hint}. Use 'kaggle b t run {task}' to start one.")
                return

            for run in runs:
                slug = self._normalize_model_slug(run.model_version_slug)
                state = self._clean_enum_str(run.state)

                print(f"\n═══ Logs for {slug} (Run {run.id}) [{state}] ═══")

                request = ApiGetBenchmarkTaskRunLogsRequest()
                request.run_id = run.id

                # QUEUED runs have no logs yet — the server may return 404.
                # Catch per-run so one missing log doesn't abort the whole command.
                try:
                    response = self.with_retry(
                        kaggle.benchmarks.benchmark_tasks_api_client.get_benchmark_task_run_logs
                    )(request)
                except HTTPError as e:
                    status = getattr(e.response, "status_code", None)
                    print(f"  (No logs available — server returned {status})", file=sys.stderr)
                    print(f"═══ (0 lines) ═══")
                    continue

                line_count = 0
                content_type = response.headers.get("Content-Type", "")
                if "text/event-stream" in content_type:
                    # Active run — stream SSE events in real-time.
                    # Note: the SSE spec allows multi-line data: continuation,
                    # but currently the server emits one data: line per event
                    # so we treat each line independently.
                    last_ended_with_newline = True
                    for line in response.iter_lines():
                        decoded = line.decode("utf-8") if isinstance(line, bytes) else line
                        if decoded.startswith("data:"):
                            event_data = decoded[5:].lstrip()
                            try:
                                entry = json.loads(event_data)
                            except (json.JSONDecodeError, ValueError):
                                entry = event_data
                            lines, last_ended_with_newline = self._print_log_entry(entry, flush=True)
                            line_count += lines
                        elif decoded.strip():
                            print(decoded, flush=True)
                            line_count += 1
                            last_ended_with_newline = True
                    if not last_ended_with_newline:
                        print()
                else:
                    # Completed/errored run — persisted log
                    try:
                        logs = json.loads(response.text)
                    except (json.JSONDecodeError, ValueError):
                        logs = None

                    if isinstance(logs, list):
                        last_ended_with_newline = True
                        for log_entry in logs:
                            lines, last_ended_with_newline = self._print_log_entry(log_entry)
                            line_count += lines
                        if not last_ended_with_newline:
                            print()
                    else:
                        print(response.text)
                        line_count = response.text.count("\n")

                print(f"═══ ({line_count} lines) ═══")

            # Summary
            models_seen = {self._normalize_model_slug(r.model_version_slug) for r in runs}
            print(f"\nShowed logs for {len(runs)} run(s) across {len(models_seen)} model(s).")

    def benchmarks_tasks_models_cli(self):
        """List all available benchmark models."""
        with self.build_kaggle_client() as kaggle:
            models = self._fetch_all_benchmark_models(kaggle)
            if not models:
                print("No benchmark models available. This may be a temporary issue — try again later.")
                return

            col_slug = 30
            col_name = 30
            header = f"{'Slug':<{col_slug}} {'Display Name':<{col_name}}"
            print(header)
            print("-" * (col_slug + col_name))
            for m in models:
                print(f"{m.version.slug:<{col_slug}} {m.display_name:<{col_name}}")

    def benchmarks_tasks_delete_cli(self, task, no_confirm=False):
        # TODO: Normalize task name via slugify(task) when server supports delete.
        print("Delete is not supported by the server yet.", file=sys.stderr)

    def benchmarks_tasks_publish_cli(self, task, publish_backing_notebook=True):
        """Publish a benchmark task, making it public."""
        task = self._slugify_task(task)

        with self.build_kaggle_client() as kaggle:
            # Verify the task exists first
            task_info = self._get_benchmark_task(task, kaggle)

            # Check if already public
            if getattr(task_info, "is_public", False):
                print(f"Task '{task}' is already public.")
                if publish_backing_notebook and not getattr(task_info, "is_backing_notebook_published", False):
                    print("Publishing the backing notebook...")
                elif publish_backing_notebook:
                    print("Backing notebook is already published.")
                    return
                else:
                    return

            request = ApiPublishBenchmarkTaskRequest()
            request.slug = self._make_task_slug(task)
            request.publish_backing_notebook = publish_backing_notebook

            response = self.with_retry(kaggle.benchmarks.benchmark_tasks_api_client.publish_benchmark_task)(request)

            url = self._full_task_url(response.url)
            print(f"Task '{task}' published successfully.")
            print(f"{self._bold(f'Task URL: {url}')}")

            if publish_backing_notebook:
                if getattr(response, "is_backing_notebook_published", False):
                    print("Backing notebook also published.")
                else:
                    print("Note: No backing notebook is associated with this task.", file=sys.stderr)

    def benchmark_leaderboard_view(self, benchmark: str, version: Optional[int] = None) -> ApiBenchmarkLeaderboard:
        """View a leaderboard based on a benchmark name.

        Args:
            benchmark (str): The benchmark name (owner/slug) to view leaderboard for.
            version (Optional[int]): The benchmark version (optional).

        Returns:
            ApiBenchmarkLeaderboard: The leaderboard response.
        """
        owner_slug, benchmark_slug = self.split_benchmark_string(benchmark)
        with self.build_kaggle_client() as kaggle:
            request = ApiGetBenchmarkLeaderboardRequest()
            request.owner_slug = owner_slug
            request.benchmark_slug = benchmark_slug
            if version is not None:
                request.version_number = version
            response = self.with_retry(kaggle.benchmarks.benchmarks_api_client.get_benchmark_leaderboard)(request)
        return response

    def benchmark_leaderboard_cli(
        self,
        benchmark,
        version=None,
        view=False,
        download=False,
        path=None,
        csv_display=False,
        output_format=None,
        quiet=False,
    ):
        """A wrapper for benchmark_leaderboard_view that will print the results or download them.

        Args:
            benchmark (str): The benchmark name (owner/slug) to view leaderboard for.
            version (Optional[int]): The benchmark version (optional).
            view (bool): If True, show the results in the terminal.
            download (bool): If True, download the leaderboard as CSV.
            path (Optional[str]): Path to download folder.
            csv_display (bool): If True, print CSV instead of table (legacy).
            output_format (Optional[str]): The output format to use.
            quiet (bool): Suppress verbose output.
        """
        if not view and not download:
            raise ValueError("Either --show or --download must be specified")

        owner_slug, benchmark_slug = self.split_benchmark_string(benchmark)

        response = self.benchmark_leaderboard_view(benchmark, version)

        if not response.rows:
            if not quiet:
                print("No results found")
            return

        # Flatten the response. Columns are keyed by (slug, name) in server order:
        # some leaderboards (e.g. Game Arena) send every column with an empty slug.
        tasks = {}  # (slug, name) -> field
        for row in response.rows:
            for result in row.task_results:
                tasks.setdefault((result.benchmark_task_slug, result.benchmark_task_name), f"task_{len(tasks)}")

        fields = ["model"] + list(tasks.values())
        labels = ["Model"] + [name for _, name in tasks]

        items = []
        for row in response.rows:
            row_view = BenchmarkLeaderboardRowView(row.model_version_name)
            for field_name in tasks.values():
                setattr(row_view, field_name, "N/A")
            for result in row.task_results:
                field_name = tasks[(result.benchmark_task_slug, result.benchmark_task_name)]
                score = "N/A"
                if result.result:
                    if result.result.numeric_result:
                        score = str(result.result.numeric_result.value)
                    # `boolean_result` coerces unset to False, so it can never be None here;
                    # `in` is KaggleObject's presence check (the field is declared optional),
                    # which keeps an unscored result at "N/A" instead of reporting it as "Fail".
                    elif "boolean_result" in result.result:
                        score = "Pass" if result.result.boolean_result else "Fail"
                setattr(row_view, field_name, score)
            items.append(row_view)

        if download:
            if path is None:
                effective_path = self.get_default_download_dir("benchmarks", benchmark_slug)
            else:
                effective_path = path

            os.makedirs(effective_path, exist_ok=True)
            file_name = benchmark_slug + "_leaderboard.csv"
            outfile = os.path.join(effective_path, file_name)

            with open(outfile, "w", newline="", encoding="utf-8") as f:
                with redirect_stdout(f):
                    self.print_csv(items, fields, labels)
            if not quiet:
                print(f"Leaderboard downloaded to {outfile}")

        if view:
            self.print_results(
                items,
                fields,
                labels=labels,
                csv_display=csv_display,
                output_format=output_format,
            )


class BenchmarkLeaderboardRowView(object):

    def __init__(self, model):
        self.model = model


class TqdmBufferedReader(io.BufferedReader):

    def __init__(self, raw, progress_bar):
        """Initializes a new instance of the TqdmBufferedReader class.

        This is a helper class to implement an io.BufferedReader.

        Args:
            raw: The raw bytes data to pass to the buffered reader.
            progress_bar: The progress bar to initialize the reader.
        """
        io.BufferedReader.__init__(self, raw)
        self.progress_bar = progress_bar

    def read(self, *args, **kwargs):
        """Read the buffer, passing named and non named arguments to the io.BufferedReader function."""
        buf = io.BufferedReader.read(self, *args, **kwargs)
        self.increment(len(buf))
        return buf

    def increment(self, length):
        """Increments the reader by a given length.

        Args:
            length: The number of bytes by which to increment the reader.
        """
        self.progress_bar.update(length)


# This defines print_attributes(), which is very handy for inspecting
# objects returned by the Kaggle API.

from pprint import pprint
from inspect import getmembers
from types import FunctionType, SimpleNamespace


def attributes(obj):
    disallowed_names = {name for name, value in getmembers(type(obj)) if isinstance(value, FunctionType)}
    return {
        name: getattr(obj, name)
        for name in dir(obj)
        if name[0] != "_" and name not in disallowed_names and hasattr(obj, name)
    }


def print_attributes(obj):
    pprint(attributes(obj))


def _parse_format(format_value):
    """Parses a ``--format`` value modeled after gcloud.

    Returns a tuple ``(format_name, fields)`` where ``fields`` is a list of
    selected field names (empty when no projection was provided). Examples:

    >>> _parse_format("json")
    ('json', [])
    >>> _parse_format("json(current_version_number)")
    ('json', ['current_version_number'])
    >>> _parse_format("json(status, current_version_number)")
    ('json', ['status', 'current_version_number'])
    """
    if format_value is None:
        return None, []
    value = format_value.strip()
    paren = value.find("(")
    if paren == -1:
        return value, []
    if not value.endswith(")"):
        raise ValueError(f"Malformed --format value: {format_value!r}")
    name = value[:paren].strip()
    inner = value[paren + 1 : -1]
    fields = [f.strip() for f in inner.split(",") if f.strip()]
    return name, fields
