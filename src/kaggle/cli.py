#!/usr/bin/python
#
# Copyright 2019 Kaggle Inc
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

import argparse
import json
import sys

from requests.exceptions import HTTPError

import kaggle
from kaggle import KaggleApi
from kaggle import api
from kaggle.api.kaggle_api_extended import ISSUE_TRACKER_URL, format_http_error, print_auth_help, OutputFormat

# from rest import ApiException
ApiException = IOError


class _DefaultListSubParsersAction(argparse._SubParsersAction):
    """Subparsers action for `competitions pages` that defaults to `list`.

    `pages` accepts an optional competition positional (e.g. `pages titanic`)
    as well as the {list,create,update,delete} subcommands. argparse cannot
    carry both a positional and subparsers on the same parser -- it hands the
    first token to the subparsers action, so `pages titanic` (and even
    `pages list titanic`) used to fail with "invalid choice". Here the
    competition positional lives on the `list` subparser instead, and when the
    first token is not a known subcommand it is treated as `list <token>`.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Unbind the choices mapping so argparse's early choice check does not
        # reject a bare `pages <competition>`. add_parser() only fills
        # _name_parser_map, which __call__ uses to route real subcommands.
        self.choices = None

    def __call__(self, parser, namespace, values, option_string=None):
        if not values or values[0] not in self._name_parser_map:
            values = ["list", *values]
        # Options accepted on the `pages` parser itself (e.g. `--content` given
        # before the competition) are reset to their defaults when argparse
        # parses the subcommand in a throwaway namespace and copies every key
        # back. Preserve any value already set on the parent that the chosen
        # subcommand leaves at its default, and drop parent-only `list` options
        # when dispatching to another subcommand (`create`/`update`/`delete`).
        preserved = dict(vars(namespace))
        super().__call__(parser, namespace, values, option_string)
        chosen = self._name_parser_map[values[0]]
        chosen_dests = {a.dest for a in chosen._actions if a.default is not argparse.SUPPRESS}
        for action in parser._actions:
            dest = action.dest
            if action is self or action.default is argparse.SUPPRESS or dest in chosen_dests:
                continue
            if dest in preserved and preserved[dest] != action.default:
                opt = action.option_strings[-1] if action.option_strings else dest
                parser.error(f"argument {opt}: not allowed with subcommand '{values[0]}'")
            if hasattr(namespace, dest):
                delattr(namespace, dest)
        for action in chosen._actions:
            dest = action.dest
            if dest in preserved and getattr(namespace, dest, action.default) == action.default:
                setattr(namespace, dest, preserved[dest])
        for group in chosen._mutually_exclusive_groups:
            present = [a for a in group._group_actions if getattr(namespace, a.dest, a.default) != a.default]
            if len(present) > 1:
                first = present[0].option_strings[-1] if present[0].option_strings else present[0].dest
                second = present[1].option_strings[-1] if present[1].option_strings else present[1].dest
                parser.error(f"argument {second}: not allowed with argument {first}")


def main() -> None:
    parser = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter, epilog=Help.examples)

    parser.add_argument(
        "-v",
        "--version",
        action="version",
        help="Print the Kaggle CLI version",
        version="Kaggle CLI " + kaggle.__version__,
    )
    parser.add_argument(
        "-W",
        "--no-warn",
        dest="disable_version_warning",
        action="store_true",
        help="Disable out-of-date API version warning",
    )
    parser.add_argument(
        "--debug",
        dest="debug",
        action="store_true",
        help="Print the full traceback when an unexpected error occurs",
    )

    subparsers = parser.add_subparsers(title="commands", help=Help.kaggle, dest="command")
    subparsers.required = True
    subparsers.choices = Help.kaggle_choices  # type: ignore[assignment]
    parse_competitions(subparsers)
    parse_datasets(subparsers)
    parse_kernels(subparsers)
    parse_models(subparsers)
    parse_files(subparsers)
    parse_forums(subparsers)
    parse_benchmarks(subparsers)
    parse_config(subparsers)
    parse_auth(subparsers)
    parse_quota(subparsers)
    parse_search(subparsers)
    args = parser.parse_args()
    command_args = {}
    command_args.update(vars(args))
    del command_args["func"]
    del command_args["command"]
    if command_args["disable_version_warning"]:
        KaggleApi.already_printed_version_warning = True
    del command_args["disable_version_warning"]
    debug = command_args.pop("debug")
    if not api._authenticated:
        api.authenticate()

    error = False
    try:
        out = args.func(**command_args)
    except HTTPError as e:
        if e.response is not None and e.response.status_code == 401:
            # The token may have been revoked since its username was cached.
            api.clear_cached_access_token_username()
            print_auth_help()
        else:
            print(format_http_error(e), file=sys.stderr)
        out = None
        error = True
    except ApiException as e:
        print(e, file=sys.stderr)
        out = None
        error = True
    except ValueError as e:
        print(e, file=sys.stderr)
        out = None
        error = True
    except KeyboardInterrupt:
        print("User cancelled operation")
        out = None
    except Exception as e:
        # Anything reaching here is a bug in the CLI rather than user error, so
        # show a short message instead of a traceback the user cannot act on.
        if debug:
            raise
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        print(
            "\nIf this is unexpected, you can re-run with `kaggle --debug [command]` to see the full\n"
            f"traceback. If you think this is a bug, please report it at {ISSUE_TRACKER_URL}",
            file=sys.stderr,
        )
        out = None
        error = True
    if out is not None:
        print(out, end="")

    # This is so that scripts that pick up on error codes can tell when there was a failure
    if error:
        exit(1)


from typing import Any


def __parse_body(body) -> Any:
    try:
        return json.loads(body)
    except Exception as e:
        return {}


def _add_output_format_args(parser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument("-v", "--csv", dest="csv_display", action="store_true", help=Help.param_csv)
    group.add_argument(
        "--format",
        dest="output_format",
        help=Help.param_format,
    )


def _get_shared_topics_parser() -> argparse.ArgumentParser:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--page-size", dest="page_size", type=int, required=False, help=Help.param_page_size)
    shared.add_argument("--page-token", dest="page_token", required=False, help=Help.param_page_token)
    _add_output_format_args(shared)
    shared.add_argument("-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet)
    return shared


def _get_shared_competition_topics_parser() -> argparse.ArgumentParser:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("-p", "--page", dest="page", type=int, default=None, required=False, help=Help.param_page)
    shared.add_argument("--page-size", dest="page_size", type=int, required=False, help=Help.param_page_size)
    shared.add_argument("--page-token", dest="page_token", required=False, help=Help.param_page_token)
    _add_output_format_args(shared)
    shared.add_argument("-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet)
    return shared


def parse_competitions(subparsers) -> None:
    parser_competitions = subparsers.add_parser(
        "competitions", formatter_class=argparse.RawTextHelpFormatter, help=Help.group_competitions, aliases=["c"]
    )
    subparsers_competitions = parser_competitions.add_subparsers(title="commands", dest="command")
    subparsers_competitions.required = True
    subparsers_competitions.choices = Help.competitions_choices

    # Competitions list
    parser_competitions_list = subparsers_competitions.add_parser(
        "list", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_competitions_list
    )
    parser_competitions_list_optional = parser_competitions_list._action_groups.pop()
    parser_competitions_list_optional.add_argument(
        "--group", dest="group", required=False, help=Help.param_competition_group
    )
    parser_competitions_list_optional.add_argument(
        "--category", dest="category", required=False, help=Help.param_competition_category
    )
    parser_competitions_list_optional.add_argument(
        "--sort-by", dest="sort_by", required=False, help=Help.param_competition_sort_by
    )
    parser_competitions_list_optional.add_argument(
        "-p", "--page", dest="page", default=-1, type=int, required=False, help=Help.param_page
    )

    parser_competitions_list_optional.add_argument(
        "-s", "--search", dest="search", required=False, help=Help.param_search
    )
    _add_output_format_args(parser_competitions_list_optional)
    parser_competitions_list_optional.add_argument(
        "--page-size", dest="page_size", required=False, type=int, help=Help.param_page_size
    )
    parser_competitions_list_optional.add_argument(
        "--page-token", dest="page_token", required=False, help=Help.param_page_token
    )
    parser_competitions_list._action_groups.append(parser_competitions_list_optional)
    parser_competitions_list.set_defaults(func=api.competitions_list_cli)

    # Competitions list files
    parser_competitions_files = subparsers_competitions.add_parser(
        "files", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_competitions_files
    )
    parser_competitions_files_optional = parser_competitions_files._action_groups.pop()
    parser_competitions_files_optional.add_argument("competition", nargs="?", default=None, help=Help.param_competition)
    parser_competitions_files_optional.add_argument(
        "-c", "--competition", dest="competition_opt", required=False, help=argparse.SUPPRESS
    )
    _add_output_format_args(parser_competitions_files_optional)
    parser_competitions_files_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_files_optional.add_argument(
        "--page-token", dest="page_token", required=False, help=Help.param_page_token
    )
    parser_competitions_files_optional.add_argument(
        "--page-size", dest="page_size", required=False, default=20, type=int, help=Help.param_page_size
    )
    parser_competitions_files._action_groups.append(parser_competitions_files_optional)
    parser_competitions_files.set_defaults(func=api.competition_list_files_cli)

    # Competitions download
    parser_competitions_download = subparsers_competitions.add_parser(
        "download", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_competitions_download
    )
    parser_competitions_download_optional = parser_competitions_download._action_groups.pop()
    parser_competitions_download_optional.add_argument(
        "competition", nargs="?", default=None, help=Help.param_competition
    )
    parser_competitions_download_optional.add_argument(
        "-c", "--competition", dest="competition_opt", required=False, help=argparse.SUPPRESS
    )
    parser_competitions_download_optional.add_argument(
        "-f", "--file", dest="file_name", required=False, help=Help.param_competition_file
    )
    parser_competitions_download_optional.add_argument(
        "-p", "--path", dest="path", required=False, help=Help.param_downfolder
    )
    parser_competitions_download_optional.add_argument(
        "-w", "--wp", dest="path", action="store_const", const=".", required=False, help=Help.param_wp
    )
    parser_competitions_download_optional.add_argument(
        "--unzip", dest="unzip", action="store_true", help=Help.param_unzip
    )
    parser_competitions_download_optional.add_argument(
        "-o", "--force", dest="force", action="store_true", help=Help.param_force
    )
    parser_competitions_download_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_download._action_groups.append(parser_competitions_download_optional)
    parser_competitions_download.set_defaults(func=api.competition_download_cli)

    # Competitions submit
    parser_competitions_submit = subparsers_competitions.add_parser(
        "submit", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_competitions_submit
    )
    parser_competitions_submit_optional = parser_competitions_submit._action_groups.pop()
    parser_competitions_submit_optional.add_argument(
        "competition", nargs="?", default=None, help=Help.param_competition
    )
    parser_competitions_submit_optional.add_argument(
        "-c", "--competition", dest="competition_opt", required=False, help=argparse.SUPPRESS
    )
    parser_competitions_submit_optional.add_argument("-f", "--file", dest="file_name", help=Help.param_upfile)
    parser_competitions_submit_optional.add_argument("-k", "--kernel", dest="kernel", help=Help.param_code_kernel)
    parser_competitions_submit_optional.add_argument(
        "-m", "--message", dest="message", required=True, help=Help.param_competition_message
    )
    parser_competitions_submit_optional.add_argument("-v", "--version", dest="version", help=Help.param_code_version)
    parser_competitions_submit_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_submit_optional.add_argument(
        "--sandbox", dest="sandbox", action="store_true", help=Help.param_sandbox
    )
    parser_competitions_submit_optional.add_argument(
        "--wait",
        dest="wait",
        type=int,
        nargs="?",
        const=0,
        default=None,
        required=False,
        help=Help.param_submit_wait,
    )
    parser_competitions_submit_optional.add_argument(
        "--poll-interval",
        dest="poll_interval",
        type=int,
        default=60,
        required=False,
        help=Help.param_submit_poll_interval,
    )
    parser_competitions_submit._action_groups.append(parser_competitions_submit_optional)
    parser_competitions_submit.set_defaults(func=api.competition_submit_cli)

    # Competitions list submissions
    parser_competitions_submissions = subparsers_competitions.add_parser(
        "submissions", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_competitions_submissions
    )
    parser_competitions_submissions_optional = parser_competitions_submissions._action_groups.pop()
    parser_competitions_submissions_optional.add_argument(
        "competition", nargs="?", default=None, help=Help.param_competition
    )
    parser_competitions_submissions_optional.add_argument(
        "-c", "--competition", dest="competition_opt", required=False, help=argparse.SUPPRESS
    )
    _add_output_format_args(parser_competitions_submissions_optional)
    parser_competitions_submissions_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_submissions_optional.add_argument(
        "--page-size", dest="page_size", required=False, type=int, help=Help.param_page_size
    )
    parser_competitions_submissions_optional.add_argument(
        "--page-token", dest="page_token", required=False, help=Help.param_page_token
    )
    parser_competitions_submissions._action_groups.append(parser_competitions_submissions_optional)
    parser_competitions_submissions.set_defaults(func=api.competition_submissions_cli)

    # Competitions get single submission
    parser_competitions_submission = subparsers_competitions.add_parser(
        "submission", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_competitions_submission
    )
    parser_competitions_submission_optional = parser_competitions_submission._action_groups.pop()
    parser_competitions_submission_optional.add_argument(
        "submission_ref", nargs="?", default=None, help=Help.param_submission_ref
    )
    parser_competitions_submission_optional.add_argument(
        "-r", "--ref", dest="submission_ref_opt", required=False, help=argparse.SUPPRESS
    )
    parser_competitions_submission._action_groups.append(parser_competitions_submission_optional)
    parser_competitions_submission.set_defaults(func=api.competition_submission_cli)

    # Competitions leaderboard
    parser_competitions_leaderboard = subparsers_competitions.add_parser(
        "leaderboard", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_competitions_leaderboard
    )
    parser_competitions_leaderboard_optional = parser_competitions_leaderboard._action_groups.pop()
    parser_competitions_leaderboard_optional.add_argument(
        "competition", nargs="?", default=None, help=Help.param_competition
    )
    parser_competitions_leaderboard_optional.add_argument(
        "-c", "--competition", dest="competition_opt", required=False, help=argparse.SUPPRESS
    )
    parser_competitions_leaderboard_optional.add_argument(
        "-s", "--show", dest="view", action="store_true", help=Help.param_competition_leaderboard_view
    )
    parser_competitions_leaderboard_optional.add_argument(
        "-d", "--download", dest="download", action="store_true", help=Help.param_competition_leaderboard_download
    )
    parser_competitions_leaderboard_optional.add_argument(
        "--public", dest="public", action="store_true", help=Help.param_competition_leaderboard_public
    )
    parser_competitions_leaderboard_optional.add_argument("-p", "--path", dest="path", help=Help.param_downfolder)
    _add_output_format_args(parser_competitions_leaderboard_optional)
    parser_competitions_leaderboard_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_leaderboard_optional.add_argument(
        "--page-size", dest="page_size", required=False, type=int, help=Help.param_page_size
    )
    parser_competitions_leaderboard_optional.add_argument(
        "--page-token", dest="page_token", required=False, help=Help.param_page_token
    )
    parser_competitions_leaderboard._action_groups.append(parser_competitions_leaderboard_optional)
    parser_competitions_leaderboard.set_defaults(func=api.competition_leaderboard_cli)

    # Competitions list team public submissions
    parser_competitions_team_submissions = subparsers_competitions.add_parser(
        "team-submissions",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_competitions_team_submissions,
    )
    parser_competitions_team_submissions_optional = parser_competitions_team_submissions._action_groups.pop()
    parser_competitions_team_submissions_optional.add_argument(
        "team_id",
        type=int,
        help='Team ID (find these with "kaggle competitions leaderboard <competition> --show")',
    )
    _add_output_format_args(parser_competitions_team_submissions_optional)
    parser_competitions_team_submissions_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_team_submissions._action_groups.append(parser_competitions_team_submissions_optional)
    parser_competitions_team_submissions.set_defaults(func=api.competition_team_submissions_cli)

    # Competitions submission limits (your team's submission counts and remaining daily allowance)
    parser_competitions_submission_limits = subparsers_competitions.add_parser(
        "submission-limits",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_competitions_submission_limits,
    )
    parser_competitions_submission_limits_optional = parser_competitions_submission_limits._action_groups.pop()
    parser_competitions_submission_limits_optional.add_argument(
        "competition", nargs="?", default=None, help=Help.param_competition
    )
    parser_competitions_submission_limits_optional.add_argument(
        "-c", "--competition", dest="competition_opt", required=False, help=argparse.SUPPRESS
    )
    parser_competitions_submission_limits_optional.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit the limits as JSON instead of the human-readable view.",
    )
    parser_competitions_submission_limits_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_submission_limits._action_groups.append(parser_competitions_submission_limits_optional)
    parser_competitions_submission_limits.set_defaults(func=api.competition_get_submission_limits_cli)

    # Competitions download a single submission's file
    parser_competitions_submission_download = subparsers_competitions.add_parser(
        "submission-download",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_competitions_submission_download,
    )
    parser_competitions_submission_download_optional = parser_competitions_submission_download._action_groups.pop()
    parser_competitions_submission_download_optional.add_argument(
        "submission_id", nargs="?", default=None, type=int, help=Help.param_submission_id
    )
    parser_competitions_submission_download_optional.add_argument(
        "-i", "--id", dest="submission_id_opt", required=False, type=int, help=argparse.SUPPRESS
    )
    parser_competitions_submission_download_optional.add_argument(
        "-p", "--path", dest="path", required=False, help=Help.param_downfolder
    )
    parser_competitions_submission_download_optional.add_argument(
        "-o", "--force", dest="force", action="store_true", help=Help.param_force
    )
    parser_competitions_submission_download_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_submission_download._action_groups.append(parser_competitions_submission_download_optional)
    parser_competitions_submission_download.set_defaults(func=api.competition_download_submission_cli)

    # Competitions list episodes
    parser_competitions_episodes = subparsers_competitions.add_parser(
        "episodes", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_competitions_episodes
    )
    parser_competitions_episodes_optional = parser_competitions_episodes._action_groups.pop()
    parser_competitions_episodes_optional.add_argument(
        "submission_id",
        type=int,
        help='Submission ID (find yours with "kaggle competitions submissions <competition>")',
    )
    _add_output_format_args(parser_competitions_episodes_optional)
    parser_competitions_episodes_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_episodes._action_groups.append(parser_competitions_episodes_optional)
    parser_competitions_episodes.set_defaults(func=api.competition_list_episodes_cli)

    # Competitions episode replay
    parser_competitions_episode_replay = subparsers_competitions.add_parser(
        "replay", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_competitions_episode_replay
    )
    parser_competitions_episode_replay_optional = parser_competitions_episode_replay._action_groups.pop()
    parser_competitions_episode_replay_optional.add_argument(
        "episode_id", type=int, help='Episode ID (find these with "kaggle competitions episodes <submission_id>")'
    )
    parser_competitions_episode_replay_optional.add_argument(
        "-p", "--path", dest="path", required=False, help=Help.param_downfolder
    )
    parser_competitions_episode_replay_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_episode_replay._action_groups.append(parser_competitions_episode_replay_optional)
    parser_competitions_episode_replay.set_defaults(func=api.competition_episode_replay_cli)

    # Competitions episode agent logs
    parser_competitions_episode_logs = subparsers_competitions.add_parser(
        "logs", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_competitions_episode_logs
    )
    parser_competitions_episode_logs_optional = parser_competitions_episode_logs._action_groups.pop()
    parser_competitions_episode_logs_optional.add_argument(
        "episode_id", type=int, help='Episode ID (find these with "kaggle competitions episodes <submission_id>")'
    )
    parser_competitions_episode_logs_optional.add_argument(
        "agent_index", type=int, help="Agent index (0-based position of the agent in the episode)"
    )
    parser_competitions_episode_logs_optional.add_argument(
        "-p", "--path", dest="path", required=False, help=Help.param_downfolder
    )
    parser_competitions_episode_logs_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_episode_logs._action_groups.append(parser_competitions_episode_logs_optional)
    parser_competitions_episode_logs.set_defaults(func=api.competition_episode_agent_logs_cli)

    # Competitions pages (group: list / create)
    # Shared *options* only. The `competition` positional is NOT added here: on
    # the `pages` parser it would collide with the {list,create,...} subcommand
    # token, so it lives on the `list` subparser instead (see below).
    shared_competition_pages_list = argparse.ArgumentParser(add_help=False)
    shared_competition_pages_list.add_argument(
        "-c", "--competition", dest="competition_opt", required=False, help=argparse.SUPPRESS
    )
    _add_output_format_args(shared_competition_pages_list)
    shared_competition_pages_list.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    shared_competition_pages_list.add_argument(
        "--content", dest="content", action="store_true", help="Show full page content"
    )
    shared_competition_pages_list.add_argument(
        "--page-name",
        dest="page_name",
        required=False,
        help='Filter to a specific page (e.g. "description", "rules", "evaluation")',
    )

    parser_competitions_pages = subparsers_competitions.add_parser(
        "pages",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_competitions_pages,
        description="pages <competition> is shorthand for pages list <competition>.",
        parents=[shared_competition_pages_list],
    )
    subparsers_competitions_pages = parser_competitions_pages.add_subparsers(
        title="commands",
        dest="command",
        action=_DefaultListSubParsersAction,
        metavar="{" + ",".join(Help.entity_pages_choices) + "}",
    )

    # Default action when no subcommand is given: list. `competition` is defined
    # as a positional on the `list` subparser; set it here so it is present when
    # `pages` or `pages -c <comp>` is used without an explicit subcommand.
    parser_competitions_pages.set_defaults(func=api.competition_list_pages_cli, competition=None)

    # Competitions pages list (explicit)
    parser_competitions_pages_list = subparsers_competitions_pages.add_parser(
        "list",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_competitions_pages,
        parents=[shared_competition_pages_list],
    )
    parser_competitions_pages_list.add_argument("competition", nargs="?", default=None, help=Help.param_competition)
    parser_competitions_pages_list.set_defaults(func=api.competition_list_pages_cli)

    # Competitions pages create
    parser_competitions_pages_create = subparsers_competitions_pages.add_parser(
        "create",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_competitions_pages_create,
    )
    parser_competitions_pages_create_optional = parser_competitions_pages_create._action_groups.pop()
    parser_competitions_pages_create_optional.add_argument(
        "competition", nargs="?", default=None, help=Help.param_competition
    )
    parser_competitions_pages_create_optional.add_argument(
        "-c", "--competition", dest="competition_opt", required=False, help=argparse.SUPPRESS
    )
    parser_competitions_pages_create_optional.add_argument(
        "--page-name",
        dest="page_name",
        required=True,
        help='Page name (e.g. "description", "rules", "evaluation").',
    )
    parser_competitions_pages_create_optional.add_argument(
        "-f", "--file", dest="file_path", required=True, help="Path to a file containing the page body."
    )
    parser_competitions_pages_create_optional.add_argument(
        "--mime-type",
        dest="mime_type",
        required=False,
        help='MIME type of the content (defaults to "text/html" server-side).',
    )
    parser_competitions_pages_create_optional.add_argument(
        "--post-title",
        dest="post_title",
        required=False,
        help="Title displayed above the page content (defaults to the page name).",
    )
    parser_competitions_pages_create_optional.add_argument(
        "--publish",
        dest="publish",
        action="store_true",
        help="Publish the page immediately (default: staged as unpublished).",
    )
    parser_competitions_pages_create_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_pages_create._action_groups.append(parser_competitions_pages_create_optional)
    parser_competitions_pages_create.set_defaults(func=api.competition_create_page_cli)

    # Competitions pages update
    parser_competitions_pages_update = subparsers_competitions_pages.add_parser(
        "update",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_competitions_pages_update,
    )
    parser_competitions_pages_update_optional = parser_competitions_pages_update._action_groups.pop()
    parser_competitions_pages_update_optional.add_argument(
        "competition", nargs="?", default=None, help=Help.param_competition
    )
    parser_competitions_pages_update_optional.add_argument(
        "-c", "--competition", dest="competition_opt", required=False, help=argparse.SUPPRESS
    )
    parser_competitions_pages_update_optional.add_argument(
        "--page-name",
        dest="page_name",
        required=True,
        help="Current page name (identifier).",
    )
    parser_competitions_pages_update_optional.add_argument(
        "-f", "--file", dest="file_path", required=False, help="Path to a file with the new page body."
    )
    parser_competitions_pages_update_optional.add_argument(
        "--new-name",
        dest="new_name",
        required=False,
        help="Rename the page to this value.",
    )
    parser_competitions_pages_update_optional.add_argument(
        "--mime-type",
        dest="mime_type",
        required=False,
        help='New MIME type of the content (e.g. "text/markdown").',
    )
    parser_competitions_pages_update_optional.add_argument(
        "--post-title",
        dest="post_title",
        required=False,
        help="New title shown above the page content.",
    )
    publish_group = parser_competitions_pages_update_optional.add_mutually_exclusive_group()
    publish_group.add_argument(
        "--publish",
        dest="publish",
        action="store_true",
        help="Publish the page.",
    )
    publish_group.add_argument(
        "--unpublish",
        dest="unpublish",
        action="store_true",
        help="Unpublish the page (stage it).",
    )
    parser_competitions_pages_update_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_pages_update._action_groups.append(parser_competitions_pages_update_optional)
    parser_competitions_pages_update.set_defaults(func=api.competition_update_page_cli)

    # Competitions pages delete
    parser_competitions_pages_delete = subparsers_competitions_pages.add_parser(
        "delete",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_competitions_pages_delete,
    )
    parser_competitions_pages_delete_optional = parser_competitions_pages_delete._action_groups.pop()
    parser_competitions_pages_delete_optional.add_argument(
        "competition", nargs="?", default=None, help=Help.param_competition
    )
    parser_competitions_pages_delete_optional.add_argument(
        "-c", "--competition", dest="competition_opt", required=False, help=argparse.SUPPRESS
    )
    parser_competitions_pages_delete_optional.add_argument(
        "--page-name",
        dest="page_name",
        required=True,
        help="Name of the page to delete.",
    )
    parser_competitions_pages_delete_optional.add_argument(
        "-y",
        "--yes",
        dest="no_confirm",
        action="store_true",
        help="Skip the confirmation prompt.",
    )
    parser_competitions_pages_delete_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_pages_delete._action_groups.append(parser_competitions_pages_delete_optional)
    parser_competitions_pages_delete.set_defaults(func=api.competition_delete_page_cli)

    # Competitions hosts (list hosts for a competition)
    parser_competitions_hosts = subparsers_competitions.add_parser(
        "hosts",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_competitions_hosts,
    )
    parser_competitions_hosts_optional = parser_competitions_hosts._action_groups.pop()
    parser_competitions_hosts_optional.add_argument("competition", nargs="?", default=None, help=Help.param_competition)
    parser_competitions_hosts_optional.add_argument(
        "-c", "--competition", dest="competition_opt", required=False, help=argparse.SUPPRESS
    )
    _add_output_format_args(parser_competitions_hosts_optional)
    parser_competitions_hosts_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_hosts._action_groups.append(parser_competitions_hosts_optional)
    parser_competitions_hosts.set_defaults(func=api.competition_list_hosts_cli)

    # Competitions host-add (grant host access to a user)
    # Flat rather than a `hosts add` subcommand: argparse can't disambiguate the
    # `hosts` parent positional from a subcommand token, which would break the
    # existing `kaggle competitions hosts <competition>` form.
    parser_competitions_host_add = subparsers_competitions.add_parser(
        "host-add",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_competitions_host_add,
    )
    parser_competitions_host_add_optional = parser_competitions_host_add._action_groups.pop()
    parser_competitions_host_add_optional.add_argument(
        "competition", nargs="?", default=None, help=Help.param_competition
    )
    parser_competitions_host_add_optional.add_argument(
        "-c", "--competition", dest="competition_opt", required=False, help=argparse.SUPPRESS
    )
    parser_competitions_host_add_optional.add_argument(
        "-u", "--user", dest="user_name", required=True, help=Help.param_competitions_host_add_user
    )
    parser_competitions_host_add_optional.add_argument(
        "-y", "--yes", dest="no_confirm", action="store_true", help=Help.param_yes
    )
    parser_competitions_host_add_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_host_add._action_groups.append(parser_competitions_host_add_optional)
    parser_competitions_host_add.set_defaults(func=api.competition_add_host_cli)

    # Competitions data (group: update)
    parser_competitions_data = subparsers_competitions.add_parser(
        "data",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_competitions_data,
    )
    subparsers_competitions_data = parser_competitions_data.add_subparsers(title="commands", dest="command")
    subparsers_competitions_data.required = True
    subparsers_competitions_data.choices = Help.entity_data_choices

    # Competitions data update
    parser_competitions_data_update = subparsers_competitions_data.add_parser(
        "update",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_competitions_data_update,
    )
    parser_competitions_data_update_optional = parser_competitions_data_update._action_groups.pop()
    parser_competitions_data_update_optional.add_argument(
        "competition", nargs="?", default=None, help=Help.param_competition
    )
    parser_competitions_data_update_optional.add_argument(
        "-c", "--competition", dest="competition_opt", required=False, help=argparse.SUPPRESS
    )
    parser_competitions_data_update_optional.add_argument(
        "-p",
        "--path",
        dest="path",
        required=True,
        help=(
            "Path to upload. May be either a directory (walked recursively — "
            "sub-directory paths are preserved in each file's name) or a "
            "single archive file (e.g. a pre-packed .zip / .tar), which is "
            "uploaded as-is."
        ),
    )
    parser_competitions_data_update_optional.add_argument(
        "-m",
        "--message",
        dest="version_notes",
        required=True,
        help='Notes describing this version (e.g. "Added test set").',
    )
    parser_competitions_data_update_optional.add_argument(
        "--rerun",
        dest="rerun",
        action="store_true",
        help="Update the RERUN databundle (private host-only data used during rerun scoring).",
    )
    parser_competitions_data_update_optional.add_argument(
        "--include-hidden",
        dest="include_hidden",
        action="store_true",
        help="Include hidden files and directories (names starting with '.'). Skipped by default.",
    )
    parser_competitions_data_update_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_data_update_optional.add_argument(
        "--ignore-patterns",
        dest="ignore_patterns",
        action="append",
        required=False,
        help="Patterns to ignore when uploading files/dirs",
    )
    parser_competitions_data_update._action_groups.append(parser_competitions_data_update_optional)
    parser_competitions_data_update.set_defaults(func=api.competition_data_update_cli)

    # Competitions settings (group: get)
    parser_competitions_settings = subparsers_competitions.add_parser(
        "settings",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_competitions_settings,
    )
    subparsers_competitions_settings = parser_competitions_settings.add_subparsers(title="commands", dest="command")
    subparsers_competitions_settings.required = True
    subparsers_competitions_settings.choices = Help.entity_settings_choices

    # Competitions settings get
    parser_competitions_settings_get = subparsers_competitions_settings.add_parser(
        "get",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_competitions_settings_get,
    )
    parser_competitions_settings_get_optional = parser_competitions_settings_get._action_groups.pop()
    parser_competitions_settings_get_optional.add_argument(
        "competition", nargs="?", default=None, help=Help.param_competition
    )
    parser_competitions_settings_get_optional.add_argument(
        "-c", "--competition", dest="competition_opt", required=False, help=argparse.SUPPRESS
    )
    parser_competitions_settings_get_optional.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit settings as JSON instead of the grouped text view.",
    )
    parser_competitions_settings_get_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_settings_get._action_groups.append(parser_competitions_settings_get_optional)
    parser_competitions_settings_get.set_defaults(func=api.competition_get_settings_cli)

    # Competitions settings update
    parser_competitions_settings_update = subparsers_competitions_settings.add_parser(
        "update",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_competitions_settings_update,
    )
    parser_competitions_settings_update_optional = parser_competitions_settings_update._action_groups.pop()
    parser_competitions_settings_update_optional.add_argument(
        "competition", nargs="?", default=None, help=Help.param_competition
    )
    parser_competitions_settings_update_optional.add_argument(
        "-c", "--competition", dest="competition_opt", required=False, help=argparse.SUPPRESS
    )
    parser_competitions_settings_update_optional.add_argument(
        "-f",
        "--from-file",
        dest="file_path",
        required=True,
        help=(
            "Path to a JSON or YAML file with the fields to update (extension "
            "picks the parser: .yaml/.yml → YAML, anything else → JSON). "
            "Only fields present in the file are sent."
        ),
    )
    parser_competitions_settings_update_optional.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="After updating, print the returned settings as JSON instead of the grouped text view.",
    )
    parser_competitions_settings_update_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_settings_update._action_groups.append(parser_competitions_settings_update_optional)
    parser_competitions_settings_update.set_defaults(func=api.competition_update_settings_cli)

    # Competitions solution (group: create, status)
    parser_competitions_solution = subparsers_competitions.add_parser(
        "solution",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_competitions_solution,
    )
    subparsers_competitions_solution = parser_competitions_solution.add_subparsers(title="commands", dest="command")
    subparsers_competitions_solution.required = True
    subparsers_competitions_solution.choices = Help.entity_solution_choices

    # Competitions solution create
    parser_competitions_solution_create = subparsers_competitions_solution.add_parser(
        "create",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_competitions_solution_create,
    )
    parser_competitions_solution_create_optional = parser_competitions_solution_create._action_groups.pop()
    parser_competitions_solution_create_optional.add_argument(
        "competition", nargs="?", default=None, help=Help.param_competition
    )
    parser_competitions_solution_create_optional.add_argument(
        "-c", "--competition", dest="competition_opt", required=False, help=argparse.SUPPRESS
    )
    parser_competitions_solution_create_optional.add_argument(
        "-p",
        "--path",
        dest="path",
        required=True,
        help="Path to the private solution CSV. Must be a single file in the same shape as a submission.",
    )
    parser_competitions_solution_create_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_solution_create._action_groups.append(parser_competitions_solution_create_optional)
    parser_competitions_solution_create.set_defaults(func=api.competition_create_solution_cli)

    # Competitions solution status
    parser_competitions_solution_status = subparsers_competitions_solution.add_parser(
        "status",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_competitions_solution_status,
    )
    parser_competitions_solution_status_optional = parser_competitions_solution_status._action_groups.pop()
    parser_competitions_solution_status_optional.add_argument(
        "competition", nargs="?", default=None, help=Help.param_competition
    )
    parser_competitions_solution_status_optional.add_argument(
        "-c", "--competition", dest="competition_opt", required=False, help=argparse.SUPPRESS
    )
    parser_competitions_solution_status_optional.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit the status as JSON instead of the human-readable view.",
    )
    parser_competitions_solution_status_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_solution_status._action_groups.append(parser_competitions_solution_status_optional)
    parser_competitions_solution_status.set_defaults(func=api.competition_get_solution_status_cli)

    # Competitions launch (publish now, or schedule for a future UTC time)
    parser_competitions_launch = subparsers_competitions.add_parser(
        "launch", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_competitions_launch
    )
    parser_competitions_launch_optional = parser_competitions_launch._action_groups.pop()
    parser_competitions_launch_optional.add_argument(
        "competition", nargs="?", default=None, help=Help.param_competition
    )
    parser_competitions_launch_optional.add_argument(
        "-c", "--competition", dest="competition_opt", required=False, help=argparse.SUPPRESS
    )
    parser_competitions_launch_optional.add_argument(
        "--at",
        dest="at",
        required=False,
        help='Schedule launch at this UTC ISO-8601 time (e.g. "2027-01-01T00:00:00Z"). Omit to launch now.',
    )
    parser_competitions_launch_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_launch._action_groups.append(parser_competitions_launch_optional)
    parser_competitions_launch.set_defaults(func=api.competition_launch_cli)

    # Competitions init (write competition-metadata.json template)
    parser_competitions_init = subparsers_competitions.add_parser(
        "init", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_competitions_init
    )
    parser_competitions_init_optional = parser_competitions_init._action_groups.pop()
    parser_competitions_init_optional.add_argument(
        "folder",
        nargs="?",
        default=None,
        help="Folder to write competition-metadata.json into (default: current directory).",
    )
    parser_competitions_init._action_groups.append(parser_competitions_init_optional)
    parser_competitions_init.set_defaults(func=api.competition_initialize_cli)

    # Competitions create (read competition-metadata.json and create competition)
    parser_competitions_create = subparsers_competitions.add_parser(
        "create", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_competitions_create
    )
    parser_competitions_create_optional = parser_competitions_create._action_groups.pop()
    parser_competitions_create_optional.add_argument(
        "-p",
        "--path",
        dest="folder",
        required=False,
        help="Folder containing competition-metadata.json (default: current directory).",
    )
    parser_competitions_create._action_groups.append(parser_competitions_create_optional)
    parser_competitions_create.set_defaults(func=api.competition_create_new_cli)

    shared_topics = _get_shared_topics_parser()
    shared_competition_topics = _get_shared_competition_topics_parser()

    # Competitions list discussion topics (with 'show' and 'list' subcommands)
    parser_competitions_topics = subparsers_competitions.add_parser(
        "topics",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_competitions_topics,
        parents=[shared_competition_topics],
    )
    subparsers_competitions_topics = parser_competitions_topics.add_subparsers(title="commands", dest="command")
    subparsers_competitions_topics.choices = Help.entity_topics_choices

    # Default action: list topics (when no subcommand given)
    parser_competitions_topics.set_defaults(func=api.competition_list_topics_cli)

    # Competitions topics list (explicit)
    parser_competitions_topics_list = subparsers_competitions_topics.add_parser(
        "list",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_competitions_topics,
        parents=[shared_competition_topics],
    )
    parser_competitions_topics_list_optional = parser_competitions_topics_list._action_groups.pop()
    parser_competitions_topics_list_optional.add_argument(
        "competition", nargs="?", default=None, help=Help.param_competition
    )
    parser_competitions_topics_list_optional.add_argument(
        "-c", "--competition", dest="competition_opt", required=False, help=argparse.SUPPRESS
    )
    parser_competitions_topics_list_optional.add_argument(
        "-s",
        "--sort-by",
        dest="sort_by",
        required=False,
        help="Sort order. One of: " + ", ".join(KaggleApi.valid_forum_topic_sort_by),
    )
    parser_competitions_topics_list._action_groups.append(parser_competitions_topics_list_optional)
    parser_competitions_topics_list.set_defaults(func=api.competition_list_topics_cli)

    # Competitions topics show
    parser_competitions_topics_show = subparsers_competitions_topics.add_parser(
        "show",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_entity_topics_show,
        parents=[shared_topics],
    )
    parser_competitions_topics_show_optional = parser_competitions_topics_show._action_groups.pop()
    parser_competitions_topics_show_optional.add_argument("topic_ref", help=Help.param_topic_ref)
    parser_competitions_topics_show_optional.add_argument(
        "topic_id_arg",
        nargs="?",
        default=None,
        type=int,
        help="Topic ID (when using two-arg form: <competition> <topic-id>)",
    )
    parser_competitions_topics_show._action_groups.append(parser_competitions_topics_show_optional)
    parser_competitions_topics_show.set_defaults(func=api.forums_topic_show_cli)

    # Competitions list messages within a topic (DEPRECATED — hidden alias)
    parser_competitions_topic_messages = subparsers_competitions.add_parser(
        "topic-messages",
        formatter_class=argparse.RawTextHelpFormatter,
        help=argparse.SUPPRESS,
    )
    parser_competitions_topic_messages_optional = parser_competitions_topic_messages._action_groups.pop()
    parser_competitions_topic_messages_optional.add_argument(
        "competition", nargs="?", default=None, help=Help.param_competition
    )
    parser_competitions_topic_messages_optional.add_argument(
        "topic_id", nargs="?", default=None, type=int, help="The discussion topic id"
    )
    parser_competitions_topic_messages_optional.add_argument(
        "-c", "--competition", dest="competition_opt", required=False, help=argparse.SUPPRESS
    )
    parser_competitions_topic_messages_optional.add_argument(
        "-s",
        "--sort-by",
        dest="sort_by",
        required=False,
        help="Sort order. One of: " + ", ".join(KaggleApi.valid_comment_sort_by),
    )
    parser_competitions_topic_messages_optional.add_argument(
        "-n",
        "--page-size",
        dest="page_size",
        type=int,
        required=False,
        help="Max top-level messages to return; -1 for all",
    )
    _add_output_format_args(parser_competitions_topic_messages_optional)
    parser_competitions_topic_messages_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_competitions_topic_messages._action_groups.append(parser_competitions_topic_messages_optional)
    parser_competitions_topic_messages.set_defaults(func=api.competition_list_topic_messages_cli)


def parse_datasets(subparsers) -> None:
    parser_datasets = subparsers.add_parser(
        "datasets", formatter_class=argparse.RawTextHelpFormatter, help=Help.group_datasets, aliases=["d"]
    )
    subparsers_datasets = parser_datasets.add_subparsers(title="commands", dest="command")
    subparsers_datasets.required = True
    subparsers_datasets.choices = Help.datasets_choices

    # Datasets delete
    parser_datasets_delete = subparsers_datasets.add_parser(
        "delete", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_datasets_delete
    )
    parser_datasets_delete_optional = parser_datasets_delete._action_groups.pop()
    parser_datasets_delete_optional.add_argument("dataset", help=Help.param_dataset)
    parser_datasets_delete_optional.add_argument(
        "-y", "--yes", dest="no_confirm", action="store_true", help=Help.param_yes
    )
    parser_datasets_delete._action_groups.append(parser_datasets_delete_optional)
    parser_datasets_delete.set_defaults(func=api.dataset_delete_cli)

    # Datasets list
    parser_datasets_list = subparsers_datasets.add_parser(
        "list", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_datasets_list
    )
    parser_datasets_list_optional = parser_datasets_list._action_groups.pop()
    parser_datasets_list.add_argument("--sort-by", dest="sort_by", required=False, help=Help.param_dataset_sort_by)
    parser_datasets_list.add_argument("--size", dest="size", type=int, required=False, help=Help.param_dataset_size)
    parser_datasets_list.add_argument(
        "--file-type", dest="file_type", required=False, help=Help.param_dataset_file_type
    )
    parser_datasets_list.add_argument("--license", dest="license_name", required=False, help=Help.param_dataset_license)
    parser_datasets_list.add_argument("--tags", dest="tag_ids", required=False, help=Help.param_dataset_tags)
    parser_datasets_list.add_argument("-s", "--search", dest="search", required=False, help=Help.param_search)
    parser_datasets_list.add_argument("-m", "--mine", dest="mine", action="store_true", help=Help.param_mine)
    parser_datasets_list.add_argument("--user", dest="user", required=False, help=Help.param_dataset_user)
    parser_datasets_list.add_argument(
        "--page-size", dest="page_size", required=False, type=int, help=Help.param_page_size
    )
    parser_datasets_list.add_argument("--page-token", dest="page_token", required=False, help=Help.param_page_token)
    parser_datasets_list.add_argument(
        "-p", "--page", dest="page", default=None, type=int, required=False, help=Help.param_page
    )
    _add_output_format_args(parser_datasets_list)
    parser_datasets_list.add_argument(
        "--max-size", dest="max_size", required=False, type=int, help=Help.param_dataset_maxsize
    )
    parser_datasets_list.add_argument(
        "--min-size", dest="min_size", required=False, type=int, help=Help.param_dataset_minsize
    )
    parser_datasets_list._action_groups.append(parser_datasets_list_optional)
    parser_datasets_list.set_defaults(func=api.dataset_list_cli)

    # Datasets file list
    parser_datasets_files = subparsers_datasets.add_parser(
        "files", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_datasets_files
    )
    parser_datasets_files_optional = parser_datasets_files._action_groups.pop()
    parser_datasets_files_optional.add_argument(
        "dataset", nargs="?", default=None, help=Help.param_dataset_with_version
    )
    parser_datasets_files_optional.add_argument(
        "-d", "--dataset", dest="dataset_opt", required=False, help=argparse.SUPPRESS
    )
    _add_output_format_args(parser_datasets_files_optional)
    parser_datasets_files_optional.add_argument(
        "--page-token", dest="page_token", required=False, help=Help.param_page_token
    )
    parser_datasets_files_optional.add_argument(
        "--page-size", dest="page_size", required=False, default=20, type=int, help=Help.param_page_size
    )
    parser_datasets_files._action_groups.append(parser_datasets_files_optional)
    parser_datasets_files.set_defaults(func=api.dataset_list_files_cli)

    # Datasets download
    parser_datasets_download = subparsers_datasets.add_parser(
        "download", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_datasets_download
    )
    parser_datasets_download_optional = parser_datasets_download._action_groups.pop()
    parser_datasets_download_optional.add_argument(
        "dataset", nargs="?", default=None, help=Help.param_dataset_with_version
    )
    parser_datasets_download_optional.add_argument(
        "-d", "--dataset", dest="dataset_opt", required=False, help=argparse.SUPPRESS
    )
    parser_datasets_download_optional.add_argument(
        "-f", "--file", dest="file_name", required=False, help=Help.param_dataset_file
    )
    parser_datasets_download_optional.add_argument(
        "-p", "--path", dest="path", required=False, help=Help.param_downfolder
    )
    parser_datasets_download_optional.add_argument(
        "-w", "--wp", dest="path", action="store_const", const=".", required=False, help=Help.param_wp
    )
    parser_datasets_download_optional.add_argument("--unzip", dest="unzip", action="store_true", help=Help.param_unzip)
    parser_datasets_download_optional.add_argument(
        "-o", "--force", dest="force", action="store_true", help=Help.param_force
    )
    parser_datasets_download_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_datasets_download._action_groups.append(parser_datasets_download_optional)
    parser_datasets_download.set_defaults(func=api.dataset_download_cli)

    # Datasets create
    parser_datasets_create = subparsers_datasets.add_parser(
        "create", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_datasets_new
    )
    parser_datasets_create_optional = parser_datasets_create._action_groups.pop()
    parser_datasets_create_optional.add_argument(
        "-p", "--path", dest="folder", required=False, help=Help.param_dataset_upfile
    )
    parser_datasets_create_optional.add_argument(
        "-u", "--public", dest="public", action="store_true", help=Help.param_public
    )
    parser_datasets_create_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_datasets_create_optional.add_argument(
        "-t", "--keep-tabular", dest="convert_to_csv", action="store_false", help=Help.param_keep_tabular
    )
    parser_datasets_create_optional.add_argument(
        "-r", "--dir-mode", dest="dir_mode", choices=["skip", "zip", "tar"], default="skip", help=Help.param_dir_mode
    )
    parser_datasets_create_optional.add_argument(
        "--ignore-patterns",
        dest="ignore_patterns",
        action="append",
        required=False,
        help="Patterns to ignore when uploading files/dirs",
    )
    parser_datasets_create._action_groups.append(parser_datasets_create_optional)
    parser_datasets_create.set_defaults(func=api.dataset_create_new_cli)

    # Datasets update
    parser_datasets_version = subparsers_datasets.add_parser(
        "version", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_datasets_new_version
    )
    parser_datasets_version_optional = parser_datasets_version._action_groups.pop()
    parser_datasets_version_required = parser_datasets_version.add_argument_group("required arguments")
    parser_datasets_version_required.add_argument(
        "-m", "--message", dest="version_notes", required=True, help=Help.param_dataset_version_notes
    )
    parser_datasets_version_optional.add_argument(
        "-p", "--path", dest="folder", required=False, help=Help.param_dataset_upfile
    )
    parser_datasets_version_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_datasets_version_optional.add_argument(
        "-t", "--keep-tabular", dest="convert_to_csv", action="store_false", help=Help.param_keep_tabular
    )
    parser_datasets_version_optional.add_argument(
        "-r", "--dir-mode", dest="dir_mode", choices=["skip", "zip", "tar"], default="skip", help=Help.param_dir_mode
    )
    parser_datasets_version_optional.add_argument(
        "-d",
        "--delete-old-versions",
        dest="delete_old_versions",
        action="store_true",
        help=Help.param_delete_old_version,
    )
    parser_datasets_version_optional.add_argument(
        "--ignore-patterns",
        dest="ignore_patterns",
        action="append",
        required=False,
        help="Patterns to ignore when uploading files/dirs",
    )
    parser_datasets_version._action_groups.append(parser_datasets_version_optional)
    parser_datasets_version.set_defaults(func=api.dataset_create_version_cli)

    # Datasets init
    parser_datasets_init = subparsers_datasets.add_parser(
        "init", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_datasets_init
    )
    parser_datasets_init_optional = parser_datasets_init._action_groups.pop()
    parser_datasets_init_optional.add_argument(
        "-p", "--path", dest="folder", required=False, help=Help.param_dataset_upfile
    )
    parser_datasets_init._action_groups.append(parser_datasets_init_optional)
    parser_datasets_init.set_defaults(func=api.dataset_initialize_cli)

    # Datasets metadata
    parser_datasets_metadata = subparsers_datasets.add_parser(
        "metadata", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_datasets_metadata
    )
    parser_datasets_metadata_optional = parser_datasets_metadata._action_groups.pop()
    parser_datasets_metadata_optional.add_argument("dataset", nargs="?", default=None, help=Help.param_dataset)
    parser_datasets_metadata_optional.add_argument(
        "-d", "--dataset", dest="dataset_opt", required=False, help=argparse.SUPPRESS
    )
    parser_datasets_metadata_optional.add_argument(
        "--update", dest="update", action="store_true", help=Help.param_dataset_metadata_update
    )
    parser_datasets_metadata_optional.add_argument("-p", "--path", dest="path", help=Help.param_dataset_metadata_dir)
    parser_datasets_metadata._action_groups.append(parser_datasets_metadata_optional)
    parser_datasets_metadata.set_defaults(func=api.dataset_metadata_cli)

    # Datasets status
    parser_datasets_status = subparsers_datasets.add_parser(
        "status", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_datasets_status
    )
    parser_datasets_status_optional = parser_datasets_status._action_groups.pop()
    parser_datasets_status_optional.add_argument("dataset", nargs="?", default=None, help=Help.param_dataset)
    parser_datasets_status_optional.add_argument(
        "-d", "--dataset", dest="dataset_opt", required=False, help=argparse.SUPPRESS
    )
    parser_datasets_status_optional.add_argument(
        "--format",
        dest="format",
        required=False,
        default=None,
        help=Help.param_dataset_status_format,
    )
    parser_datasets_status._action_groups.append(parser_datasets_status_optional)
    parser_datasets_status.set_defaults(func=api.dataset_status_cli)

    shared_topics = _get_shared_topics_parser()

    # Datasets discussion topics
    parser_datasets_topics = subparsers_datasets.add_parser(
        "topics",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_datasets_topics,
        parents=[shared_topics],
    )
    subparsers_datasets_topics = parser_datasets_topics.add_subparsers(title="commands", dest="command")
    subparsers_datasets_topics.choices = Help.entity_topics_choices

    # Default action: list topics (when no subcommand given)
    parser_datasets_topics.set_defaults(func=api.dataset_list_topics_cli)

    # Datasets topics list (explicit)
    parser_datasets_topics_list = subparsers_datasets_topics.add_parser(
        "list",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_datasets_topics,
        parents=[shared_topics],
    )
    parser_datasets_topics_list_optional = parser_datasets_topics_list._action_groups.pop()
    parser_datasets_topics_list_optional.add_argument(
        "entity_ref", metavar="dataset", nargs="?", default=None, help=Help.param_dataset
    )
    parser_datasets_topics_list_optional.add_argument(
        "--sort-by",
        dest="sort_by",
        required=False,
        help="Sort order. One of: " + ", ".join(KaggleApi.valid_forum_topic_sort_by),
    )
    parser_datasets_topics_list_optional.add_argument(
        "-s", "--search", dest="search", required=False, help=Help.param_search
    )
    parser_datasets_topics_list._action_groups.append(parser_datasets_topics_list_optional)
    parser_datasets_topics_list.set_defaults(func=api.dataset_list_topics_cli)

    # Datasets topics show
    parser_datasets_topics_show = subparsers_datasets_topics.add_parser(
        "show",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_entity_topics_show,
        parents=[shared_topics],
    )
    parser_datasets_topics_show_optional = parser_datasets_topics_show._action_groups.pop()
    parser_datasets_topics_show_optional.add_argument("topic_ref", help=Help.param_topic_ref)
    parser_datasets_topics_show_optional.add_argument(
        "topic_id_arg",
        nargs="?",
        default=None,
        type=int,
        help="Topic ID (when using two-arg form: <dataset> <topic-id>)",
    )
    parser_datasets_topics_show._action_groups.append(parser_datasets_topics_show_optional)
    parser_datasets_topics_show.set_defaults(func=api.forums_topic_show_cli)


def parse_kernels(subparsers) -> None:
    parser_kernels = subparsers.add_parser(
        "kernels", formatter_class=argparse.RawTextHelpFormatter, help=Help.group_kernels, aliases=["k"]
    )
    subparsers_kernels = parser_kernels.add_subparsers(title="commands", dest="command")
    subparsers_kernels.required = True
    subparsers_kernels.choices = Help.kernels_choices

    # Kernels list/search
    parser_kernels_list = subparsers_kernels.add_parser(
        "list", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_kernels_list
    )
    parser_kernels_list_optional = parser_kernels_list._action_groups.pop()
    parser_kernels_list_optional.add_argument("-m", "--mine", dest="mine", action="store_true", help=Help.param_mine)
    parser_kernels_list_optional.add_argument(
        "--page-token", dest="page_token", required=False, help=Help.param_page_token
    )
    parser_kernels_list_optional.add_argument(
        "--page-size", dest="page_size", default=20, type=int, help=Help.param_page_size
    )
    parser_kernels_list_optional.add_argument("-p", "--page", dest="page", default=None, type=int, help=Help.param_page)
    parser_kernels_list_optional.add_argument("-s", "--search", dest="search", help=Help.param_search)
    _add_output_format_args(parser_kernels_list_optional)
    parser_kernels_list_optional.add_argument("--parent", dest="parent", required=False, help=Help.param_kernel_parent)
    parser_kernels_list_optional.add_argument(
        "--competition", dest="competition", required=False, help=Help.param_kernel_competition
    )
    parser_kernels_list_optional.add_argument(
        "--dataset", dest="dataset", required=False, help=Help.param_kernel_dataset
    )
    parser_kernels_list_optional.add_argument("--user", dest="user", required=False, help=Help.param_kernel_user)
    parser_kernels_list_optional.add_argument(
        "--language", dest="language", required=False, help=Help.param_kernel_language
    )
    parser_kernels_list_optional.add_argument(
        "--kernel-type", dest="kernel_type", required=False, help=Help.param_kernel_type
    )
    parser_kernels_list_optional.add_argument(
        "--output-type", dest="output_type", required=False, help=Help.param_kernel_output_type
    )
    parser_kernels_list_optional.add_argument(
        "--sort-by", dest="sort_by", required=False, help=Help.param_kernel_sort_by
    )
    parser_kernels_list._action_groups.append(parser_kernels_list_optional)
    parser_kernels_list.set_defaults(func=api.kernels_list_cli)

    # Kernels file list
    parser_kernels_files = subparsers_kernels.add_parser(
        "files", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_kernels_files
    )
    parser_kernels_files_optional = parser_kernels_files._action_groups.pop()
    parser_kernels_files_optional.add_argument("kernel", nargs="?", default=None, help=Help.param_kernel)
    parser_kernels_files_optional.add_argument(
        "-k", "--kernel", dest="kernel_opt", required=False, help=argparse.SUPPRESS
    )
    _add_output_format_args(parser_kernels_files_optional)
    parser_kernels_files_optional.add_argument("--page-token", dest="page_token", help=Help.param_page_token)
    parser_kernels_files_optional.add_argument(
        "--page-size", dest="page_size", default=20, type=int, help=Help.param_page_size
    )
    parser_kernels_files._action_groups.append(parser_kernels_files_optional)
    parser_kernels_files.set_defaults(func=api.kernels_list_files_cli)

    # Kernels init
    parser_kernels_init = subparsers_kernels.add_parser(
        "init", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_kernels_init
    )
    parser_kernels_init_optional = parser_kernels_init._action_groups.pop()
    parser_kernels_init_optional.add_argument(
        "-p", "--path", dest="folder", required=False, help=Help.param_kernel_upfile
    )
    parser_kernels_init._action_groups.append(parser_kernels_init_optional)
    parser_kernels_init.set_defaults(func=api.kernels_initialize_cli)

    # Kernels push
    parser_kernels_push = subparsers_kernels.add_parser(
        "push", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_kernels_push, aliases=["update"]
    )
    parser_kernels_push_optional = parser_kernels_push._action_groups.pop()
    parser_kernels_push_optional.add_argument(
        "-p", "--path", dest="folder", required=False, help=Help.param_kernel_upfile
    )
    parser_kernels_push_optional.add_argument(
        "-t", "--timeout", type=int, dest="timeout", help=Help.param_kernel_timeout
    )
    parser_kernels_push_optional.add_argument("--accelerator", dest="acc", help=Help.param_kernel_acc)
    parser_kernels_push_optional.add_argument(
        "--no-run", dest="no_run", action="store_true", help=Help.param_kernel_no_run
    )
    parser_kernels_push._action_groups.append(parser_kernels_push_optional)
    parser_kernels_push.set_defaults(func=api.kernels_push_cli)

    # Kernels pull
    parser_kernels_pull = subparsers_kernels.add_parser(
        "pull",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_kernels_pull,
        aliases=["get"],
    )
    parser_kernels_pull_optional = parser_kernels_pull._action_groups.pop()
    parser_kernels_pull_optional.add_argument("kernel", nargs="?", default=None, help=Help.param_kernel)
    parser_kernels_pull_optional.add_argument(
        "-k", "--kernel", dest="kernel_opt", required=False, help=argparse.SUPPRESS
    )
    parser_kernels_pull_optional.add_argument("-p", "--path", dest="path", required=False, help=Help.param_downfolder)
    parser_kernels_pull_optional.add_argument(
        "-w", "--wp", dest="path", action="store_const", const=".", required=False, help=Help.param_wp
    )
    parser_kernels_pull_optional.add_argument(
        "-m", "--metadata", dest="metadata", action="store_true", help=Help.param_kernel_pull_metadata
    )
    parser_kernels_pull._action_groups.append(parser_kernels_pull_optional)
    parser_kernels_pull.set_defaults(func=api.kernels_pull_cli)

    # Kernels output
    parser_kernels_output = subparsers_kernels.add_parser(
        "output", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_kernels_output
    )
    parser_kernels_output_optional = parser_kernels_output._action_groups.pop()
    parser_kernels_output_optional.add_argument("kernel", nargs="?", default=None, help=Help.param_kernel)
    parser_kernels_output_optional.add_argument(
        "-k", "--kernel", dest="kernel_opt", required=False, help=argparse.SUPPRESS
    )
    parser_kernels_output_optional.add_argument("-p", "--path", dest="path", required=False, help=Help.param_downfolder)
    parser_kernels_output_optional.add_argument(
        "-w", "--wp", dest="path", action="store_const", const=".", required=False, help=Help.param_wp
    )
    parser_kernels_output_optional.add_argument(
        "-o", "--force", dest="force", action="store_true", required=False, help=Help.param_force
    )
    parser_kernels_output_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", required=False, help=Help.param_quiet
    )
    parser_kernels_output_optional.add_argument(
        "--file-pattern", dest="file_pattern", required=False, help=Help.param_kernel_output_file_pattern
    )
    parser_kernels_output_optional.add_argument(
        "--page-size", dest="page_size", default=20, type=int, required=False, help=Help.param_page_size
    )
    parser_kernels_output_optional.add_argument(
        "--page-token", dest="page_token", required=False, help=Help.param_page_token
    )
    parser_kernels_output._action_groups.append(parser_kernels_output_optional)
    parser_kernels_output.set_defaults(func=api.kernels_output_cli)

    # Kernels status
    parser_kernels_status = subparsers_kernels.add_parser(
        "status", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_kernels_status
    )
    parser_kernels_status_optional = parser_kernels_status._action_groups.pop()
    parser_kernels_status_optional.add_argument("kernel", nargs="?", default=None, help=Help.param_kernel)
    parser_kernels_status_optional.add_argument(
        "-k", "--kernel", dest="kernel_opt", required=False, help=argparse.SUPPRESS
    )
    parser_kernels_status._action_groups.append(parser_kernels_status_optional)
    parser_kernels_status.set_defaults(func=api.kernels_status_cli)

    # Kernels logs
    parser_kernels_logs = subparsers_kernels.add_parser(
        "logs", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_kernels_logs
    )
    parser_kernels_logs_optional = parser_kernels_logs._action_groups.pop()
    parser_kernels_logs_optional.add_argument("kernel", nargs="?", default=None, help=Help.param_kernel)
    parser_kernels_logs_optional.add_argument(
        "-k", "--kernel", dest="kernel_opt", required=False, help=argparse.SUPPRESS
    )
    parser_kernels_logs_optional.add_argument(
        "-f", "--follow", dest="follow", action="store_true", required=False, help=Help.param_kernel_logs_follow
    )
    parser_kernels_logs_optional.add_argument(
        "--interval", dest="interval", default=5, type=int, required=False, help=Help.param_kernel_logs_interval
    )
    parser_kernels_logs._action_groups.append(parser_kernels_logs_optional)
    parser_kernels_logs.set_defaults(func=api.kernels_logs_cli)

    # Kernels delete
    parser_kernels_delete = subparsers_kernels.add_parser(
        "delete", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_kernels_delete
    )
    parser_kernels_delete_optional = parser_kernels_delete._action_groups.pop()
    parser_kernels_delete_optional.add_argument("kernel", help=Help.param_kernel_name)
    parser_kernels_delete_optional.add_argument(
        "-y", "--yes", dest="no_confirm", action="store_true", help=Help.param_yes
    )
    parser_kernels_delete._action_groups.append(parser_kernels_delete_optional)
    parser_kernels_delete.set_defaults(func=api.kernels_delete_cli)

    shared_topics = _get_shared_topics_parser()

    # Kernels discussion topics
    parser_kernels_topics = subparsers_kernels.add_parser(
        "topics",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_kernels_topics,
        parents=[shared_topics],
    )
    subparsers_kernels_topics = parser_kernels_topics.add_subparsers(title="commands", dest="command")
    subparsers_kernels_topics.choices = Help.entity_topics_choices

    # Default action: list topics (when no subcommand given)
    parser_kernels_topics.set_defaults(func=api.kernel_list_topics_cli)

    # Kernels topics list (explicit)
    parser_kernels_topics_list = subparsers_kernels_topics.add_parser(
        "list",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_kernels_topics,
        parents=[shared_topics],
    )
    parser_kernels_topics_list_optional = parser_kernels_topics_list._action_groups.pop()
    parser_kernels_topics_list_optional.add_argument(
        "entity_ref", metavar="kernel", nargs="?", default=None, help=Help.param_kernel_name
    )
    parser_kernels_topics_list_optional.add_argument(
        "--sort-by",
        dest="sort_by",
        required=False,
        help="Sort order. One of: " + ", ".join(KaggleApi.valid_forum_topic_sort_by),
    )
    parser_kernels_topics_list_optional.add_argument(
        "-s", "--search", dest="search", required=False, help=Help.param_search
    )
    parser_kernels_topics_list._action_groups.append(parser_kernels_topics_list_optional)
    parser_kernels_topics_list.set_defaults(func=api.kernel_list_topics_cli)

    # Kernels topics show
    parser_kernels_topics_show = subparsers_kernels_topics.add_parser(
        "show",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_entity_topics_show,
        parents=[shared_topics],
    )
    parser_kernels_topics_show_optional = parser_kernels_topics_show._action_groups.pop()
    parser_kernels_topics_show_optional.add_argument("topic_ref", help=Help.param_topic_ref)
    parser_kernels_topics_show_optional.add_argument(
        "topic_id_arg",
        nargs="?",
        default=None,
        type=int,
        help="Topic ID (when using two-arg form: <kernel> <topic-id>)",
    )
    parser_kernels_topics_show._action_groups.append(parser_kernels_topics_show_optional)
    parser_kernels_topics_show.set_defaults(func=api.forums_topic_show_cli)


def parse_models(subparsers) -> None:
    parser_models = subparsers.add_parser(
        "models", formatter_class=argparse.RawTextHelpFormatter, help=Help.group_models, aliases=["m"]
    )

    subparsers_models = parser_models.add_subparsers(title="commands", dest="command")
    subparsers_models.required = True
    subparsers_models.choices = Help.models_choices

    # Models Instances.
    parse_model_instances(subparsers_models)

    # Models get
    parser_models_get = subparsers_models.add_parser(
        "get", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_models_get
    )
    parser_models_get_optional = parser_models_get._action_groups.pop()
    parser_models_get_optional.add_argument("model", help=Help.param_model)
    parser_models_get_optional.add_argument(
        "-p", "--path", dest="folder", required=False, help=Help.param_model_downfile
    )
    parser_models_get._action_groups.append(parser_models_get_optional)
    parser_models_get.set_defaults(func=api.model_get_cli)

    # Models list
    parser_models_list = subparsers_models.add_parser(
        "list", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_models_list
    )
    parser_models_list_optional = parser_models_list._action_groups.pop()
    parser_models_list.add_argument("--sort-by", dest="sort_by", required=False, help=Help.param_model_sort_by)
    parser_models_list.add_argument("-s", "--search", dest="search", required=False, help=Help.param_search)
    parser_models_list.add_argument("--owner", dest="owner", required=False, help=Help.param_model_owner)
    parser_models_list.add_argument("--page-size", dest="page_size", default=20, type=int, help=Help.param_page_size)
    parser_models_list.add_argument("--page-token", dest="page_token", required=False, help=Help.param_page_token)
    _add_output_format_args(parser_models_list)
    parser_models_list._action_groups.append(parser_models_list_optional)
    parser_models_list.set_defaults(func=api.model_list_cli)

    # Models init
    parser_models_init = subparsers_models.add_parser(
        "init", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_models_init
    )
    parser_models_init_optional = parser_models_init._action_groups.pop()
    parser_models_init_optional.add_argument(
        "-p", "--path", dest="folder", required=False, help=Help.param_model_upfile
    )
    parser_models_init._action_groups.append(parser_models_init_optional)
    parser_models_init.set_defaults(func=api.model_initialize_cli)

    # Models create
    parser_models_create = subparsers_models.add_parser(
        "create", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_models_new
    )
    parser_models_create_optional = parser_models_create._action_groups.pop()
    parser_models_create_optional.add_argument(
        "-p", "--path", dest="folder", required=False, help=Help.param_model_upfile
    )
    parser_models_create._action_groups.append(parser_models_create_optional)
    parser_models_create.set_defaults(func=api.model_create_new_cli)

    # Models delete
    parser_models_delete = subparsers_models.add_parser(
        "delete", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_models_delete
    )
    parser_models_delete_optional = parser_models_delete._action_groups.pop()
    parser_models_delete_optional.add_argument("model", help=Help.param_model)
    parser_models_delete_optional.add_argument(
        "-y", "--yes", dest="no_confirm", action="store_true", help=Help.param_yes
    )
    parser_models_delete._action_groups.append(parser_models_delete_optional)
    parser_models_delete.set_defaults(func=api.model_delete_cli)

    # Models update
    parser_models_update = subparsers_models.add_parser(
        "update", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_models_update
    )
    parser_models_update_optional = parser_models_update._action_groups.pop()
    parser_models_update_optional.add_argument(
        "-p", "--path", dest="folder", required=False, help=Help.param_model_upfile
    )
    parser_models_update._action_groups.append(parser_models_update_optional)
    parser_models_update.set_defaults(func=api.model_update_cli)

    shared_topics = _get_shared_topics_parser()

    # Models discussion topics
    parser_models_topics = subparsers_models.add_parser(
        "topics",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_models_topics,
        parents=[shared_topics],
    )
    subparsers_models_topics = parser_models_topics.add_subparsers(title="commands", dest="command")
    subparsers_models_topics.choices = Help.entity_topics_choices

    # Default action: list topics (when no subcommand given)
    parser_models_topics.set_defaults(func=api.model_list_topics_cli)

    # Models topics list (explicit)
    parser_models_topics_list = subparsers_models_topics.add_parser(
        "list",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_models_topics,
        parents=[shared_topics],
    )
    parser_models_topics_list_optional = parser_models_topics_list._action_groups.pop()
    parser_models_topics_list_optional.add_argument(
        "entity_ref", metavar="model", nargs="?", default=None, help=Help.param_model
    )
    parser_models_topics_list_optional.add_argument(
        "--sort-by",
        dest="sort_by",
        required=False,
        help="Sort order. One of: " + ", ".join(KaggleApi.valid_forum_topic_sort_by),
    )
    parser_models_topics_list_optional.add_argument(
        "-s", "--search", dest="search", required=False, help=Help.param_search
    )
    parser_models_topics_list._action_groups.append(parser_models_topics_list_optional)
    parser_models_topics_list.set_defaults(func=api.model_list_topics_cli)

    # Models topics show
    parser_models_topics_show = subparsers_models_topics.add_parser(
        "show",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_entity_topics_show,
        parents=[shared_topics],
    )
    parser_models_topics_show_optional = parser_models_topics_show._action_groups.pop()
    parser_models_topics_show_optional.add_argument("topic_ref", help=Help.param_topic_ref)
    parser_models_topics_show_optional.add_argument(
        "topic_id_arg",
        nargs="?",
        default=None,
        type=int,
        help="Topic ID (when using two-arg form: <model> <topic-id>)",
    )
    parser_models_topics_show._action_groups.append(parser_models_topics_show_optional)
    parser_models_topics_show.set_defaults(func=api.forums_topic_show_cli)


def parse_model_instances(subparsers) -> None:
    parser_model_instances = subparsers.add_parser(
        "instances",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.group_model_instances,
        aliases=[
            "i",
            "variations",
            "v",
        ],  # Is 'kaggle m v v ...' too confusing? kaggle m v n ... ? No backcompat since the old alias didn't work.
    )

    subparsers_model_instances = parser_model_instances.add_subparsers(title="commands", dest="command")
    subparsers_model_instances.required = True
    subparsers_model_instances.choices = Help.model_instances_choices

    # Models Instances Versions.
    parse_model_instance_versions(subparsers_model_instances)

    # Models Instances get
    parser_model_instance_get = subparsers_model_instances.add_parser(
        "get", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_model_instances_get
    )
    parser_model_instance_get_optional = parser_model_instance_get._action_groups.pop()
    parser_model_instance_get_optional.add_argument("model_instance", help=Help.param_model_instance)
    parser_model_instance_get_optional.add_argument(
        "-p", "--path", dest="folder", required=False, help=Help.param_model_instance_downfile
    )
    parser_model_instance_get._action_groups.append(parser_model_instance_get_optional)
    parser_model_instance_get.set_defaults(func=api.model_instance_get_cli)

    # Model Instances init
    parser_model_instances_init = subparsers_model_instances.add_parser(
        "init", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_model_instances_init
    )
    parser_model_instances_init_optional = parser_model_instances_init._action_groups.pop()
    parser_model_instances_init_optional.add_argument(
        "-p", "--path", dest="folder", required=False, help=Help.param_model_instance_upfile
    )
    parser_model_instances_init._action_groups.append(parser_model_instances_init_optional)
    parser_model_instances_init.set_defaults(func=api.model_instance_initialize_cli)

    # Model Instances create
    parser_model_instances_create = subparsers_model_instances.add_parser(
        "create", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_model_instances_new
    )
    parser_model_instances_create_optional = parser_model_instances_create._action_groups.pop()
    parser_model_instances_create_optional.add_argument(
        "-p", "--path", dest="folder", required=False, help=Help.param_model_instance_upfile
    )
    parser_model_instances_create_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_model_instances_create_optional.add_argument(
        "-r", "--dir-mode", dest="dir_mode", choices=["skip", "zip", "tar"], default="skip", help=Help.param_dir_mode
    )
    parser_model_instances_create_optional.add_argument(
        "--ignore-patterns",
        dest="ignore_patterns",
        action="append",
        required=False,
        help="Patterns to ignore when uploading files/dirs",
    )
    parser_model_instances_create._action_groups.append(parser_model_instances_create_optional)
    parser_model_instances_create.set_defaults(func=api.model_instance_create_cli)

    # Model Instances files
    parser_model_instances_files = subparsers_model_instances.add_parser(
        "files", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_model_instances_files
    )
    parser_model_instances_files_optional = parser_model_instances_files._action_groups.pop()
    parser_model_instances_files_optional.add_argument("model_instance", help=Help.param_model_instance)
    _add_output_format_args(parser_model_instances_files_optional)
    parser_model_instances_files_optional.add_argument(
        "--page-size", dest="page_size", default=20, type=int, help=Help.param_page_size
    )
    parser_model_instances_files_optional.add_argument(
        "--page-token", dest="page_token", required=False, help=Help.param_page_token
    )
    parser_model_instances_files._action_groups.append(parser_model_instances_files_optional)
    parser_model_instances_files.set_defaults(func=api.model_instance_files_cli)

    # Model Instances list
    parser_model_instances_list = subparsers_model_instances.add_parser(
        "list", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_model_instances_list
    )
    parser_model_instances_list_optional = parser_model_instances_list._action_groups.pop()
    parser_model_instances_list_optional.add_argument("model_instance", help=Help.param_model_instance)
    _add_output_format_args(parser_model_instances_list_optional)
    parser_model_instances_list_optional.add_argument(
        "--page-size", dest="page_size", default=20, type=int, help=Help.param_page_size
    )
    parser_model_instances_list_optional.add_argument(
        "--page-token", dest="page_token", required=False, help=Help.param_page_token
    )
    parser_model_instances_list._action_groups.append(parser_model_instances_list_optional)
    parser_model_instances_list.set_defaults(func=api.model_instances_list_cli)

    # Models Instances delete
    parser_model_instances_delete = subparsers_model_instances.add_parser(
        "delete", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_model_instances_delete
    )
    parser_model_instances_delete_optional = parser_model_instances_delete._action_groups.pop()
    parser_model_instances_delete_optional.add_argument("model_instance", help=Help.param_model_instance)
    parser_model_instances_delete_optional.add_argument(
        "-y", "--yes", dest="no_confirm", action="store_true", help=Help.param_yes
    )
    parser_model_instances_delete._action_groups.append(parser_model_instances_delete_optional)
    parser_model_instances_delete.set_defaults(func=api.model_instance_delete_cli)

    # Models Instances update
    parser_model_instances_update = subparsers_model_instances.add_parser(
        "update", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_model_instances_update
    )
    parser_model_instances_update_optional = parser_model_instances_update._action_groups.pop()
    parser_model_instances_update_optional.add_argument(
        "-p", "--path", dest="folder", required=False, help=Help.param_model_instance_upfile
    )
    parser_model_instances_update._action_groups.append(parser_model_instances_update_optional)
    parser_model_instances_update.set_defaults(func=api.model_instance_update_cli)


def parse_model_instance_versions(subparsers) -> None:
    parser_model_instance_versions = subparsers.add_parser(
        "versions",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.group_model_instance_versions,
        aliases=["v"],
    )

    subparsers_model_intance_versions = parser_model_instance_versions.add_subparsers(title="commands", dest="command")
    subparsers_model_intance_versions.required = True
    subparsers_model_intance_versions.choices = Help.model_instance_versions_choices

    # Model Instance Versions list
    parser_model_instance_versions_list = subparsers_model_intance_versions.add_parser(
        "list", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_model_instance_versions_list
    )
    parser_model_instance_versions_list_optional = parser_model_instance_versions_list._action_groups.pop()
    parser_model_instance_versions_list_optional.add_argument("model_instance", help=Help.param_model_instance)
    _add_output_format_args(parser_model_instance_versions_list_optional)
    parser_model_instance_versions_list_optional.add_argument(
        "--page-size", dest="page_size", default=20, type=int, help=Help.param_page_size
    )
    parser_model_instance_versions_list_optional.add_argument(
        "--page-token", dest="page_token", required=False, help=Help.param_page_token
    )
    parser_model_instance_versions_list._action_groups.append(parser_model_instance_versions_list_optional)
    parser_model_instance_versions_list.set_defaults(func=api.model_instance_versions_list_cli)

    # Model Instance Versions create
    parser_model_instance_versions_create = subparsers_model_intance_versions.add_parser(
        "create", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_model_instance_versions_new
    )
    parser_model_instance_versions_create_optional = parser_model_instance_versions_create._action_groups.pop()
    parser_model_instance_versions_create_optional.add_argument("model_instance", help=Help.param_model_instance)
    parser_model_instance_versions_create_optional.add_argument(
        "-p", "--path", dest="folder", required=False, help=Help.param_model_instance_version_upfile
    )
    parser_model_instance_versions_create_optional.add_argument(
        "-n", "--version-notes", dest="version_notes", required=False, help=Help.param_model_instance_version_notes
    )
    parser_model_instance_versions_create_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_model_instance_versions_create_optional.add_argument(
        "-r", "--dir-mode", dest="dir_mode", choices=["skip", "zip", "tar"], default="skip", help=Help.param_dir_mode
    )
    parser_model_instance_versions_create_optional.add_argument(
        "--ignore-patterns",
        dest="ignore_patterns",
        action="append",
        required=False,
        help="Patterns to ignore when uploading files/dirs",
    )
    parser_model_instance_versions_create._action_groups.append(parser_model_instance_versions_create_optional)
    parser_model_instance_versions_create.set_defaults(func=api.model_instance_version_create_cli)

    # Models Instance Versions download
    parser_model_instance_versions_download = subparsers_model_intance_versions.add_parser(
        "download", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_model_instance_versions_download
    )
    parser_model_instance_versions_download_optional = parser_model_instance_versions_download._action_groups.pop()
    parser_model_instance_versions_download_optional.add_argument(
        "model_instance_version", help=Help.param_model_instance_version
    )
    parser_model_instance_versions_download_optional.add_argument(
        "-p", "--path", dest="path", required=False, help=Help.param_downfolder
    )
    parser_model_instance_versions_download_optional.add_argument(
        "--untar", dest="untar", action="store_true", help=Help.param_untar
    )
    parser_model_instance_versions_download_optional.add_argument(
        "-f", "--force", dest="force", action="store_true", help=Help.param_force
    )
    parser_model_instance_versions_download_optional.add_argument(
        "-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet
    )
    parser_model_instance_versions_download._action_groups.append(parser_model_instance_versions_download_optional)
    parser_model_instance_versions_download.set_defaults(func=api.model_instance_version_download_cli)

    # Models Instance Versions files
    parser_model_instance_versions_files = subparsers_model_intance_versions.add_parser(
        "files", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_model_instance_versions_files
    )
    parser_model_instance_versions_files_optional = parser_model_instance_versions_files._action_groups.pop()
    parser_model_instance_versions_files_optional.add_argument(
        "model_instance_version", help=Help.param_model_instance_version
    )
    _add_output_format_args(parser_model_instance_versions_files_optional)
    parser_model_instance_versions_files_optional.add_argument(
        "--page-size", dest="page_size", default=20, type=int, help=Help.param_page_size
    )
    parser_model_instance_versions_files_optional.add_argument(
        "--page-token", dest="page_token", required=False, help=Help.param_page_token
    )
    parser_model_instance_versions_files._action_groups.append(parser_model_instance_versions_files_optional)
    parser_model_instance_versions_files.set_defaults(func=api.model_instance_version_files_cli)

    # Models Instance Versions delete
    parser_model_instance_versions_delete = subparsers_model_intance_versions.add_parser(
        "delete", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_model_instance_versions_delete
    )
    parser_model_instance_versions_delete_optional = parser_model_instance_versions_delete._action_groups.pop()
    parser_model_instance_versions_delete_optional.add_argument(
        "model_instance_version", help=Help.param_model_instance_version
    )
    parser_model_instance_versions_delete_optional.add_argument(
        "-y", "--yes", dest="no_confirm", action="store_true", help=Help.param_yes
    )
    parser_model_instance_versions_delete._action_groups.append(parser_model_instance_versions_delete_optional)
    parser_model_instance_versions_delete.set_defaults(func=api.model_instance_version_delete_cli)


def parse_files(subparsers) -> None:
    parser_files = subparsers.add_parser("files", formatter_class=argparse.RawTextHelpFormatter, help=Help.group_files)

    subparsers_files = parser_files.add_subparsers(title="commands", dest="command")
    subparsers_files.required = True
    subparsers_files.choices = Help.files_choices

    # Files upload
    parser_files_upload = subparsers_files.add_parser(
        "upload", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_files_upload, aliases=["u"]
    )
    parser_files_upload_optional = parser_files_upload._action_groups.pop()
    parser_files_upload_optional.add_argument(
        "-i", "--inbox-path", dest="inbox_path", required=False, default="", help=Help.param_files_upload_inbox_path
    )
    parser_files_upload_optional.add_argument(
        "local_paths", metavar="local-path", nargs="+", help=Help.param_files_upload_local_paths
    )
    parser_files_upload_optional.add_argument(
        "--no-resume",
        dest="no_resume",
        action="store_true",
        required=False,
        default=False,
        help=Help.param_files_upload_no_resume,
    )
    parser_files_upload_optional.add_argument(
        "--no-compress",
        dest="no_compress",
        action="store_true",
        required=False,
        default=False,
        help=Help.param_files_upload_no_compress,
    )
    parser_files_upload._action_groups.append(parser_files_upload_optional)
    parser_files_upload.set_defaults(func=api.files_upload_cli)


def parse_benchmarks(subparsers) -> None:
    parser_benchmarks = subparsers.add_parser(
        "benchmarks", formatter_class=argparse.RawTextHelpFormatter, help=Help.group_benchmarks, aliases=["b"]
    )
    subparsers_benchmarks = parser_benchmarks.add_subparsers(title="commands", dest="command")
    subparsers_benchmarks.required = True
    subparsers_benchmarks.choices = Help.benchmarks_choices

    parse_benchmark_tasks(subparsers_benchmarks)
    parse_benchmarks_auth(subparsers_benchmarks)
    parse_benchmarks_init(subparsers_benchmarks)
    parse_benchmarks_quota(subparsers_benchmarks)
    parse_benchmarks_leaderboard(subparsers_benchmarks)

    shared_topics = _get_shared_topics_parser()

    # Benchmarks discussion topics
    parser_benchmarks_topics = subparsers_benchmarks.add_parser(
        "topics",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_benchmarks_topics,
        parents=[shared_topics],
    )
    subparsers_benchmarks_topics = parser_benchmarks_topics.add_subparsers(title="commands", dest="command")
    subparsers_benchmarks_topics.choices = Help.entity_topics_choices

    # Default action: list topics (when no subcommand given)
    parser_benchmarks_topics.set_defaults(func=api.benchmark_list_topics_cli)

    # Benchmarks topics list (explicit)
    parser_benchmarks_topics_list = subparsers_benchmarks_topics.add_parser(
        "list",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_benchmarks_topics,
        parents=[shared_topics],
    )
    parser_benchmarks_topics_list_optional = parser_benchmarks_topics_list._action_groups.pop()
    parser_benchmarks_topics_list_optional.add_argument(
        "entity_ref", metavar="benchmark", nargs="?", default=None, help=Help.param_benchmark
    )
    parser_benchmarks_topics_list_optional.add_argument(
        "--sort-by",
        dest="sort_by",
        required=False,
        help="Sort order. One of: " + ", ".join(KaggleApi.valid_forum_topic_sort_by),
    )
    parser_benchmarks_topics_list_optional.add_argument(
        "-s", "--search", dest="search", required=False, help=Help.param_search
    )
    parser_benchmarks_topics_list._action_groups.append(parser_benchmarks_topics_list_optional)
    parser_benchmarks_topics_list.set_defaults(func=api.benchmark_list_topics_cli)

    # Benchmarks topics show
    parser_benchmarks_topics_show = subparsers_benchmarks_topics.add_parser(
        "show",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_entity_topics_show,
        parents=[shared_topics],
    )
    parser_benchmarks_topics_show_optional = parser_benchmarks_topics_show._action_groups.pop()
    parser_benchmarks_topics_show_optional.add_argument("topic_ref", help=Help.param_topic_ref)
    parser_benchmarks_topics_show_optional.add_argument(
        "topic_id_arg",
        nargs="?",
        default=None,
        type=int,
        help="Topic ID (when using two-arg form: <benchmark> <topic-id>)",
    )
    parser_benchmarks_topics_show._action_groups.append(parser_benchmarks_topics_show_optional)
    parser_benchmarks_topics_show.set_defaults(func=api.forums_topic_show_cli)


def parse_benchmarks_auth(subparsers) -> None:
    parser_auth = subparsers.add_parser(
        "auth", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_benchmarks_auth
    )
    parser_auth_optional = parser_auth._action_groups.pop()
    parser_auth_optional.add_argument("-y", "--yes", dest="no_confirm", action="store_true", help=Help.param_yes)
    parser_auth_optional.add_argument(
        "--env-file", dest="env_file", default=".env", help=Help.param_benchmarks_env_file
    )
    parser_auth._action_groups.append(parser_auth_optional)
    parser_auth.set_defaults(func=api.benchmarks_auth_cli)


def parse_benchmarks_init(subparsers) -> None:
    parser_init = subparsers.add_parser(
        "init", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_benchmarks_init
    )
    parser_init_optional = parser_init._action_groups.pop()
    parser_init_optional.add_argument("-y", "--yes", dest="no_confirm", action="store_true", help=Help.param_yes)
    parser_init_optional.add_argument(
        "--env-file", dest="env_file", default=".env", help=Help.param_benchmarks_env_file
    )
    parser_init_optional.add_argument(
        "--example-file", dest="example_file", default="example_task.py", help=Help.param_benchmarks_example_file
    )
    parser_init._action_groups.append(parser_init_optional)
    parser_init.set_defaults(func=api.benchmarks_init_cli)


def parse_benchmarks_quota(subparsers) -> None:
    parser_quota = subparsers.add_parser(
        "quota", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_benchmarks_quota
    )
    _add_output_format_args(parser_quota)
    parser_quota.set_defaults(func=api.benchmarks_quota_cli)


def parse_benchmarks_leaderboard(subparsers) -> None:
    parser_leaderboard = subparsers.add_parser(
        "leaderboard",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_benchmarks_leaderboard,
    )
    parser_leaderboard_optional = parser_leaderboard._action_groups.pop()
    parser_leaderboard_optional.add_argument("benchmark", help=Help.param_benchmark)
    parser_leaderboard_optional.add_argument(
        "--version", dest="version", type=int, help=Help.param_benchmarks_leaderboard_version
    )
    parser_leaderboard_optional.add_argument(
        "-s", "--show", dest="view", action="store_true", help=Help.param_benchmarks_leaderboard_view
    )
    parser_leaderboard_optional.add_argument(
        "-d", "--download", dest="download", action="store_true", help=Help.param_benchmarks_leaderboard_download
    )
    parser_leaderboard_optional.add_argument("-p", "--path", dest="path", help=Help.param_downfolder)
    parser_leaderboard_optional.add_argument("-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet)
    _add_output_format_args(parser_leaderboard_optional)
    parser_leaderboard._action_groups.append(parser_leaderboard_optional)
    parser_leaderboard.set_defaults(func=api.benchmark_leaderboard_cli)


def parse_benchmark_tasks(subparsers) -> None:
    parser_tasks = subparsers.add_parser(
        "tasks", formatter_class=argparse.RawTextHelpFormatter, help=Help.group_benchmarks_tasks, aliases=["t"]
    )
    subparsers_tasks = parser_tasks.add_subparsers(title="commands", dest="command")
    subparsers_tasks.required = True
    subparsers_tasks.choices = Help.benchmarks_tasks_choices

    # push
    parser_push = subparsers_tasks.add_parser(
        "push",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_benchmarks_tasks_push,
        usage="%(prog)s [-h] task -f FILE [--wait [WAIT]] [--poll-interval POLL_INTERVAL] [-v] [-d DATASET]",
    )
    parser_push_optional = parser_push._action_groups.pop()
    parser_push_required = parser_push.add_argument_group("required arguments")
    parser_push_required.add_argument("task", help=Help.param_benchmarks_task)
    parser_push_required.add_argument("-f", "--file", dest="file", required=True, help=Help.param_benchmarks_file)
    parser_push_optional.add_argument(
        "--wait",
        dest="wait",
        type=int,
        nargs="?",
        const=0,
        default=None,
        required=False,
        help=Help.param_benchmarks_wait,
    )
    parser_push_optional.add_argument(
        "--poll-interval",
        dest="poll_interval",
        type=int,
        default=60,
        required=False,
        help=Help.param_benchmarks_poll_interval,
    )
    parser_push_optional.add_argument(
        "-v",
        "--verbose",
        dest="verbose",
        action="store_true",
        help=Help.param_benchmarks_verbose,
    )
    parser_push_optional.add_argument(
        "-d",
        "--kaggle-dataset",
        dest="kaggle_datasets",
        action="append",
        required=False,
        help=Help.param_benchmarks_kaggle_dataset,
    )
    parser_push._action_groups.append(parser_push_optional)
    parser_push.set_defaults(func=api.benchmarks_tasks_push_cli)

    # run
    parser_run = subparsers_tasks.add_parser(
        "run",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_benchmarks_tasks_run,
        usage="%(prog)s [-h] task [-m MODEL] [--wait [WAIT]] [--poll-interval POLL_INTERVAL] [-v]",
    )
    parser_run_optional = parser_run._action_groups.pop()
    parser_run_required = parser_run.add_argument_group("required arguments")
    parser_run_required.add_argument("task", help=Help.param_benchmarks_task)
    parser_run_optional.add_argument(
        "-m", "--model", dest="model", action="append", required=False, help=Help.param_benchmarks_model
    )
    parser_run_optional.add_argument(
        "--wait",
        dest="wait",
        type=int,
        nargs="?",
        const=0,
        default=None,
        required=False,
        help=Help.param_benchmarks_wait,
    )
    parser_run_optional.add_argument(
        "--poll-interval",
        dest="poll_interval",
        type=int,
        default=60,
        required=False,
        help=Help.param_benchmarks_poll_interval,
    )
    parser_run_optional.add_argument(
        "-v",
        "--verbose",
        dest="verbose",
        action="store_true",
        help=Help.param_benchmarks_verbose,
    )
    parser_run._action_groups.append(parser_run_optional)
    parser_run.set_defaults(func=api.benchmarks_tasks_run_cli)

    # list
    parser_list = subparsers_tasks.add_parser(
        "list", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_benchmarks_tasks_list
    )
    parser_list_optional = parser_list._action_groups.pop()
    parser_list_optional.add_argument(
        "--name-regex", dest="name_regex", required=False, help=Help.param_benchmarks_name_regex
    )
    parser_list_optional.add_argument("--status", dest="status", required=False, help=Help.param_benchmarks_status)
    parser_list_optional.add_argument(
        "--page-size", dest="page_size", required=False, type=int, help=Help.param_benchmarks_list_page_size
    )
    parser_list_optional.add_argument(
        "--all", dest="show_all", required=False, action="store_true", help=Help.param_benchmarks_list_all
    )
    parser_list._action_groups.append(parser_list_optional)
    parser_list.set_defaults(func=api.benchmarks_tasks_list_cli)

    # status
    parser_status = subparsers_tasks.add_parser(
        "status", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_benchmarks_tasks_status
    )
    parser_status_optional = parser_status._action_groups.pop()
    parser_status_optional.add_argument("task", help=Help.param_benchmarks_task)
    parser_status_optional.add_argument(
        "-m", "--model", dest="model", action="append", required=False, help=Help.param_benchmarks_model
    )
    parser_status._action_groups.append(parser_status_optional)
    parser_status.set_defaults(func=api.benchmarks_tasks_status_cli)

    # download
    parser_download = subparsers_tasks.add_parser(
        "download", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_benchmarks_tasks_download
    )
    parser_download_optional = parser_download._action_groups.pop()
    parser_download_optional.add_argument("task", help=Help.param_benchmarks_task)
    parser_download_optional.add_argument(
        "-m", "--model", dest="model", action="append", required=False, help=Help.param_benchmarks_model
    )
    parser_download_optional.add_argument(
        "-o", "--output", dest="output", required=False, help=Help.param_benchmarks_output
    )
    parser_download_optional.add_argument(
        "-s",
        "--include-source",
        dest="include_source",
        action="store_true",
        required=False,
        help=Help.param_benchmarks_include_source,
    )
    parser_download_optional.add_argument(
        "-f",
        "--force",
        dest="force",
        action="store_true",
        required=False,
        help=Help.param_benchmarks_force,
    )
    parser_download._action_groups.append(parser_download_optional)
    parser_download.set_defaults(func=api.benchmarks_tasks_download_cli)

    # trajectories
    parser_trajectories = subparsers_tasks.add_parser(
        "trajectories", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_benchmarks_tasks_trajectories
    )
    parser_trajectories_optional = parser_trajectories._action_groups.pop()
    parser_trajectories_optional.add_argument("task", help=Help.param_benchmarks_task)
    parser_trajectories_optional.add_argument(
        "-v", "--version", dest="version", type=int, required=False, help=Help.param_benchmarks_task_version
    )
    parser_trajectories_optional.add_argument(
        "-p",
        "--path",
        "-o",
        "--output",
        dest="output",
        metavar="PATH",
        required=False,
        help=Help.param_benchmarks_output,
    )
    parser_trajectories_optional.add_argument(
        "-f",
        "--force",
        dest="force",
        action="store_true",
        required=False,
        help=Help.param_benchmarks_force,
    )
    parser_trajectories_optional.add_argument(
        "--no-extract",
        dest="no_extract",
        action="store_true",
        required=False,
        help=Help.param_benchmarks_trajectories_no_extract,
    )
    parser_trajectories._action_groups.append(parser_trajectories_optional)
    parser_trajectories.set_defaults(func=api.benchmarks_tasks_trajectories_cli)

    # log / logs
    parser_log = subparsers_tasks.add_parser(
        "log",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_benchmarks_tasks_log,
        aliases=["logs"],
    )
    parser_log_optional = parser_log._action_groups.pop()
    parser_log_optional.add_argument("task", help=Help.param_benchmarks_task)
    parser_log_optional.add_argument(
        "-m",
        "--model",
        dest="model",
        action="append",
        required=False,
        help=Help.param_benchmarks_model,
    )
    parser_log._action_groups.append(parser_log_optional)
    parser_log.set_defaults(func=api.benchmarks_tasks_log_cli)

    # models
    parser_models = subparsers_tasks.add_parser(
        "models", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_benchmarks_tasks_models
    )
    parser_models.set_defaults(func=api.benchmarks_tasks_models_cli)

    # delete
    parser_delete = subparsers_tasks.add_parser(
        "delete", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_benchmarks_tasks_delete
    )
    parser_delete_optional = parser_delete._action_groups.pop()
    parser_delete_optional.add_argument("task", help=Help.param_benchmarks_task)
    parser_delete_optional.add_argument(
        "-y", "--yes", dest="no_confirm", action="store_true", required=False, help=Help.param_yes
    )
    parser_delete._action_groups.append(parser_delete_optional)
    parser_delete.set_defaults(func=api.benchmarks_tasks_delete_cli)

    # publish
    parser_publish = subparsers_tasks.add_parser(
        "publish",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_benchmarks_tasks_publish,
    )
    parser_publish_optional = parser_publish._action_groups.pop()
    parser_publish_optional.add_argument("task", help=Help.param_benchmarks_task)
    parser_publish_optional.add_argument(
        "--no-publish-backing-notebook",
        dest="publish_backing_notebook",
        action="store_false",
        required=False,
        help=Help.param_benchmarks_no_publish_backing_notebook,
    )
    parser_publish._action_groups.append(parser_publish_optional)
    parser_publish.set_defaults(func=api.benchmarks_tasks_publish_cli)


def parse_config(subparsers) -> None:
    parser_config = subparsers.add_parser(
        "config", formatter_class=argparse.RawTextHelpFormatter, help=Help.group_config
    )
    subparsers_config = parser_config.add_subparsers(title="commands", dest="command")
    subparsers_config.required = True
    subparsers_config.choices = Help.config_choices

    parser_config_view = subparsers_config.add_parser(
        "view", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_config_view
    )
    parser_config_view.set_defaults(func=api.print_config_values)

    parser_config_set = subparsers_config.add_parser(
        "set", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_config_set
    )
    parser_config_set._action_groups.pop()
    parser_config_set_required = parser_config_set.add_argument_group("required arguments")
    parser_config_set_required.add_argument("-n", "--name", dest="name", required=True, help=Help.param_config_name)
    parser_config_set_required.add_argument("-v", "--value", dest="value", required=True, help=Help.param_config_value)
    parser_config_set.set_defaults(func=api.set_config_value)

    parser_config_unset = subparsers_config.add_parser(
        "unset", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_config_unset
    )
    parser_config_unset._action_groups.pop()
    parser_config_unset_required = parser_config_unset.add_argument_group("required arguments")
    parser_config_unset_required.add_argument("-n", "--name", dest="name", required=True, help=Help.param_config_name)
    parser_config_unset.set_defaults(func=api.unset_config_value)


def parse_auth(subparsers) -> None:
    parser_auth = subparsers.add_parser("auth", formatter_class=argparse.RawTextHelpFormatter, help=Help.group_auth)
    subparsers_auth = parser_auth.add_subparsers(title="commands", dest="command")
    subparsers_auth.required = True
    subparsers_auth.choices = Help.auth_choices

    parser_auth_login = subparsers_auth.add_parser(
        "login", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_auth_login
    )
    parser_auth_login.add_argument(
        "--no-launch-browser",
        dest="no_launch_browser",
        action="store_true",
        help="Do not launch a browser for authentication",
    )
    parser_auth_login.add_argument(
        "--force",
        dest="force",
        action="store_true",
        help="Re-run the login flow even if the current account is already logged-in",
    )
    parser_auth_login.set_defaults(func=api.auth_login_cli)

    parser_auth_print_access_token = subparsers_auth.add_parser(
        "print-access-token", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_auth_print_access_token
    )
    parser_auth_print_access_token.add_argument(
        "--expiration",
        dest="expiration_duration",
        required=False,
        help="Override the default expiration duration. A positive integer followed by a unit: "
        "s (seconds), m (minutes), h (hours), d (days) or w (weeks). Example: 6h for 6 hours, 30m for 30 minutes.",
    )
    parser_auth_print_access_token.set_defaults(func=api.auth_print_access_token)

    parser_auth_revoke_token = subparsers_auth.add_parser(
        "revoke", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_auth_revoke_token
    )
    parser_auth_revoke_token.add_argument(
        "--reason",
        dest="reason",
        required=False,
        help="Reason for revoking the token. If not specified, the default reason will be used.",
    )
    parser_auth_revoke_token.set_defaults(func=api.auth_revoke_token)


def parse_quota(subparsers) -> None:
    parser_quota = subparsers.add_parser("quota", formatter_class=argparse.RawTextHelpFormatter, help=Help.group_quota)
    _add_output_format_args(parser_quota)
    parser_quota.set_defaults(func=api.quota_view_cli)


def parse_search(subparsers) -> None:
    parser_search = subparsers.add_parser(
        "search", formatter_class=argparse.RawTextHelpFormatter, help=Help.group_search
    )
    parser_search_optional = parser_search._action_groups.pop()
    parser_search_optional.add_argument("query", help=Help.param_search_query)
    parser_search_optional.add_argument(
        "-t", "--type", dest="document_type", required=False, help=Help.param_search_document_type
    )
    parser_search_optional.add_argument("-m", "--mine", dest="mine", action="store_true", help=Help.param_search_mine)
    parser_search_optional.add_argument("--sort-by", dest="sort_by", required=False, help=Help.param_search_sort_by)
    parser_search_optional.add_argument(
        "--page-size", dest="page_size", default=20, type=int, required=False, help=Help.param_page_size
    )
    parser_search_optional.add_argument("--page-token", dest="page_token", required=False, help=Help.param_page_token)
    _add_output_format_args(parser_search_optional)
    parser_search._action_groups.append(parser_search_optional)
    parser_search.set_defaults(func=api.search_cli)


# ------------------------------------------------------------------
# Shared helpers for discussion topics across entity types
# ------------------------------------------------------------------


def parse_forums(subparsers) -> None:
    parser_forums = subparsers.add_parser(
        "forums", formatter_class=argparse.RawTextHelpFormatter, help=Help.group_forums, aliases=["f"]
    )
    subparsers_forums = parser_forums.add_subparsers(title="commands", dest="command")
    subparsers_forums.choices = Help.forums_choices

    # Default action: list forums (when no subcommand given)
    parser_forums.set_defaults(func=api.forums_list_cli)

    # Forums list (explicit)
    parser_forums_list = subparsers_forums.add_parser(
        "list", formatter_class=argparse.RawTextHelpFormatter, help=Help.command_forums_list
    )
    parser_forums_list_optional = parser_forums_list._action_groups.pop()
    _add_output_format_args(parser_forums_list_optional)
    parser_forums_list_optional.add_argument("-q", "--quiet", dest="quiet", action="store_true", help=Help.param_quiet)
    parser_forums_list._action_groups.append(parser_forums_list_optional)
    parser_forums_list.set_defaults(func=api.forums_list_cli)

    shared_topics = _get_shared_topics_parser()

    # Forums topics
    parser_forums_topics = subparsers_forums.add_parser(
        "topics",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_forums_topics,
        parents=[shared_topics],
    )
    subparsers_forums_topics = parser_forums_topics.add_subparsers(title="commands", dest="command")
    subparsers_forums_topics.choices = Help.forums_topics_choices

    # Default action: list topics (when no subcommand given)
    parser_forums_topics.set_defaults(func=api.forums_list_topics_cli)

    # Forums topics list (explicit)
    parser_forums_topics_list = subparsers_forums_topics.add_parser(
        "list",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_forums_topics,
        parents=[shared_topics],
    )
    parser_forums_topics_list_optional = parser_forums_topics_list._action_groups.pop()
    parser_forums_topics_list_optional.add_argument("forum", nargs="?", default=None, help=Help.param_forum)
    parser_forums_topics_list_optional.add_argument(
        "--sort-by",
        dest="sort_by",
        required=False,
        help="Sort order. One of: " + ", ".join(KaggleApi.valid_forum_topic_sort_by),
    )
    parser_forums_topics_list_optional.add_argument(
        "-s", "--search", dest="search", required=False, help=Help.param_search
    )
    parser_forums_topics_list_optional.add_argument(
        "--category",
        dest="category",
        required=False,
        help="Filter by category. One of: " + ", ".join(KaggleApi.valid_forum_topic_categories),
    )
    parser_forums_topics_list_optional.add_argument(
        "--group",
        dest="group",
        required=False,
        help="Filter by group. One of: " + ", ".join(KaggleApi.valid_forum_topic_groups),
    )
    parser_forums_topics_list._action_groups.append(parser_forums_topics_list_optional)
    parser_forums_topics_list.set_defaults(func=api.forums_list_topics_cli)

    # Forums topics show
    parser_forums_topics_show = subparsers_forums_topics.add_parser(
        "show",
        formatter_class=argparse.RawTextHelpFormatter,
        help=Help.command_forums_topics_show,
        parents=[shared_topics],
    )
    parser_forums_topics_show_optional = parser_forums_topics_show._action_groups.pop()
    parser_forums_topics_show_optional.add_argument("topic_ref", help=Help.param_topic_ref)
    parser_forums_topics_show_optional.add_argument(
        "topic_id_arg",
        nargs="?",
        default=None,
        type=int,
        help="Topic ID (when using two-arg form: <forum-name> <topic-id>)",
    )
    parser_forums_topics_show._action_groups.append(parser_forums_topics_show_optional)
    parser_forums_topics_show.set_defaults(func=api.forums_topic_show_cli)


class Help(object):
    kaggle_choices = [
        "competitions",
        "c",
        "datasets",
        "d",
        "kernels",
        "k",
        "models",
        "m",
        "files",
        "forums",
        "f",
        "benchmarks",
        "b",
        "config",
        "auth",
        "quota",
        "search",
    ]
    competitions_choices = [
        "list",
        "files",
        "download",
        "submit",
        "submissions",
        "submission",
        "leaderboard",
        "team-submissions",
        "submission-limits",
        "submission-download",
        "episodes",
        "replay",
        "logs",
        "pages",
        "hosts",
        "host-add",
        "data",
        "settings",
        "solution",
        "launch",
        "init",
        "create",
        "topics",
        "topic-messages",
    ]
    datasets_choices = [
        "list",
        "files",
        "download",
        "create",
        "version",
        "init",
        "metadata",
        "status",
        "delete",
        "topics",
    ]
    kernels_choices = [
        "list",
        "files",
        "get",
        "init",
        "push",
        "pull",
        "output",
        "status",
        "logs",
        "update",
        "delete",
        "topics",
    ]
    models_choices = [
        "instances",
        "i",
        "variations",
        "v",
        "get",
        "list",
        "init",
        "create",
        "delete",
        "update",
        "topics",
    ]
    model_instances_choices = ["versions", "v", "get", "files", "list", "init", "create", "delete", "update"]
    model_instance_versions_choices = ["init", "create", "download", "delete", "files", "list"]
    files_choices = ["upload"]
    benchmarks_choices = ["tasks", "t", "auth", "init", "quota", "topics", "leaderboard"]
    benchmarks_tasks_choices = [
        "push",
        "run",
        "list",
        "status",
        "download",
        "trajectories",
        "log",
        "logs",
        "models",
        "delete",
        "publish",
    ]
    forums_choices = ["list", "topics"]
    forums_topics_choices = ["list", "show"]
    entity_topics_choices = ["list", "show"]
    entity_pages_choices = ["list", "create", "update", "delete"]
    entity_data_choices = ["update"]
    entity_settings_choices = ["get", "update"]
    entity_solution_choices = ["create", "status"]
    config_choices = ["view", "set", "unset"]
    auth_choices = ["login", "print-access-token", "revoke"]

    kaggle = (
        "Use one of:\ncompetitions {"
        + ", ".join(competitions_choices)
        + "}\ncompetitions topics {"
        + ", ".join(entity_topics_choices)
        + "}"
        + "\ndatasets {"
        + ", ".join(datasets_choices)
        + "}\ndatasets topics {"
        + ", ".join(entity_topics_choices)
        + "}"
        + "\nkernels {"
        + ", ".join(kernels_choices)
        + "}\nkernels topics {"
        + ", ".join(entity_topics_choices)
        + "}\nmodels {"
        + ", ".join(models_choices)
        + "}\nmodels topics {"
        + ", ".join(entity_topics_choices)
        + "}"
        + "\nmodels variations {"
        + ", ".join(model_instances_choices)
        + "}\nmodels variations versions {"
        + ", ".join(model_instance_versions_choices)
        + "}\nforums {"
        + ", ".join(forums_choices)
        + "}\nforums topics {"
        + ", ".join(forums_topics_choices)
        + "}\nbenchmarks {"
        + ", ".join(benchmarks_choices)
        + "}\nbenchmarks topics {"
        + ", ".join(entity_topics_choices)
        + "}"
        + "\nconfig {"
        + ", ".join(config_choices)
        + "}"
    )
    kaggle += "\nauth {" + ", ".join(auth_choices) + "}"
    kaggle += "\nquota"

    examples = """examples:
  Log in (opens a browser; only needed once):
    kaggle auth login

  Find something to work on:
    kaggle competitions list
    kaggle datasets list -s "air quality"

  Download competition data into the current directory:
    kaggle competitions download -c titanic

  Submit to a competition:
    kaggle competitions submit -c titanic -f submission.csv -m "my first entry"

  Download a dataset and unzip it:
    kaggle datasets download -d zillow/zecon --unzip

Run 'kaggle <command> --help' (e.g. 'kaggle competitions --help') for the
options a specific command accepts."""

    group_competitions = "Commands related to Kaggle competitions"
    group_datasets = "Commands related to Kaggle datasets"
    group_kernels = "Commands related to Kaggle kernels"
    group_models = "Commands related to Kaggle models"
    group_model_instances = "Commands related to Kaggle model variations"
    group_model_instance_versions = "Commands related to Kaggle model variations versions"
    group_forums = "Commands related to Kaggle discussion forums"
    group_files = "Commands related files"
    group_benchmarks = "Commands related to Kaggle benchmarks"
    group_benchmarks_tasks = "Commands related to benchmark tasks"
    group_config = "Configuration settings"
    group_auth = "Commands related to authentication"
    group_quota = "Show the current user's weekly GPU and TPU accelerator quota"
    group_search = "Search across Kaggle competitions, datasets, notebooks, models, users, and discussions"

    # Entity topics commands (shared across entity types)
    command_entity_topics_show = "Display a topic with all its comments in tree form"

    # Competitions commands
    command_competitions_list = "List available competitions"
    command_competitions_files = "List competition files"
    command_competitions_download = "Download competition files"
    command_competitions_submit = "Make a new competition submission"
    command_competitions_submissions = "Show your competition submissions"
    command_competitions_submission = "Show status and score for a single submission by its ref"
    command_competitions_leaderboard = "Get competition leaderboard information"
    command_competitions_team_submissions = "List a team's public submissions (every active submission for simulation competitions, or the public leaderboard submission for regular competitions)"
    command_competitions_submission_limits = (
        "Show your team's submission counts and remaining daily allowance for a competition"
    )
    command_competitions_submission_download = "Download the submitted file for a single submission by its id"
    command_competitions_episodes = "List episodes for a submission in a simulation competition"
    command_competitions_episode_replay = "Download the replay for a simulation episode"
    command_competitions_episode_logs = "Download agent logs for a simulation episode"
    command_competitions_pages = "List pages for a competition"
    command_competitions_pages_create = "Create a new page on a competition you host"
    command_competitions_pages_update = "Update fields on an existing competition page"
    command_competitions_pages_delete = "Delete a page from a competition you host"
    command_competitions_hosts = "List hosts (users with host access) for a competition"
    command_competitions_host_add = "Grant host access on a competition you host to a Kaggle user"
    command_competitions_data = "Manage a competition's data files"
    command_competitions_data_update = "Update (version) the data files for a competition you host"
    command_competitions_settings = "Manage settings for a competition you host"
    command_competitions_settings_get = "Show the current settings for a competition you host"
    command_competitions_settings_update = "Update settings for a competition you host from a JSON or YAML file"
    command_competitions_solution = "Manage the private solution file for a competition you host"
    command_competitions_solution_create = "Upload the private solution CSV for a competition you host"
    command_competitions_solution_status = "Show the setup status for a competition's solution file"
    command_competitions_launch = "Launch a competition you host, optionally at a future UTC time"
    command_competitions_init = "Initialize folder with a competition-metadata.json template"
    command_competitions_create = "Create a new competition from competition-metadata.json"
    command_competitions_topics = "List discussion topics for a competition"
    command_competitions_topic_messages = "List messages within a competition discussion topic"

    # Forums commands
    command_forums_list = "List all discussion forums"
    command_forums_topics = "List topics in a forum"
    command_forums_topics_show = "Display a topic with all its comments in tree form"

    # Datasets commands
    command_datasets_list = "List available datasets"
    command_datasets_topics = "List discussion topics for a dataset"
    command_datasets_files = "List dataset files"
    command_datasets_download = "Download dataset files"
    command_datasets_new = "Create a new dataset"
    command_datasets_new_version = "Create a new dataset version"
    command_datasets_init = "Initialize metadata file for dataset creation"
    command_datasets_metadata = "Download metadata about a dataset"
    command_datasets_status = "Get the creation status for a dataset"
    command_datasets_delete = "Delete a dataset"

    # Kernels commands
    command_kernels_list = "List available kernels. By default, shows 20 results sorted by " "hotness"
    command_kernels_files = "List kernel output files"
    command_kernels_init = "Initialize metadata file for a kernel"
    command_kernels_push = "Push new code to a kernel and run the kernel"
    command_kernels_pull = "Pull down code from a kernel"
    command_kernels_output = "Get data output from the latest kernel run"
    command_kernels_status = "Display the status of the latest kernel run"
    command_kernels_logs = "Print the execution logs from the latest kernel run"
    command_kernels_delete = "Delete a kernel"
    command_kernels_topics = "List discussion topics for a kernel"

    # Models commands
    command_models_files = "List model files"
    command_models_topics = "List discussion topics for a model"
    command_models_get = "Get a model"
    command_models_list = "List models"
    command_models_init = "Initialize metadata file for model creation"
    command_models_new = "Create a new model"
    command_models_delete = "Delete a model"
    command_models_update = "Update a model"

    # Benchmarks commands
    command_benchmarks_auth = "Fetch and persist Model Proxy credential information"
    command_benchmarks_topics = "List discussion topics for a benchmark"
    command_benchmarks_leaderboard = "Get benchmark leaderboard information"
    command_benchmarks_init = (
        "Fetch and persist  Model Proxy credentials and other Kaggle Benchmarks environment variables"
    )
    command_benchmarks_quota = "Show the current user's Model Proxy (AI inference) spend quota, in USD"
    command_benchmarks_tasks_push = "Create or update a task from a Python source file"
    command_benchmarks_tasks_run = "Run a task against model(s)"

    # Files commands
    command_files_upload = "Upload files"

    # Benchmarks commands

    command_benchmarks_tasks_list = "List benchmark tasks owned by the current user"
    command_benchmarks_tasks_status = "Show task details and per-model run status"

    command_benchmarks_tasks_download = "Download output files for completed runs"
    command_benchmarks_tasks_trajectories = "Download the agent trajectories of a task's latest runs"
    command_benchmarks_tasks_log = "Get execution logs for a benchmark task run"
    command_benchmarks_tasks_models = "List available benchmark models"
    command_benchmarks_tasks_delete = "Remove a task"
    command_benchmarks_tasks_publish = "Publish a task (make it public)"

    # Config commands
    command_config_path = "Set folder where competition or dataset files will be " "downloaded"
    command_config_proxy = "Set proxy server"
    command_config_competition = "Set default competition"
    command_config_view = "View current config values"
    command_config_set = "Set a configuration value"
    command_config_unset = "Clear a configuration value"

    # Auth commands
    command_auth_login = "Authenticate to Kaggle"
    command_auth_print_access_token = "Print an access token for the active account"
    command_auth_revoke_token = "Revoke the active account's refresh token"

    # General params
    param_downfolder = "Folder where file(s) will be downloaded, defaults to current working " "directory"
    param_wp = "Download files to current working path"
    param_proxy = "Proxy for HTTP requests"
    param_quiet = "Suppress printing information about the upload/download progress"
    param_sandbox = "Mark submission as a sandbox submission (competition hosts/admins only)"
    param_public = "Create publicly (default is private)"
    param_keep_tabular = "Do not convert tabular files to CSV (default is to convert)"
    param_dir_mode = (
        'What to do with directories: "skip" - ignore; "zip" - compressed upload; "tar" - ' "uncompressed upload"
    )
    param_delete_old_version = "Delete old versions of this dataset"
    param_force = "Skip check whether local version of file is up to date, force" " file download"
    param_upfile = (
        "File for upload (full path), or the name of the output file produced by a kernel (for code competitions)"
    )
    param_code_kernel = "Name of kernel (notebook) to submit to a code competition"
    param_code_version = 'Version of kernel to submit to a code competition, e.g. "3"'
    param_submit_wait = (
        "Wait for the submission to finish scoring. Optionally specify a timeout in seconds "
        "(0 or omit value = wait up to 12 hours, the maximum notebook runtime)"
    )
    param_submit_poll_interval = (
        "Maximum seconds between status polls while waiting (default: 60, minimum: 5). "
        "Polling starts at 5s and increases automatically"
    )
    param_submission_ref = "The numeric submission ref (printed by 'kaggle competitions submit')"
    param_submission_id = (
        "The numeric submission id (printed by 'kaggle competitions submit' or "
        "listed by 'kaggle competitions submissions <competition>')"
    )
    param_csv = "Print results in CSV format (if not set print in table format)"
    param_format = (
        "Print results in selected format (csv, table, json). For details on "
        "advanced options, see\n"
        "https://github.com/Kaggle/kaggle-cli/blob/main/docs/output_format.md"
    )
    param_page = "Page number for results paging. Page size is 20 by default"
    # NOTE: Default and max page size are set by the mid-tier code.
    param_page_size = "Number of items to show on a page. Default size is 20, " "max is 200"
    param_page_token = "Page token for results paging."
    param_search = "Term(s) to search for"
    param_mine = "Display only my items"

    # Search params
    param_search_query = "Term(s) to search for across Kaggle content"
    param_search_document_type = (
        "Restrict results to a comma-separated list of content types.\n"
        "Valid types: competition, dataset, notebook, model, user, discussion, benchmark.\n"
        "Example: --type dataset,model.\n"
        "If omitted, all CLI-supported content types (the types listed above) are searched."
    )
    param_search_mine = "Restrict the search to your own content"
    param_search_sort_by = (
        "Sort order. One of: relevance (default), hotness, votes, dateCreated, dateUpdated, totalComments, lastViewed"
    )

    # Forums params
    param_forum = (
        "Forum slug (e.g. 'getting-started', 'product-feedback').\n" 'Use "kaggle forums" to list available forums.'
    )
    param_topic_ref = (
        "Topic reference in format <forum-name>/<topic-id> or just <topic-id>.\n"
        "You can also pass <forum-name> and <topic-id> as two separate arguments."
    )
    param_unzip = "Unzip the downloaded file. Will delete the zip file when completed."
    param_untar = "Untar the downloaded file. Will delete the tar file when completed."
    param_yes = 'Sets any confirmation values to "yes" automatically. Users will not be asked to confirm.'

    # Competitions params
    param_competition = (
        'Competition URL suffix (use "kaggle competitions list" '
        "to show options)\nIf empty, the default competition "
        'will be used (use "kaggle config set competition")"'
    )
    param_competitions_host_add_user = "Kaggle user name (URL slug, e.g. 'kerneler') of the user to add as a host"
    param_competition_nonempty = 'Competition URL suffix (use "kaggle competitions list" to show ' "options)"
    param_competition_leaderboard_view = (
        "Show the top of the leaderboard.\nOnce a competition has concluded this is the final leaderboard, "
        "which is\nwhat the competition page shows by default. Pass --public for the\npublic one."
    )
    param_competition_leaderboard_download = (
        "Download entire leaderboard.\nThis is always the public leaderboard, so on a concluded competition it\n"
        "differs from --show unless --public is passed."
    )
    param_competition_leaderboard_public = (
        "Return the public leaderboard rather than the final one.\nOnly makes a difference once a competition "
        "has concluded."
    )
    param_competition_file = (
        'File name, all files downloaded if not provided\n(use "kaggle '
        'competitions files -c <competition>" to show options)'
    )
    param_competition_message = "Message describing this submission"
    param_competition_group = (
        "Search for competitions in a specific group. Default is 'general'. "
        "Valid options are 'general', 'entered', and 'inClass'"
    )
    param_competition_category = (
        "Search for competitions of a specific category. Default is 'all'. "
        "Valid options are 'all', 'featured', 'research', "
        "'recruitment', 'gettingStarted', 'masters', and 'playground'"
    )
    param_competition_sort_by = (
        "Sort list results. Default is 'latestDeadline'. Valid options are "
        "'grouped', 'prize', 'earliestDeadline', 'latestDeadline', "
        "'numberOfTeams', and 'recentlyCreated'"
    )

    # Datasets params
    param_dataset = (
        "Dataset URL suffix in format <owner>/<dataset-name> (use " '"kaggle datasets list" to show options)'
    )
    param_dataset_with_version = (
        "Dataset URL suffix in format <owner>/<dataset-name> or <owner>/<dataset-name>/<version-number> (use "
        '"kaggle datasets list" to show options)'
    )
    param_dataset_file = (
        "File name, all files downloaded if not provided\n(use " '"kaggle datasets files -d <dataset>" to show options)'
    )
    param_dataset_version_notes = "Message describing the new version"
    param_dataset_status_format = (
        "Output format. Defaults to plain text containing only the status. "
        "Use 'json' to emit a JSON object with the status and the current "
        "version number. Field selection is supported gcloud-style, e.g. "
        "'json(current_version_number)' or 'json(status,current_version_number)'."
    )
    param_dataset_upfile = (
        "Folder for upload, containing data files and a "
        "special datasets-metadata.json file "
        "(https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets_metadata.md). "
        "Defaults to current working directory"
    )
    param_dataset_sort_by = (
        "Sort list results. Default is 'hottest'. Valid options are " "'hottest', 'votes', 'updated', and 'active'"
    )
    param_dataset_size = "DEPRECATED. Please use --max-size and --min-size to filter dataset sizes."
    param_dataset_file_type = (
        "Search for datasets with a specific file type. Default is 'all'. "
        "Valid options are 'all', 'csv', 'sqlite', 'json', and "
        "'bigQuery'. Please note that bigQuery datasets cannot be downloaded"
    )
    param_dataset_license = (
        "Search for datasets with a specific license. Default is 'all'. "
        "Valid options are 'all', 'cc', 'gpl', 'odb', and 'other'"
    )
    param_dataset_tags = "Search for datasets that have specific tags. Tag list should be " "comma separated"
    param_dataset_user = "Find public datasets owned by a specific user or organization"
    param_dataset_metadata_dir = "Location to download dataset metadata to. Defaults to current working " "directory"
    param_dataset_metadata_update = "A flag to indicate whether the dataset" "metadata should be updated."
    param_dataset_maxsize = "Specify the maximum size of the dataset to return (bytes)"
    param_dataset_minsize = "Specify the minimum size of the dataset to return (bytes)"

    # Kernels params
    param_kernel = (
        'Kernel URL suffix in format <owner>/<kernel-name> or <owner>/<kernel-name>/<version> (use "kaggle '
        'kernels list" to show options)'
    )

    param_kernel_name = 'Kernel URL suffix in format <owner>/<kernel-name> (use "kaggle kernels list" to show options)'

    param_kernel_init = (
        "Create a metadata file for an existing kernel URL suffix in format "
        '<owner>/<kernel-name> (use "kaggle kernels list" to show options)'
    )
    param_kernel_upfile = (
        "Folder for upload, containing data files and a "
        "special kernel-metadata.json file "
        "(https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md). "
        "Defaults to current working directory"
    )
    param_kernel_parent = "Find children of the specified parent kernel"
    param_kernel_competition = "Find kernels for a given competition slug"
    param_kernel_dataset = "Find kernels for a given dataset slug. Format is " "{username/dataset-slug}"
    param_kernel_timeout = (
        "Limit the run time of a kernel to the given number "
        "of seconds. The global maximum time will not be "
        "exceeded."
    )
    param_kernel_user = "Find kernels created by a given username"
    # TODO(b/129357583): Pull these from the same spot as the api impl
    param_kernel_language = (
        "Specify the language the kernel is written in. Default is 'all'. "
        "Valid options are 'all', 'python', 'r', 'sqlite', and "
        "'julia'"
    )
    param_kernel_type = (
        "Specify the type of kernel. Default is 'all'. Valid " "options are 'all', 'script', and 'notebook'"
    )
    param_kernel_output_type = (
        "Search for specific kernel output types. "
        "Default is 'all'.  Valid options are 'all', "
        "'visualizations', and 'data'"
    )
    param_kernel_sort_by = (
        "Sort list results. Default is 'hotness'. Valid "
        "options are 'hotness', 'commentCount', "
        "'dateCreated', 'dateRun', 'relevance', "
        "'scoreAscending', 'scoreDescending', "
        "'viewCount', and 'voteCount'. 'relevance' "
        "is only applicable if a search term is specified."
    )
    param_kernel_pull_metadata = "Generate metadata when pulling kernel"
    param_kernel_output_file_pattern = (
        "Regex pattern to match against filenames. Only files matching the pattern will be downloaded."
    )
    param_kernel_no_run = (
        "Save a new version without running the notebook, the equivalent of Quick Save in the web UI.\n"
        "The version is created but no cell is executed. Use this when only prose, metadata or\n"
        "sources changed."
    )
    param_kernel_acc = (
        "Specify the type of accelerator to use for the kernel run (e.g. 'NvidiaTeslaT4' for GPU T4 x2 "
        "or 'TpuV5E8' for TPU v5e-8). Retired accelerators such as "
        "'NvidiaTeslaP100' are accepted but warn, since the session runs on a replacement instead."
    )
    param_kernel_logs_follow = "Stream live execution logs from the running session (like tail -f)"
    param_kernel_logs_interval = argparse.SUPPRESS  # Deprecated; live streaming is push-based.

    # Models params
    param_model = "Model URL suffix in format <owner>/<model-name>"
    param_model_sort_by = (
        "Sort list results. Default is 'hotness'. Valid options are "
        "'hotness', 'downloadCount', 'voteCount', 'notebookCount' and 'createTime'"
    )
    param_model_owner = "Find public models owned by a specific user or organization"
    param_model_downfile = (
        "Folder containing the special model-metadata.json file "
        "(https://github.com/Kaggle/kaggle-cli/blob/main/docs/models_metadata.md)."
    )
    param_model_upfile = (
        "Folder containing the special model-metadata.json file "
        "(https://github.com/Kaggle/kaggle-cli/blob/main/docs/models_metadata.md). "
        "Defaults to current working directory"
    )

    # Model Instances params
    param_model_instance = "Model variation URL suffix in format <owner>/<model-name>/<framework>/<instance-slug>"
    command_model_instances_get = "Get a model variation"
    command_model_instances_init = "Initialize metadata file for model variation creation"
    command_model_instances_files = "List files for the current version of a model variation"
    command_model_instances_list = "List variations of a model"
    command_model_instances_new = "Create a new model variation"
    param_model_instance_downfile = (
        "Folder for downloading the special model-instance-metadata.json file "
        "(https://github.com/Kaggle/kaggle-cli/blob/main/docs/models_metadata.md#model-instance). "
    )
    param_model_instance_upfile = (
        "Folder for upload, containing data files and a "
        "special model-instance-metadata.json file "
        "(https://github.com/Kaggle/kaggle-cli/blob/main/docs/models_metadata.md#model-instance). "
        "Defaults to current working directory"
    )
    command_model_instances_delete = "Delete a model variation"
    command_model_instances_update = "Update a model variation"

    # Model Instance Versions params
    param_model_instance_version = "Model variation version URL suffix in format <owner>/<model-name>/<framework>/<variation-slug>/<version-number>"

    # Model Instance Versions params
    command_model_instance_versions_new = "Create a new model variation version"
    param_model_instance_version_upfile = "Folder for upload. Defaults to current working directory"
    command_model_instance_versions_delete = "Delete a model variation version"
    command_model_instance_versions_download = "Download model variation version files"
    command_model_instance_versions_files = "List model variation version files"
    command_model_instance_versions_list = "List model variation versions"
    param_model_instance_version_notes = "Version notes to record for the new model variation version"

    # Benchmarks params
    param_benchmarks_env_file = "File to write environment variables to (default: .env)"
    param_benchmarks_example_file = "File to write the example benchmark task to (default: example_task.py)"
    param_benchmark = "Benchmark URL suffix in format <owner>/<benchmark-name>"
    param_benchmarks_task = "Task name (normalized to a URL-safe slug, e.g. 'my_task' or 'My Task' becomes 'my-task')."
    param_benchmarks_file = "Path to the source Python file defining the task"
    param_benchmarks_name_regex = "Filter task names by regular expression"
    param_benchmarks_model = "Model slug to filter by or run against (repeat for multiple: -m model1 -m model2)"
    param_benchmarks_wait = (
        "Wait for runs to complete. Optionally specify a timeout in seconds (0 or omit value = wait indefinitely)"
    )
    param_benchmarks_output = "Directory to download output files into"
    param_benchmarks_poll_interval = (
        "Maximum seconds between status polls (default: 60). Polling starts at 5s and increases automatically"
    )
    param_benchmarks_verbose = "Enable verbose polling logs"
    param_benchmarks_status = "Filter tasks by creation status. " "Valid values: queued, running, completed, errored"
    param_benchmarks_list_page_size = "Tasks per page in the interactive pager (default: 20)"
    param_benchmarks_list_all = "Print every task at once and skip the interactive pager"
    param_benchmarks_force = "Force re-download, replacing existing output directories."
    param_benchmarks_include_source = "Also download the kernel session's source notebooks."
    param_benchmarks_task_version = "Task version number (defaults to the latest version)"
    param_benchmarks_trajectories_no_extract = (
        "Keep the downloaded trajectories.zip instead of extracting it into the trajectories/ directory."
    )
    param_benchmarks_kaggle_dataset = (
        "Kaggle dataset to attach (format: owner/dataset-slug, repeat for multiple: -d ds1 -d ds2). "
        "The latest published version is used. "
        "Omitting this on a re-push detaches previously-attached datasets."
    )
    param_benchmarks_no_publish_backing_notebook = "Do not publish the backing notebook (it is published by default)."
    param_benchmarks_leaderboard_view = "Show the leaderboard"
    param_benchmarks_leaderboard_download = "Download leaderboard"
    param_benchmarks_leaderboard_version = "Benchmark version"

    # Files params
    param_files_upload_inbox_path = "Virtual path on the server where the uploaded files will be stored"
    param_files_upload_local_paths = (
        "List of local filesystem paths. Each path creates a separate file on the server. "
        "Directories are uploaded as zip archives by default (e.g., a directory called "
        '"data" will be uploaded as "data.zip")'
    )
    param_files_upload_no_compress = "Whether to compress directories (zip) or not (tar)"
    param_files_upload_no_resume = "Whether to skip resumable uploads."

    # Config params
    param_config_name = "Name of the configuration parameter\n(one of " "competition, path, proxy)"
    param_config_value = (
        ("Value of the configuration parameter, valid values " "depending on name\n- competition: ")
        + param_competition_nonempty
        + "\n- path: "
        + param_downfolder
        + "\n- proxy: "
        + param_proxy
    )


if __name__ == "__main__":
    main()
