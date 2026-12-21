# coding=utf-8
import inspect
import sys
from unittest.mock import MagicMock

import pytest


def test_competitions_list_parser_default_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "list"])
    assert func.__name__ == "competitions_list_cli"
    assert kwargs.get("group") is None
    assert kwargs.get("category") is None
    assert kwargs.get("sort_by") is None
    assert kwargs.get("page") == -1
    assert kwargs.get("search") is None
    assert kwargs.get("csv_display") is False
    assert kwargs.get("page_size") is None
    assert kwargs.get("page_token") is None
    assert kwargs.get("output_format") is None


def test_competitions_list_parser_with_flags_succeeds(parser):
    func, kwargs = parser.dispatch(
        [
            "competitions",
            "list",
            "--group",
            "entered",
            "--category",
            "featured",
            "--sort-by",
            "prize",
            "--page",
            "3",
            "--search",
            "test",
            "--csv",
            "--page-size",
            "50",
        ]
    )
    assert func.__name__ == "competitions_list_cli"
    assert kwargs["group"] == "entered"
    assert kwargs["category"] == "featured"
    assert kwargs["sort_by"] == "prize"
    assert kwargs["page"] == 3
    assert kwargs["search"] == "test"
    assert kwargs["csv_display"] is True
    assert kwargs["page_size"] == 50
    assert kwargs.get("page_token") is None
    assert kwargs.get("output_format") is None


def test_competitions_list_parser_with_page_token_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "list", "--page-token", "token123", "--format", "json"])
    assert func.__name__ == "competitions_list_cli"
    assert kwargs["page_token"] == "token123"
    assert kwargs["output_format"] == "json"
    assert kwargs["csv_display"] is False
    assert kwargs["page"] == -1


def test_competitions_files_parser_default_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "files"])
    assert func.__name__ == "competition_list_files_cli"
    assert kwargs.get("competition") is None
    assert kwargs.get("competition_opt") is None
    assert kwargs.get("csv_display") is False
    assert kwargs.get("output_format") is None
    assert kwargs.get("quiet") is False
    assert kwargs.get("page_token") is None
    assert kwargs.get("page_size") == 20


def test_competitions_files_parser_with_flags_succeeds(parser):
    func, kwargs = parser.dispatch(
        [
            "competitions",
            "files",
            "my-competition",
            "--quiet",
            "--page-size",
            "50",
            "--page-token",
            "tok",
        ]
    )
    assert func.__name__ == "competition_list_files_cli"
    assert kwargs["competition"] == "my-competition"
    assert kwargs["quiet"] is True
    assert kwargs["page_size"] == 50
    assert kwargs["page_token"] == "tok"


def test_competitions_download_parser_default_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "download"])
    assert func.__name__ == "competition_download_cli"
    assert kwargs.get("competition") is None
    assert kwargs.get("file_name") is None
    assert kwargs.get("path") is None
    assert kwargs.get("unzip") is False
    assert kwargs.get("force") is False
    assert kwargs.get("quiet") is False


def test_competitions_download_parser_with_flags_succeeds(parser):
    func, kwargs = parser.dispatch(
        [
            "competitions",
            "download",
            "my-competition",
            "-f",
            "file.csv",
            "-p",
            "/tmp/download",
            "--unzip",
            "--force",
            "--quiet",
        ]
    )
    assert func.__name__ == "competition_download_cli"
    assert kwargs["competition"] == "my-competition"
    assert kwargs["file_name"] == "file.csv"
    assert kwargs["path"] == "/tmp/download"
    assert kwargs["unzip"] is True
    assert kwargs["force"] is True
    assert kwargs["quiet"] is True


def test_competitions_download_parser_wp_flag_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "download", "-w"])
    assert kwargs["path"] == "."


def test_competitions_submit_parser_missing_message_fails(parser):
    with pytest.raises(SystemExit):
        parser.dispatch(["competitions", "submit", "my-comp", "-f", "sub.csv"])


def test_competitions_submit_parser_succeeds(parser):
    func, kwargs = parser.dispatch(
        [
            "competitions",
            "submit",
            "my-comp",
            "-f",
            "sub.csv",
            "-m",
            "my message",
            "--sandbox",
        ]
    )
    assert func.__name__ == "competition_submit_cli"
    assert kwargs["competition"] == "my-comp"
    assert kwargs["file_name"] == "sub.csv"
    assert kwargs["message"] == "my message"
    assert kwargs["sandbox"] is True
    assert kwargs.get("kernel") is None
    assert kwargs.get("version") is None


def test_competitions_submissions_parser_default_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "submissions"])
    assert func.__name__ == "competition_submissions_cli"
    assert kwargs.get("competition") is None
    assert kwargs.get("csv_display") is False
    assert kwargs.get("page_size") is None
    assert kwargs.get("page_token") is None


def test_competitions_submissions_parser_with_flags_succeeds(parser):
    func, kwargs = parser.dispatch(
        ["competitions", "submissions", "my-comp", "--page-size", "10", "--page-token", "abc", "--csv"]
    )
    assert func.__name__ == "competition_submissions_cli"
    assert kwargs["competition"] == "my-comp"
    assert kwargs["page_size"] == 10
    assert kwargs["page_token"] == "abc"
    assert kwargs["csv_display"] is True


def test_competitions_leaderboard_parser_default_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "leaderboard"])
    assert func.__name__ == "competition_leaderboard_cli"
    assert kwargs.get("competition") is None
    assert kwargs.get("view") is False
    assert kwargs.get("download") is False
    assert kwargs.get("path") is None


def test_competitions_leaderboard_parser_with_flags_succeeds(parser):
    func, kwargs = parser.dispatch(
        ["competitions", "leaderboard", "my-comp", "--show", "--download", "-p", "/tmp/lead"]
    )
    assert func.__name__ == "competition_leaderboard_cli"
    assert kwargs["competition"] == "my-comp"
    assert kwargs["view"] is True
    assert kwargs["download"] is True
    assert kwargs["path"] == "/tmp/lead"
    assert kwargs["public"] is False


def test_competitions_leaderboard_parser_with_public_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "leaderboard", "my-comp", "--show", "--public"])
    assert func.__name__ == "competition_leaderboard_cli"
    assert kwargs["view"] is True
    assert kwargs["public"] is True


def test_competitions_team_submissions_parser_missing_team_id_fails(parser):
    with pytest.raises(SystemExit):
        parser.dispatch(["competitions", "team-submissions"])


def test_competitions_team_submissions_parser_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "team-submissions", "12345"])
    assert func.__name__ == "competition_team_submissions_cli"
    assert kwargs["team_id"] == 12345


def test_competitions_submission_limits_positional_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "submission-limits", "my-comp", "--json"])
    assert func.__name__ == "competition_get_submission_limits_cli"
    assert kwargs["competition"] == "my-comp"
    assert kwargs["json_output"] is True


def test_competitions_submission_limits_dash_c_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "submission-limits", "-c", "my-comp"])
    assert func.__name__ == "competition_get_submission_limits_cli"
    assert kwargs["competition"] is None
    assert kwargs["competition_opt"] == "my-comp"
    assert kwargs["json_output"] is False


def test_competitions_submission_download_positional_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "submission-download", "12345", "-p", "/tmp/out", "-o"])
    assert func.__name__ == "competition_download_submission_cli"
    assert kwargs["submission_id"] == 12345
    assert kwargs["path"] == "/tmp/out"
    assert kwargs["force"] is True


def test_competitions_submission_download_dash_i_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "submission-download", "-i", "12345"])
    assert func.__name__ == "competition_download_submission_cli"
    assert kwargs["submission_id"] is None
    assert kwargs["submission_id_opt"] == 12345
    assert kwargs["force"] is False


def test_competitions_submission_download_non_int_fails(parser):
    with pytest.raises(SystemExit):
        parser.dispatch(["competitions", "submission-download", "not-a-number"])


def test_competitions_episodes_parser_missing_sub_id_fails(parser):
    with pytest.raises(SystemExit):
        parser.dispatch(["competitions", "episodes"])


def test_competitions_episodes_parser_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "episodes", "123", "--csv"])
    assert func.__name__ == "competition_list_episodes_cli"
    assert kwargs["submission_id"] == 123
    assert kwargs["csv_display"] is True


def test_competitions_replay_parser_missing_episode_id_fails(parser):
    with pytest.raises(SystemExit):
        parser.dispatch(["competitions", "replay"])


def test_competitions_replay_parser_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "replay", "456", "-p", "/tmp/replay"])
    assert func.__name__ == "competition_episode_replay_cli"
    assert kwargs["episode_id"] == 456
    assert kwargs["path"] == "/tmp/replay"


def test_competitions_logs_parser_missing_args_fails(parser):
    with pytest.raises(SystemExit):
        parser.dispatch(["competitions", "logs"])
    with pytest.raises(SystemExit):
        parser.dispatch(["competitions", "logs", "456"])


def test_competitions_logs_parser_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "logs", "456", "1", "-p", "/tmp/logs"])
    assert func.__name__ == "competition_episode_agent_logs_cli"
    assert kwargs["episode_id"] == 456
    assert kwargs["agent_index"] == 1
    assert kwargs["path"] == "/tmp/logs"


def _dispatch_pages(parser, argv):
    # main() calls func(**kwargs), so the parsed kwargs must fit the handler's
    # signature. bind() raises TypeError for any key the handler does not take,
    # e.g. a `list`-only option leaking into `create`/`update`/`delete`.
    func, kwargs = parser.dispatch(argv)
    inspect.signature(func).bind(**kwargs)
    return func, kwargs


def test_competitions_pages_default_list_succeeds(parser):
    func, kwargs = _dispatch_pages(parser, ["competitions", "pages", "-c", "my-comp"])
    assert func.__name__ == "competition_list_pages_cli"
    assert kwargs.get("competition") is None
    assert kwargs["competition_opt"] == "my-comp"
    assert kwargs["content"] is False
    assert kwargs["page_name"] is None


def test_competitions_pages_list_succeeds(parser):
    func, kwargs = _dispatch_pages(
        parser,
        [
            "competitions",
            "pages",
            "list",
            "-c",
            "my-comp",
            "--content",
            "--page-name",
            "rules",
        ],
    )
    assert func.__name__ == "competition_list_pages_cli"
    assert kwargs.get("competition") is None
    assert kwargs["competition_opt"] == "my-comp"
    assert kwargs["content"] is True
    assert kwargs["page_name"] == "rules"


def test_competitions_pages_create_succeeds(parser):
    func, kwargs = _dispatch_pages(
        parser,
        [
            "competitions",
            "pages",
            "create",
            "-c",
            "my-comp",
            "--page-name",
            "rules",
            "-f",
            "rules.html",
            "--mime-type",
            "text/html",
            "--post-title",
            "Rules",
            "--publish",
        ],
    )
    assert func.__name__ == "competition_create_page_cli"
    assert kwargs.get("competition") is None
    assert kwargs["competition_opt"] == "my-comp"
    assert kwargs["page_name"] == "rules"
    assert kwargs["file_path"] == "rules.html"
    assert kwargs["mime_type"] == "text/html"
    assert kwargs["post_title"] == "Rules"
    assert kwargs["publish"] is True


def test_competitions_pages_update_succeeds(parser):
    func, kwargs = _dispatch_pages(
        parser,
        [
            "competitions",
            "pages",
            "update",
            "-c",
            "my-comp",
            "--page-name",
            "rules",
            "-f",
            "new_rules.html",
            "--new-name",
            "new-rules",
            "--publish",
        ],
    )
    assert func.__name__ == "competition_update_page_cli"
    assert kwargs.get("competition") is None
    assert kwargs["competition_opt"] == "my-comp"
    assert kwargs["page_name"] == "rules"
    assert kwargs["file_path"] == "new_rules.html"
    assert kwargs["new_name"] == "new-rules"
    assert kwargs["publish"] is True
    assert kwargs.get("unpublish") is False


def test_competitions_pages_delete_succeeds(parser):
    func, kwargs = _dispatch_pages(
        parser, ["competitions", "pages", "delete", "-c", "my-comp", "--page-name", "rules", "--yes", "--quiet"]
    )
    assert func.__name__ == "competition_delete_page_cli"
    assert kwargs.get("competition") is None
    assert kwargs["competition_opt"] == "my-comp"
    assert kwargs["page_name"] == "rules"
    assert kwargs["no_confirm"] is True
    assert kwargs["quiet"] is True


def test_competitions_pages_bare_competition_positional_succeeds(parser):
    # `pages <competition>` with no subcommand must default to `list`.
    # Previously this failed with "invalid choice: '<competition>'" because the
    # competition positional collided with the {list,create,...} subcommands.
    func, kwargs = _dispatch_pages(parser, ["competitions", "pages", "my-comp"])
    assert func.__name__ == "competition_list_pages_cli"
    assert kwargs["competition"] == "my-comp"
    assert kwargs.get("competition_opt") is None
    assert kwargs["content"] is False
    assert kwargs["page_name"] is None


def test_competitions_pages_bare_competition_with_option_succeeds(parser):
    # An option before the bare competition must still route to `list`.
    func, kwargs = _dispatch_pages(parser, ["competitions", "pages", "--content", "--page-name", "rules", "my-comp"])
    assert func.__name__ == "competition_list_pages_cli"
    assert kwargs["competition"] == "my-comp"
    assert kwargs["content"] is True
    assert kwargs["page_name"] == "rules"


def test_competitions_pages_no_args_defaults_to_list(parser):
    func, kwargs = _dispatch_pages(parser, ["competitions", "pages"])
    assert func.__name__ == "competition_list_pages_cli"
    assert kwargs.get("competition") is None
    assert kwargs.get("competition_opt") is None


def test_competitions_pages_list_positional_succeeds(parser):
    func, kwargs = _dispatch_pages(parser, ["competitions", "pages", "list", "my-comp", "--content"])
    assert func.__name__ == "competition_list_pages_cli"
    assert kwargs["competition"] == "my-comp"
    assert kwargs.get("competition_opt") is None
    assert kwargs["content"] is True


def test_competitions_pages_create_positional_succeeds(parser):
    func, kwargs = _dispatch_pages(
        parser,
        [
            "competitions",
            "pages",
            "create",
            "my-comp",
            "--page-name",
            "rules",
            "-f",
            "rules.html",
        ],
    )
    assert func.__name__ == "competition_create_page_cli"
    assert kwargs["competition"] == "my-comp"
    assert kwargs.get("competition_opt") is None
    assert kwargs["page_name"] == "rules"
    assert kwargs["file_path"] == "rules.html"


def test_competitions_pages_update_positional_succeeds(parser):
    func, kwargs = _dispatch_pages(
        parser, ["competitions", "pages", "update", "my-comp", "--page-name", "rules", "-f", "new.html"]
    )
    assert func.__name__ == "competition_update_page_cli"
    assert kwargs["competition"] == "my-comp"
    assert kwargs.get("competition_opt") is None
    assert kwargs["page_name"] == "rules"
    assert kwargs["file_path"] == "new.html"


def test_competitions_pages_delete_positional_succeeds(parser):
    func, kwargs = _dispatch_pages(
        parser, ["competitions", "pages", "delete", "my-comp", "--page-name", "rules", "--yes"]
    )
    assert func.__name__ == "competition_delete_page_cli"
    assert kwargs["competition"] == "my-comp"
    assert kwargs.get("competition_opt") is None
    assert kwargs["page_name"] == "rules"
    assert kwargs["no_confirm"] is True


def test_competitions_pages_shared_options_before_subcommand_succeed(parser):
    # Options that the chosen subcommand also accepts carry over when given
    # before it, and nothing `list`-only leaks into the handler's kwargs.
    func, kwargs = _dispatch_pages(
        parser, ["competitions", "pages", "-q", "-c", "my-comp", "delete", "--page-name", "rules", "--yes"]
    )
    assert func.__name__ == "competition_delete_page_cli"
    assert kwargs["competition_opt"] == "my-comp"
    assert kwargs["quiet"] is True
    assert "csv_display" not in kwargs
    assert "output_format" not in kwargs
    assert "content" not in kwargs


@pytest.mark.parametrize(
    "argv, expected",
    [
        (["--csv", "my-comp"], {"csv_display": True, "output_format": None}),
        (["--format", "json", "my-comp"], {"csv_display": False, "output_format": "json"}),
        (["my-comp", "--format", "json"], {"csv_display": False, "output_format": "json"}),
    ],
)
def test_competitions_pages_output_option_before_competition_succeeds(parser, argv, expected):
    func, kwargs = _dispatch_pages(parser, ["competitions", "pages", *argv])
    assert func.__name__ == "competition_list_pages_cli"
    assert kwargs["competition"] == "my-comp"
    for key, value in expected.items():
        assert kwargs[key] == value


@pytest.mark.parametrize(
    "argv, option, subcommand",
    [
        (["--content", "create", "my-comp", "--page-name", "rules", "-f", "rules.html"], "--content", "create"),
        (["--csv", "update", "my-comp", "--page-name", "rules"], "--csv", "update"),
        (["--format", "json", "delete", "my-comp", "--page-name", "rules", "--yes"], "--format", "delete"),
    ],
)
def test_competitions_pages_list_only_option_before_other_subcommand_fails(parser, capsys, argv, option, subcommand):
    # `--content`, `-v/--csv` and `--format` only apply to `list`.
    with pytest.raises(SystemExit) as exc_info:
        parser.dispatch(["competitions", "pages", *argv])
    assert exc_info.value.code == 2
    assert f"argument {option}: not allowed with subcommand '{subcommand}'" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["--csv", "my-comp", "--format", "json"],
        ["--format", "json", "my-comp", "--csv"],
        ["--csv", "list", "my-comp", "--format", "json"],
    ],
)
def test_competitions_pages_csv_and_format_split_across_competition_fails(parser, capsys, argv):
    # -v/--csv and --format are mutually exclusive even when one is given on
    # `pages` and the other after the competition (or after `list`).
    with pytest.raises(SystemExit) as exc_info:
        parser.dispatch(["competitions", "pages", *argv])
    assert exc_info.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


@pytest.fixture
def main_api(monkeypatch, api):
    import kaggle
    import kaggle.cli

    monkeypatch.setattr(kaggle, "api", api)
    monkeypatch.setattr(kaggle.cli, "api", api)
    return api


@pytest.mark.parametrize(
    "argv, api_method, return_value",
    [
        (["my-comp"], "competition_list_pages", []),
        (["list", "my-comp", "--content"], "competition_list_pages", []),
        (["create", "my-comp", "--page-name", "rules", "-f", "rules.html"], "competition_create_page", MagicMock()),
        (["update", "my-comp", "--page-name", "rules", "-f", "rules.html"], "competition_update_page", MagicMock()),
        (["delete", "my-comp", "--page-name", "rules", "--yes"], "competition_delete_page", True),
        (["-q", "delete", "my-comp", "--page-name", "rules", "--yes"], "competition_delete_page", True),
    ],
)
def test_competitions_pages_main_reaches_api(monkeypatch, capsys, main_api, argv, api_method, return_value):
    # End to end through cli.main(): the parsed kwargs reach the real *_cli
    # handler, which calls the (mocked) API method. Any TypeError from leaked
    # kwargs is caught by main(), printed to stderr and turned into exit(1).
    from kaggle.cli import main

    api_call = MagicMock(return_value=return_value)
    monkeypatch.setattr(main_api, api_method, api_call)
    monkeypatch.setattr(sys, "argv", ["kaggle", "competitions", "pages", *argv])

    main()

    assert capsys.readouterr().err == ""
    api_call.assert_called_once()
    assert "my-comp" in api_call.call_args.args + tuple(api_call.call_args.kwargs.values())


def test_competitions_hosts_dash_c_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "hosts", "-c", "my-comp"])
    assert func.__name__ == "competition_list_hosts_cli"
    assert kwargs.get("competition") is None
    assert kwargs["competition_opt"] == "my-comp"


def test_competitions_hosts_positional_succeeds(parser):
    # `hosts` is a flat parser (used to be a subcommand group, but argparse
    # can't disambiguate a parent positional from a subcommand token).
    func, kwargs = parser.dispatch(["competitions", "hosts", "my-comp"])
    assert func.__name__ == "competition_list_hosts_cli"
    assert kwargs["competition"] == "my-comp"


def test_competitions_host_add_missing_user_fails(parser):
    with pytest.raises(SystemExit):
        parser.dispatch(["competitions", "host-add", "my-comp"])


def test_competitions_host_add_positional_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "host-add", "my-comp", "-u", "alice"])
    assert func.__name__ == "competition_add_host_cli"
    assert kwargs["competition"] == "my-comp"
    assert kwargs["user_name"] == "alice"
    assert kwargs["no_confirm"] is False


def test_competitions_host_add_dash_c_and_yes_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "host-add", "-c", "my-comp", "--user", "alice", "-y"])
    assert func.__name__ == "competition_add_host_cli"
    assert kwargs.get("competition") is None
    assert kwargs["competition_opt"] == "my-comp"
    assert kwargs["user_name"] == "alice"
    assert kwargs["no_confirm"] is True


def test_competitions_data_update_missing_args_fails(parser):
    with pytest.raises(SystemExit):
        parser.dispatch(["competitions", "data", "update", "my-comp"])


def test_competitions_data_update_succeeds(parser):
    func, kwargs = parser.dispatch(
        [
            "competitions",
            "data",
            "update",
            "my-comp",
            "-p",
            "/path/to/data",
            "-m",
            "update msg",
            "--rerun",
            "--include-hidden",
        ]
    )
    assert func.__name__ == "competition_data_update_cli"
    assert kwargs["competition"] == "my-comp"
    assert kwargs["path"] == "/path/to/data"
    assert kwargs["version_notes"] == "update msg"
    assert kwargs["rerun"] is True
    assert kwargs["include_hidden"] is True
    assert kwargs.get("ignore_patterns") is None


def test_competitions_data_update_with_ignore_patterns_succeeds(parser):
    func, kwargs = parser.dispatch(
        [
            "competitions",
            "data",
            "update",
            "my-comp",
            "-p",
            "/path/to/data",
            "-m",
            "update msg",
            "--ignore-patterns",
            "*.tmp",
            "--ignore-patterns",
            "temp/",
        ]
    )
    assert func.__name__ == "competition_data_update_cli"
    assert kwargs["competition"] == "my-comp"
    assert kwargs["path"] == "/path/to/data"
    assert kwargs["version_notes"] == "update msg"
    assert kwargs["ignore_patterns"] == ["*.tmp", "temp/"]


def test_competitions_settings_get_succeeds(parser):

    func, kwargs = parser.dispatch(["competitions", "settings", "get", "my-comp", "--json"])
    assert func.__name__ == "competition_get_settings_cli"
    assert kwargs["competition"] == "my-comp"
    assert kwargs["json_output"] is True


def test_competitions_settings_update_missing_file_fails(parser):
    with pytest.raises(SystemExit):
        parser.dispatch(["competitions", "settings", "update", "my-comp"])


def test_competitions_settings_update_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "settings", "update", "my-comp", "-f", "settings.json", "--json"])
    assert func.__name__ == "competition_update_settings_cli"
    assert kwargs["competition"] == "my-comp"
    assert kwargs["file_path"] == "settings.json"
    assert kwargs["json_output"] is True


def test_competitions_solution_create_missing_path_fails(parser):
    with pytest.raises(SystemExit):
        parser.dispatch(["competitions", "solution", "create", "my-comp"])


def test_competitions_solution_create_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "solution", "create", "my-comp", "-p", "/tmp/sol.csv", "-q"])
    assert func.__name__ == "competition_create_solution_cli"
    assert kwargs["competition"] == "my-comp"
    assert kwargs["path"] == "/tmp/sol.csv"
    assert kwargs["quiet"] is True


def test_competitions_solution_create_with_dash_c_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "solution", "create", "-c", "my-comp", "-p", "/tmp/sol.csv"])
    assert func.__name__ == "competition_create_solution_cli"
    assert kwargs["competition"] is None
    assert kwargs["competition_opt"] == "my-comp"
    assert kwargs["path"] == "/tmp/sol.csv"


def test_competitions_solution_status_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "solution", "status", "my-comp", "--json"])
    assert func.__name__ == "competition_get_solution_status_cli"
    assert kwargs["competition"] == "my-comp"
    assert kwargs["json_output"] is True


def test_competitions_solution_status_default_no_json_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "solution", "status", "my-comp"])
    assert func.__name__ == "competition_get_solution_status_cli"
    assert kwargs["competition"] == "my-comp"
    assert kwargs["json_output"] is False


def test_competitions_launch_parser_default_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "launch", "my-comp"])
    assert func.__name__ == "competition_launch_cli"
    assert kwargs["competition"] == "my-comp"
    assert kwargs.get("at") is None


def test_competitions_launch_parser_with_flags_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "launch", "my-comp", "--at", "2027-01-01T00:00:00Z"])
    assert func.__name__ == "competition_launch_cli"
    assert kwargs["competition"] == "my-comp"
    assert kwargs["at"] == "2027-01-01T00:00:00Z"


def test_competitions_init_parser_default_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "init"])
    assert func.__name__ == "competition_initialize_cli"
    assert kwargs.get("folder") is None


def test_competitions_init_parser_with_folder_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "init", "my-folder"])
    assert func.__name__ == "competition_initialize_cli"
    assert kwargs["folder"] == "my-folder"


def test_competitions_create_parser_default_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "create"])
    assert func.__name__ == "competition_create_new_cli"
    assert kwargs.get("folder") is None


def test_competitions_create_parser_with_path_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "create", "-p", "my-path"])
    assert func.__name__ == "competition_create_new_cli"
    assert kwargs["folder"] == "my-path"


def test_competitions_topics_default_list_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "topics"])
    assert func.__name__ == "competition_list_topics_cli"
    assert kwargs.get("competition") is None
    assert kwargs.get("sort_by") is None


def test_competitions_topics_list_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "topics", "list", "my-comp", "--sort-by", "new"])
    assert func.__name__ == "competition_list_topics_cli"
    assert kwargs["competition"] == "my-comp"
    assert kwargs["sort_by"] == "new"


def test_competitions_topics_show_missing_topic_ref_fails(parser):
    with pytest.raises(SystemExit):
        parser.dispatch(["competitions", "topics", "show"])


def test_competitions_topics_show_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "topics", "show", "topic-ref-url"])
    assert func.__name__ == "forums_topic_show_cli"
    assert kwargs["topic_ref"] == "topic-ref-url"
    assert kwargs.get("topic_id_arg") is None


def test_competitions_topics_show_two_args_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "topics", "show", "my-comp", "12345"])
    assert func.__name__ == "forums_topic_show_cli"
    assert kwargs["topic_ref"] == "my-comp"
    assert kwargs["topic_id_arg"] == 12345


def test_competitions_topic_messages_parser_default_succeeds(parser):
    func, kwargs = parser.dispatch(["competitions", "topic-messages"])
    assert func.__name__ == "competition_list_topic_messages_cli"
    assert kwargs.get("competition") is None
    assert kwargs.get("topic_id") is None
    assert kwargs.get("sort_by") is None
    assert kwargs.get("page_size") is None


def test_competitions_topic_messages_parser_with_flags_succeeds(parser):
    func, kwargs = parser.dispatch(
        [
            "competitions",
            "topic-messages",
            "my-comp",
            "123",
            "--sort-by",
            "top",
            "--page-size",
            "10",
            "--csv",
        ]
    )
    assert func.__name__ == "competition_list_topic_messages_cli"
    assert kwargs["competition"] == "my-comp"
    assert kwargs["topic_id"] == 123
    assert kwargs["sort_by"] == "top"
    assert kwargs["page_size"] == 10
    assert kwargs["csv_display"] is True
