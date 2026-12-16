# Competitions CLI Reference

Use `kaggle competitions` or alias `kaggle c` to discover competitions, inspect
and download competition files, submit predictions or code-kernel output, inspect
submissions and leaderboards, browse discussion topics, and host competitions.

## Prerequisites

- Python 3.11+ with the `kaggle` package installed.
- Kaggle credentials for most commands. Some file listing/download flows may
  work logged out when the competition permits public access.
- For commands that omit `<COMPETITION>`, set a default with:

```bash
kaggle config set -n competition -v titanic
```

## Command Hierarchy

```text
kaggle competitions (alias: kaggle c)
├── list
├── files
├── download
├── submit
├── submissions
├── submission
├── submission-limits
├── submission-download
├── leaderboard
├── team-submissions
├── episodes
├── replay
├── logs
├── pages {list, create, update, delete}
├── init
├── create
├── hosts
├── host-add
├── data {update}
├── settings {get, update}
├── solution {create, status}
├── launch
├── topics
│   ├── list
│   └── show
└── topic-messages
```

## `kaggle competitions list`

Lists available competitions.

**Usage:**

```bash
kaggle competitions list [options]
```

**Options:**

- `--group <GROUP>`: Competition group.
- `--category <CATEGORY>`: Competition category.
- `--sort-by <SORT>`: Sort order.
- `-p, --page <PAGE>`: Page number.
- `--page-size <SIZE>`: Number of items on a page.
- `--page-token <TOKEN>`: Page token.
- `-s, --search <TERM>`: Search text.
- `-v, --csv`: Print CSV instead of table.
- `--format`: Output format (`csv`, `table`, `json`, or field projection).

**Output columns:** `ref`, `deadline`, `category`, `reward`, `teamCount`, `userHasEntered`, `userRank`

`userRank` is your public leaderboard position when entered. It is `0` when not entered or when no public rank is available yet.

**Examples:**

```bash
kaggle competitions list
kaggle competitions list --category gettingStarted --sort-by latestDeadline
kaggle competitions list --group entered -v
kaggle c list -s titanic -v
```

**Purpose:** Find competition slugs to use with other commands. Use `--group entered` to see your rank across joined competitions.

## `kaggle competitions files`

Lists data files for a competition.

**Usage:**

```bash
kaggle competitions files [COMPETITION] [options]
```

**Arguments:**

- `[COMPETITION]`: Competition URL suffix. Uses configured default when omitted.

**Options:**

- `--page-token <TOKEN>`: Page token.
- `--page-size <SIZE>`: Page size, default 20.
- `-v, --csv`: Print CSV.
- `-q, --quiet`: Suppress extra output.

**Examples:**

```bash
kaggle competitions files titanic
kaggle c files titanic --page-size 3 -v -q
```

**Purpose:** Inspect available files before downloading.

## `kaggle competitions download`

Downloads one or all competition data files.

**Usage:**

```bash
kaggle competitions download [COMPETITION] [options]
```

**Options:**

- `-f, --file <NAME>`: Download one file. Downloads all files when omitted. A file inside a folder, such as `train/labels.csv`, keeps that folder under `--path`.
- `-p, --path <PATH>`: Download directory.
- `-w, --wp`: Download to current working path.
- `--unzip`: Unzip the downloaded archive and delete the zip.
- `-o, --force`: Force download even if local file looks current.
- `-q, --quiet`: Suppress progress output.

**Examples:**

```bash
kaggle competitions download titanic
kaggle competitions download titanic -p data --unzip
kaggle competitions download titanic -f train.csv -p data
kaggle competitions download rsna-intracranial-aneurysm-detection -f kaggle_evaluation/rsna_gateway.py -p data
kaggle c download -w -o -q
```

**Purpose:** Retrieve competition data for local training or analysis.

## `kaggle competitions submission-limits`

Check how many submissions you can make before uploading a file. The result
includes today's count, the lifetime count, and the number still allowed today.
A lifetime cap can reduce the remaining allowance.

```bash
kaggle competitions submission-limits titanic
kaggle c submission-limits titanic --json
```

Omit the competition to use the configured default. Use `--json` in scripts.

## `kaggle competitions submit`

Creates a competition submission from a local file or a kernel output file.

**Usage:**

```bash
kaggle competitions submit [COMPETITION] -m <MESSAGE> [options]
```

**Options:**

- `-f, --file <FILE>`: Local submission file, or output file name for code competitions.
- `-k, --kernel <KERNEL>`: Kernel name for code competition submissions.
- `-m, --message <MESSAGE>`: Required submission description.
- `-v, --version <VERSION>`: Kernel version for code competitions.
- `--sandbox`: Mark as sandbox submission for competition hosts/admins.
- `--wait [SECONDS]`: Wait for the submission to finish scoring and print the public score. `0` or no value waits up to 12 hours (the maximum notebook runtime); a positive value is a timeout in seconds. Exits non-zero on scoring failure or timeout.
- `--poll-interval <SECONDS>`: Max seconds between status polls while waiting (default 60, minimum 5; starts at 5s, backs off).
- `-q, --quiet`: Suppress progress output.

**Examples:**

```bash
kaggle competitions submit titanic -f submission.csv -m "baseline"
kaggle c submit lux-ai -k user/agent -f submission.tar.gz -m "agent run" -v 3
kaggle competitions submit titanic -f submission.csv -m "CI run" --wait 600
```

**Purpose:** Submit predictions or code-kernel output to a competition.

**Notes:** On success the command prints `Submission ref: <ref>`; use it with
`kaggle competitions submission <ref>`. `--sandbox` is intended for competition
hosts/admins. For code competitions, supply the kernel (`-k`), its version
(`-v`), and the output file name (`-f`) together.

## `kaggle competitions submission`

Shows the status and score of a single submission by its numeric ref, and the reason when it failed to score.

**Usage:**

```bash
kaggle competitions submission <SUBMISSION_REF>
```

**Examples:**

```bash
kaggle competitions submission 12345678
```

**Purpose:** Check whether a submission has finished scoring and read its public
score (e.g. after submitting without `--wait`, or when polling from a script), or
find out why it failed.

## `kaggle competitions submissions`

Shows your submissions for a competition.

**Usage:**

```bash
kaggle competitions submissions [COMPETITION] [options]
```

**Options:**

- `--page-size <SIZE>`: Page size (max 200).
- `--page-token <TOKEN>`: Page token. Printed as `Next Page Token = <TOKEN>` when there are more submissions, on stderr with `-v` or `--format csv`/`json`.
- `-v, --csv`: Print CSV.
- `-q, --quiet`: Suppress extra output.

**Examples:**

```bash
kaggle competitions submissions titanic -v
kaggle competitions submissions titanic --page-token <TOKEN>
```

**Purpose:** Review submission status and scores.

## `kaggle competitions submission-download`

Download a submitted file by its numeric submission ref. Find the ref in the
output of `competitions submit` or `competitions submissions`.

```bash
kaggle competitions submission-download 12345678 -p submissions
```

Use `-p, --path` to choose a folder, `-o, --force` to download even if the local
copy looks current, and `-q, --quiet` to suppress progress.

## `kaggle competitions leaderboard`

Views or downloads competition leaderboard data.

**Usage:**

```bash
kaggle competitions leaderboard [COMPETITION] [options]
```

**Options:**

- `-s, --show`: Show top leaderboard rows. Final standings once a competition has concluded.
- `-d, --download`: Download the full leaderboard. Always the public leaderboard.
- `--public` with `--show` selects the public leaderboard. On releases without
  this flag (including 2.2.5), use `--download` to get the public standings.
- `-p, --path <PATH>`: Download directory.
- `--page-size <SIZE>`: Page size.
- `--page-token <TOKEN>`: Page token.
- `-v, --csv`: Print CSV.
- `-q, --quiet`: Suppress extra output.

**Examples:**

```bash
kaggle competitions leaderboard titanic --show
kaggle c leaderboard titanic --download -p leaderboards
kaggle competitions leaderboard playground-series-s6e8 --show --public
```

**Purpose:** Inspect ranking data from the competition leaderboard.

## `kaggle competitions team-submissions`

Lists a team's public submissions.

**Usage:**

```bash
kaggle competitions team-submissions <TEAM_ID> [options]
```

**Arguments:**

- `<TEAM_ID>`: Team ID. Find team IDs from the competition leaderboard display.

**Options:**

- `-v, --csv`: Print CSV.
- `-q, --quiet`: Suppress extra output.

**Examples:**

```bash
kaggle competitions team-submissions 12345
```

**Purpose:** For simulation competitions, lists every active public submission;
for regular competitions, lists the team's public leaderboard submission.

## Simulation Competition Commands

### `kaggle competitions episodes`

Lists episodes for a submission in a simulation competition.

**Usage:**

```bash
kaggle competitions episodes <SUBMISSION_ID> [options]
```

**Arguments:**

- `<SUBMISSION_ID>`: Submission ID. Find it with
  `kaggle competitions submissions <competition>`.

**Options:**

- `-v, --csv`: Print CSV.
- `-q, --quiet`: Suppress extra output.

**Examples:**

```bash
kaggle competitions episodes 12345678
```

**Purpose:** Inspect simulation match episodes associated with a submission.

### `kaggle competitions replay`

Downloads the replay for a simulation episode.

**Usage:**

```bash
kaggle competitions replay <EPISODE_ID> [options]
```

**Arguments:**

- `<EPISODE_ID>`: Episode ID from `kaggle competitions episodes <submission_id>`.

**Options:**

- `-p, --path <PATH>`: Destination folder.
- `-q, --quiet`: Suppress extra output.

**Examples:**

```bash
kaggle competitions replay 987654 -p replays
```

**Purpose:** Download the replay artifact for local review.

### `kaggle competitions logs`

Downloads logs for a specific agent in a simulation episode.

**Usage:**

```bash
kaggle competitions logs <EPISODE_ID> <AGENT_INDEX> [options]
```

**Arguments:**

- `<EPISODE_ID>`: Episode ID from `kaggle competitions episodes <submission_id>`.
- `<AGENT_INDEX>`: Zero-based position of the agent in the episode.

**Options:**

- `-p, --path <PATH>`: Destination folder.
- `-q, --quiet`: Suppress extra output.

**Examples:**

```bash
kaggle competitions logs 987654 0 -p logs
```

**Purpose:** Download per-agent episode logs for debugging.

## `kaggle competitions pages`

List competition pages with `pages list <competition>` or the shorthand
`pages <competition>`. If the CLI treats the slug as an invalid subcommand
(as in 2.2.5), use `kaggle competitions pages -c titanic` to list pages.

**Usage:**

```bash
kaggle competitions pages list [COMPETITION] [options]
```

**Options:**

- `-v, --csv`: Print CSV.
- `-q, --quiet`: Suppress extra output.
- `--content`: Show full page content.
- `--page-name <NAME>`: Filter to a specific page, such as `description`,
  `rules`, or `evaluation`.

**Examples:**

```bash
kaggle competitions pages titanic
kaggle competitions pages list titanic --page-name rules --content

# Compatible with 2.2.5
kaggle competitions pages -c titanic --page-name rules --content
```

**Purpose:** Inspect competition page metadata or retrieve page content.

## Hosting a Competition

Use the following commands under `kaggle competitions` for host tasks.
The [hosting guide](https://github.com/Kaggle/kaggle-cli/blob/main/docs/competition_creation.md)
covers metadata fields, permissions, and launch requirements.

CLI 2.2.5 has a parsing bug in `pages create`, `pages update`, and `pages delete`.
Use a build that includes the [page parsing fix](https://github.com/Kaggle/kaggle-cli/pull/1258)
for these three operations.

| Task | Command |
|---|---|
| Generate `competition-metadata.json` and edit it before creation | `init ./my-comp` |
| Create an unlaunched competition | `create -p ./my-comp` |
| List hosts or grant host access | `hosts my-comp`, `host-add my-comp -u alice` |
| Draft a page | `pages create my-comp --page-name rules -f rules.html` |
| Publish or delete a page | `pages update my-comp --page-name rules --publish`, `pages delete my-comp --page-name rules` |
| Upload participant data | `data update my-comp -p ./data -m "Initial release"` |
| Upload the private scoring solution and check readiness | `solution create my-comp -p solution.csv`, `solution status my-comp` |
| Inspect or change settings | `settings get my-comp --json`, `settings update my-comp -f settings.json` |
| Schedule launch in UTC | `launch my-comp --at <UTC_TIMESTAMP>` |

Replace `my-comp` with the slug returned by `create`. Keep the private solution
outside the participant data folder. Use a future ISO 8601 time such as
`2030-01-01T00:00:00Z`. Omitting `--at` launches immediately.

## Competition Discussion Commands

### `kaggle competitions topics list`

Lists discussion topics for a competition.

**Usage:**

```bash
kaggle competitions topics list [COMPETITION] [options]
```

**Arguments:**

- `[COMPETITION]`: Competition slug. If omitted, the default competition from
  config may be used.

**Options:**

- `-s, --sort-by <SORT>`: One of `hot`, `top`, `new`, `recent`, `active`, `relevance`.
- `-p, --page <PAGE>`: Page number.
- `-v, --csv`: Print CSV.
- `-q, --quiet`: Suppress extra output.

**Examples:**

```bash
kaggle competitions topics list titanic
kaggle competitions topics list titanic --sort-by recent -p 2
```

**Purpose:** Browse competition discussions before opening a specific topic.

`kaggle competitions topics` without `list` works as a shortcut for
listing topics.

### `kaggle competitions topics show`

Shows a topic and comments in tree form.

**Usage:**

```bash
kaggle competitions topics show <TOPIC_REF> [TOPIC_ID] [options]
```

**Arguments:**

- `<TOPIC_REF>`: Topic reference. It may be `<forum-or-entity>/<topic-id>` or
  an entity reference when using the two-argument form.
- `[TOPIC_ID]`: Optional topic ID for the two-argument form.

**Options:**

- `--page-size <SIZE>`: Number of comments to return.
- `--page-token <TOKEN>`: Page token.
- `-v, --csv`: Print CSV.
- `-q, --quiet`: Suppress extra output.

**Examples:**

```bash
kaggle competitions topics show titanic/12345
kaggle competitions topics show titanic 12345
```

**Purpose:** Read a competition discussion topic and its comments.

### `kaggle competitions topic-messages`

Lists messages in a competition discussion topic.

**Usage:**

```bash
kaggle competitions topic-messages [COMPETITION] <TOPIC_ID> [options]
```

**Arguments:**

- `[COMPETITION]`: Competition slug. If omitted, the default competition from
  config may be used.
- `<TOPIC_ID>`: Discussion topic ID.

**Options:**

- `-s, --sort-by <SORT>`: One of `hot`, `new`, `old`, `top`.
- `-n, --page-size <SIZE>`: Max top-level messages to return; `-1` for all.
- `-v, --csv`: Print CSV.
- `-q, --quiet`: Suppress extra output.

**Examples:**

```bash
kaggle competitions topic-messages titanic 12345
kaggle competitions topic-messages titanic 12345 --sort-by old -n 50
```

**Purpose:** Use the deprecated hidden alias to list comments for a competition
topic when older workflows still call `topic-messages`.
