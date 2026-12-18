---
name: kaggle-cli
description: >
  Use the local Kaggle CLI skill for command guidance, workflows, and
  troubleshooting across competitions, datasets, kernels/notebooks, models,
  model variations and versions, inbox file uploads, forums/discussions,
  benchmarks, configuration, OAuth/API-token authentication, and accelerator
  quota. Activate this skill when the user asks about kaggle CLI commands,
  examples, flags, metadata files, download/upload flows, submissions,
  competition hosting, benchmark tasks, or Kaggle CLI behavior.
---

# Kaggle CLI

Use this skill to answer or operate on the `kaggle` command-line tool. Treat
this skill and its references as the available command guide.

## Quick Start

```bash
pip install kaggle
kaggle --version
kaggle --help
```

Authentication options:

```bash
kaggle auth login
# or set KAGGLE_API_TOKEN
# or place an access token in ~/.kaggle/access_token
# or use legacy ~/.kaggle/kaggle.json credentials
```

## Command Tree

```text
kaggle
├── competitions | c
│   ├── list, files, download, submit, submissions, submission
│   ├── submission-limits, submission-download, team-submissions, leaderboard
│   ├── episodes, replay, logs
│   ├── pages {list, create, update, delete}
│   ├── init, create, hosts, host-add, launch
│   ├── data {update}, settings {get, update}, solution {create, status}
│   └── topics {list, show}, topic-messages
├── datasets | d
│   ├── list, files, download, init, create, version
│   ├── metadata, status, delete
│   └── topics {list, show}
├── kernels | k
│   ├── list, files, init, push|update, pull|get, output, status, logs, delete
│   └── topics {list, show}
├── models | m
│   ├── list, init, create, get, update, delete
│   ├── topics {list, show}
│   └── variations | instances | v | i
│       ├── get, init, create, files, list, update, delete
│       └── versions | v {list, create, download, files, delete}
├── files {upload}
├── forums | f {list, topics {list, show}}
├── benchmarks | b
│   ├── auth, init, quota, leaderboard
│   ├── tasks | t {push, run, list, status, download, log|logs, models, delete, publish}
│   └── topics {list, show}
├── config {view, set, unset}
├── auth {login, print-access-token, revoke}
├── quota
└── search
```

Note: the CLI accepts aliases such as `kernels get` for `kernels pull` and
`kernels update` for `kernels push`. Do not recommend
`models variations versions init`; use `models variations init` for variation
metadata instead.

## Reference Map

Read only the reference needed for the user's task:

- [Competitions](references/competitions.md) - discovery, data files, submission limits, scoring, submission downloads, leaderboards, simulations, pages, hosting, topics.
- [Datasets](references/datasets.md) - dataset search, files, downloads, metadata, create/version/status/delete, topics.
- [Kernels](references/kernels.md) - notebook/script discovery, metadata, push/pull, versioned outputs, status, logs, delete, topics.
- [Models](references/models.md) - model records, metadata, create/get/update/delete, model topics.
- [Model Variations](references/model_variations.md) - create and manage framework-specific model variations.
- [Model Variation Versions](references/model_variations_versions.md) - create, list, download, inspect, and delete variation versions.
- [Files](references/files.md) - inbox uploads, resumable uploads, directory compression behavior.
- [Forums](references/forums.md) - global discussion forums, topics, and comments.
- [Benchmarks](references/benchmarks.md) - benchmark auth/init, Model Proxy quota, leaderboards, task workflows, topics.
- [Configuration](references/configuration.md) - config file, default path, proxy, default competition.
- [Authentication](references/auth.md) - OAuth login, access token printing, revocation, token/key sources.
- [Quota](references/quota.md) - weekly GPU/TPU accelerator quota.
- [Search](references/search.md) - unified cross-content search over competitions, datasets, notebooks, models, users, discussions, and benchmarks.

## Operating Guidance

- Read only the reference needed for the user's task.
- Prefer `kaggle <group> --help` or `kaggle <group> <command> --help` when a flag
  is uncertain in the installed CLI.
- For structured output, look for `--format json` in the command's help. Some
  commands such as `competitions submission-limits` use `--json` instead.
- To troubleshoot an unexpected error, put `--debug` before the command group,
  for example `kaggle --debug competitions list`.
- For metadata files, prefer the relevant `init` command to generate a starter
  file before editing it.
- Do not invent commands that are not listed in this skill. If live `--help`
  output differs, report it as a version-specific difference.
