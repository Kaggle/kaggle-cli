# Kernels CLI Reference

Use `kaggle kernels` or alias `kaggle k` to list kernels, inspect output files,
initialize metadata, push notebook/script code, pull code, download output,
inspect run status, stream logs, read discussions, and delete kernels.

## Prerequisites

- Python 3.11+ with the `kaggle` package installed.
- Kaggle credentials for push/pull/output/status/logs/delete.
- For push flows, prepare `kernel-metadata.json` and the code file it names. Use
  `kaggle kernels init -p <FOLDER>` to generate a starter file.

## Command Hierarchy

```text
kaggle kernels (alias: kaggle k)
├── list
├── files
├── init
├── push | update
├── pull | get
├── output
├── status
├── logs
├── delete
└── topics {list, show}
```

Use `get` as an alias for `pull` and `update` as an alias for `push`.

For `files`, `pull`, `output`, `status`, and `logs`, use `owner/kernel-slug/3` to
select version 3 or `owner/kernel-slug` for the latest version. Use the
unversioned handle for `delete` and `topics list`.

## `kaggle kernels list`

Lists available kernels.

**Usage:**

```bash
kaggle kernels list [options]
```

**Options:**

- `-m, --mine`: Only your kernels.
- `-p, --page <PAGE>`: Page number.
- `--page-token <TOKEN>`: Continue from a previous page.
- `--page-size <SIZE>`: Page size, default 20.
- `-s, --search <TERM>`: Search text.
- `--parent <KERNEL>`: Children of a parent kernel.
- `--competition <SLUG>`: Kernels for a competition.
- `--dataset <OWNER/SLUG>`: Kernels for a dataset.
- `--user <USER>`: Kernels by user.
- `--language <LANG>`: `all`, `python`, `r`, `sqlite`, `julia`.
- `--kernel-type <TYPE>`: `all`, `script`, `notebook`.
- `--output-type <TYPE>`: `all`, `visualization`, `data`.
- `--sort-by <SORT>`: Sort order.
- `-v, --csv`: Print CSV.

**Examples:**

```bash
kaggle kernels list
kaggle kernels list --user kaggle --language python --sort-by dateRun
kaggle k list -m -v
```

**Purpose:** Find kernel handles in `<owner>/<kernel-slug>` format.

## `kaggle kernels files`

Lists output files for a kernel.

**Usage:**

```bash
kaggle kernels files [KERNEL] [options]
```

**Options:**

- `--page-size <SIZE>`: Page size.
- `--page-token <TOKEN>`: Page token.
- `-v, --csv`: Print CSV.

**Examples:**

```bash
kaggle kernels files kerneler/sqlite-global-default -v --page-size 1
```

**Purpose:** Inspect generated output before downloading.

## `kaggle kernels init`

Creates a starter `kernel-metadata.json`.

**Usage:**

```bash
kaggle kernels init [options]
```

**Options:**

- `-p, --path <FOLDER>`: Folder where metadata will be written.

**Examples:**

```bash
kaggle kernels init -p my-kernel
```

**Purpose:** Bootstrap local metadata for `kaggle kernels push`.

## `kaggle kernels push`

Pushes code to a kernel and runs it, or saves a version without running when `--no-run` is passed.

**Usage:**

```bash
kaggle kernels push [options]
```

**Options:**

- `-p, --path <FOLDER>`: Folder containing files and `kernel-metadata.json`.
- `-t, --timeout <SECONDS>`: Limit run time, bounded by Kaggle's maximum.
- `--accelerator <ACCELERATOR>`: Accelerator type for the kernel run (e.g. `NvidiaTeslaT4` for GPU T4 ×2, `TpuV5E8` for TPU v5e-8).
- `--no-run`: Save a new version without executing the notebook, the equivalent of Quick Save in the web UI.

**Examples:**

```bash
kaggle kernels push -p my-kernel --timeout 3600 --accelerator NvidiaTeslaT4
kaggle kernels update -p my-kernel
kaggle kernels push -p my-kernel --no-run
```

**Purpose:** Upload local notebook/script code and create a new kernel version.

**Notes:** The CLI warns when you request a retired accelerator. Pushing still
succeeds — the server decides what a session actually runs on.

- `NvidiaTeslaP100` runs on the default GPU (`NvidiaTeslaT4`) instead.
- `TpuV38` and `Tpu1VmV38` run on the default TPU (`TpuV5E8`) instead.
- `TpuV232` and `TpuV2256` run on CPU, with no accelerator at all.

## `kaggle kernels pull`

Pulls code from a kernel.

**Usage:**

```bash
kaggle kernels pull [KERNEL] [options]
```

**Options:**

- `-p, --path <PATH>`: Download folder.
- `-w, --wp`: Download to current working path.
- `-m, --metadata`: Generate metadata when pulling.

**Examples:**

```bash
kaggle kernels pull owner/kernel-slug -p pulled
kaggle kernels get owner/kernel-slug -w -m
kaggle k pull owner/kernel-slug/3 -w -m
```

**Purpose:** Retrieve notebook/script source from Kaggle.

## `kaggle kernels output`

Downloads output from a kernel run, the latest one unless a version is given.

**Usage:**

```bash
kaggle kernels output [KERNEL] [options]
```

**Options:**

- `-p, --path <PATH>`: Download folder.
- `-w, --wp`: Download to current working path.
- `-o, --force`: Force download.
- `-q, --quiet`: Suppress progress output.
- `--file-pattern <REGEX>`: Download only matching output files.
- `--page-size <SIZE>`: Output files per page.
- `--page-token <TOKEN>`: Download from one output page.

**Examples:**

```bash
kaggle kernels output owner/kernel-slug -p output
kaggle kernels output owner/kernel-slug/2 -p output
kaggle k output owner/kernel-slug --file-pattern ".*\\.png$"
```

**Purpose:** Retrieve generated files such as submissions, images, or processed
data.

**Notes:** Without `--page-token`, output download scans available pages so
`--file-pattern` can match files beyond the first page.

## `kaggle kernels status`

Displays the status of the requested kernel run.

**Usage:**

```bash
kaggle kernels status [KERNEL]
```

**Options:**

- No visible options. If `[KERNEL]` is omitted, local `kernel-metadata.json`
  supplies the kernel reference.

**Examples:**

```bash
kaggle kernels status owner/kernel-slug/3
```

**Purpose:** Check whether the selected run is queued, running, complete, or
errored.

## `kaggle kernels logs`

Prints saved logs for a kernel run or streams live logs.

**Usage:**

```bash
kaggle kernels logs [KERNEL] [options]
```

**Options:**

- `-f, --follow`: Stream live logs from a running session.

**Examples:**

```bash
kaggle kernels logs owner/kernel-slug
kaggle k logs owner/kernel-slug --follow
```

**Purpose:** Debug kernel execution from CLI logs.

## `kaggle kernels delete`

Deletes the entire kernel. A version number is rejected.

**Usage:**

```bash
kaggle kernels delete <KERNEL> [options]
```

**Options:**

- `-y, --yes`: Skip confirmation.

**Examples:**

```bash
kaggle kernels delete owner/kernel-slug -y
```

**Purpose:** Remove a kernel from Kaggle.

## `kaggle kernels topics list`

Find discussions on a notebook or script. Filter with `-s, --search` or choose
a sort order with `--sort-by` (`hot`, `top`, `new`, `recent`, `active`, `relevance`).

```bash
kaggle kernels topics list owner/kernel-slug --sort-by recent
kaggle k topics list owner/kernel-slug --search "baseline" --format json
```

## `kaggle kernels topics show`

Read a topic and its comments by numeric topic ID, optionally prefixed with
the kernel handle. The trailing number here identifies a discussion.

```bash
kaggle kernels topics show owner/kernel-slug/12345
kaggle k topics show 12345 --page-size 50
```

Both topic commands accept `--page-size` and `--page-token` for pagination.
