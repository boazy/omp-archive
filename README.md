# omp-archive

`ompa` automatically scans your OMP conversations and save them into a
local SQLite archive that can be kept forever, long after OMP's original
session files are gone.

But this is not all! In addition to saving every user, assistant and advisor
message, `ompa` uses your chosen LLM to summarize the session and extract facts
out of it. The facts are indexed with tags, FTS index and vector embedding can
be searched with semantic retrieval using all of the above in addition to a fast
judge model.

With this powerful tool you can directly ask ompa questions like "What is the
model of the TV I bought on Black Friday sale in 2025?" or "what was the ID of
Jira ticket that I fixed with the bug in the circuit breaker? I remember this
was in the fizzle-dazzle microservice" or "What options did we originally
consider for an ingress server before we settled on haproxy?".

## Requirements

- [Bun](https://bun.sh) 1.4.4 or later.
- An OMP installation with configured models. Import, fact extraction and model-assisted search use OMP's model roles, `@smol` and `@judge` by default.
- macOS, Linux or Windows. The scheduled job uses launchd, a systemd user timer or Task Scheduler. Session file compression works only on APFS and NTFS.

## Installation

```sh
git clone <repository-url> omp-archive
cd omp-archive
bun install
mkdir -p ~/.local/bin
ln -s "$PWD/bin/omp-archive" ~/.local/bin/ompa
ompa --version
```

The link can go in any directory on your `PATH`. If `ompa --version` reports `command not found`, add `~/.local/bin` to `PATH` in your shell profile, for example `export PATH="$HOME/.local/bin:$PATH"` in `~/.zshrc`, and open a new shell.

The program runs under two names: `ompa` and `omp-archive`.

## Quick start

```sh
ompa source scan                        # list sessions that are ready to import
ompa source import                      # archive them and extract facts
ompa ask "Which desk lamp did I pick?"  # find evidence for a question
ompa context fact:4f4                   # read the messages around a fact
ompa skill install                      # let OMP agents search the archive
```

By default, a session becomes ready to import after 21 days without activity. Use `-d 0` to import sessions of any age:

```sh
ompa source import -d 0 -p "$PWD"       # only sessions from this project
```

## Privacy and cost

`ompa` sends text to a model only in these cases:

| Command | What it sends | How to keep text local |
|---|---|---|
| `source import`, `maintenance run`, `maintain` | Message text, for summaries, facts and shortening of long messages | Add `-x` (`--no-extract`) |
| `fact rebuild` | Archived message text, for new facts | Do not run it |
| `ask` with the `auto`, `smol` or `judge` engine | Candidate facts and the question | Add `-e direct` |

`benchmark run` with `-e auto`, `smol` or `judge` also calls models. Other commands make no model calls. Only `embedding model install` downloads files.

`ompa ask` estimates the cost before it sends anything. A run that exceeds `search.maxCostUsd` (default: $0.10) asks for approval in a terminal and is refused without one. Use `--max-cost` to change the limit for one run, and `--dry-run` to see the estimate without sending requests.

Import keeps each message verbatim up to `maxMessageBytes` (default: 32 KiB). A longer message is first cleaned of bulk generated output. If it is still too long, the extraction model shortens it. With `-x`, no model can shorten it, so a session that contains such a message fails to import.

## Searching

`ompa ask` is the main search command. It ranks facts against a question and can ask a model to judge which facts answer it:

```sh
ompa ask "Which desk lamp did I pick?" --dry-run
ompa ask "Why did we drop the queue?" -p "$PWD" -e judge --explain
ompa ask "What did I order?" --since 4mo --until 2mo -k user_action -D
```

The `-e` option selects the engine:

- `direct` ranks facts locally, without a model.
- `smol` sends the candidates to one model in a single grouped request.
- `judge` asks the model about each candidate separately.
- `auto` (the default) chooses among the three by the number of candidates. In a small archive, it can evaluate every fact in scope.

Lower-level commands search one kind of record:

| Command | Searches |
|---|---|
| `fact search WORDS` | Fact subjects, content and reasons |
| `session search WORDS` | Session titles, summaries and tags |
| `message search WORDS` | Archived message text |

Every search word must match. Commas separate alternatives for one word, so `fact search chair,seat bought,ordered` matches a fact that mentions a seat word and a purchase word. Add `--any` to match any word.

To read the evidence behind a result:

- `ompa context fact:ID` shows the supporting messages, the messages before and after them on each conversation branch, and related facts.
- `ompa fact related ID` lists explicit links between facts, such as `supersedes`, `rejects` and `implements`.
- `ompa session show SESSION` and `ompa message show ENTRY@SESSION` print archived sessions and messages.

A session can be named by its slug, its OMP ID or a unique prefix of either. A fact can be named by its short ID, such as `4f4`, or by `SESSION/FACT-SLUG`.

Output is formatted text in a terminal and JSON when piped. Use `-j` to force JSON and `--text` to keep the text layout in a pipe.

An empty result does not prove that something never happened: sessions that were never imported are not in the archive. `ompa db coverage` shows which periods and sessions the archive holds.

## Semantic retrieval

Keyword search misses facts that use different words for the same idea. Semantic retrieval finds facts and sessions by meaning with [multilingual-e5-small](https://huggingface.co/Xenova/multilingual-e5-small), an embedding model that runs on your computer. It is off by default.

1. Download and verify the model:

   ```sh
   ompa embedding model install
   ```

2. Run `ompa config edit` and enable semantic retrieval:

   ```toml
   [embedding]
   enabled = true
   ```

3. Build the index:

   ```sh
   ompa embedding sync
   ompa embedding status
   ```

The model files are pinned to one upstream revision, and each file is checked against its SHA-256 digest before use. The index is derived from the archive and stored in the cache directory, so you can delete it with `ompa embedding clear` and rebuild it at any time. Scheduled maintenance updates the index after each import.

The `-R` option of `ask`, `fact search` and `session search` selects how candidates are found:

- `keyword` matches words only.
- `semantic` matches meaning only.
- `hybrid` combines both result lists.
- `auto` (the default) combines both when the index is available and falls back to keywords otherwise. `--explain` reports why it fell back.

Exact names, error codes and setting names still match best by keyword. `message search` is keyword-only.

## Scheduled maintenance

`ompa maintenance run` (or `ompa maintain`) performs these steps across all projects:

1. Compresses OMP session files that have been idle for 7 days, on APFS or NTFS. OMP reads compressed files transparently.
2. Imports sessions that have been idle for 21 days and extracts their facts.
3. Gives unused space in the archive back to the disk once it passes the `[vacuum]` limits.
4. Updates the semantic index, if semantic retrieval is enabled.

All thresholds for backup and vacuum are configurable.

Preview a run with `ompa maintain -n`. To run maintenance daily, install the job, which starts disabled, and then enable it:

```sh
ompa job install --time 04:30
ompa job enable
ompa job status
```

Scheduled runs send message text to the extraction model configured under `[extraction]`. Set `extraction.enabled = false` to archive messages without facts.

Every run except a dry run is recorded in a separate maintenance log: when it ran, whether it completed, which sessions it archived or compressed, and how much disk space compression saved for each session. Vacuuming and semantic index updates are recorded for the run as a whole.

```sh
ompa maintenance list              # recent runs, newest first
ompa maintenance show 12           # one run, session by session
ompa maintenance stats --since 30d # totals: runs, sessions, messages, space freed
```

A failed fact extraction keeps the archived messages and any earlier facts. Maintenance does not retry it. Run `ompa fact rebuild --failed` to retry, or `ompa fact rebuild --outdated` to extract facts again for sessions archived with an older extraction version.

## Using the archive from OMP

`ompa skill install` copies a skill to `~/.agents/skills/omp-archive`. The skill tells OMP agents how to search the archive, read the supporting messages, check for later decisions and cite sources. It allows only read-only `ompa` commands. Run `ompa skill status` after upgrading to check whether the installed copy is current.

## Configuration

Settings live in `config.toml`. When the file is missing, built-in defaults apply.

```sh
ompa config edit      # open the file in $VISUAL or $EDITOR, creating a commented template
ompa config show      # show every setting in effect and the file locations
ompa config validate  # report invalid settings
```

Frequently changed settings:

| Setting | Default | Meaning |
|---|---|---|
| `archiveAfterDays` | `21` | Days without activity before a session is imported |
| `compressAfterDays` | `7` | Days without activity before a session file is compressed |
| `maxMessageBytes` | `32768` | Largest message kept verbatim |
| `extraction.model` | `"@smol"` | Model for summaries and facts: an OMP role (`@name`) or `provider/model` |
| `search.engine` | `"auto"` | Default engine for `ask` |
| `search.maxCostUsd` | `0.10` | Spending limit for one `ask` run |
| `search.judge.model` | `"@judge"` | Model for the `judge` engine |
| `search.retrieval` | `"auto"` | Default retrieval mode |
| `embedding.enabled` | `false` | Turns on semantic retrieval |

The template that `config edit` creates lists every setting.

## Files

`ompa` follows the XDG base directory variables. With the defaults:

| File | Contents | Safe to delete |
|---|---|---|
| `~/.config/omp-archive/config.toml` | Settings | Yes; defaults apply |
| `~/.local/share/omp-archive/archive.sqlite` | The archive | **No**; back it up |
| `~/.local/share/omp-archive/maintenance.sqlite` | History of maintenance runs | Yes; only the history is lost |
| `~/.cache/omp-archive/search.sqlite` | Cached model judgments; hashes and IDs only, no question or fact text | Yes; `ompa cache clear` |
| `~/.cache/omp-archive/` (other files) | Embedding models and the semantic index | Yes; reinstall and resync |

`ompa db verify` checks the archive, and `ompa db stats` shows its size and unused space.

## Command reference

| Group | Commands |
|---|---|
| Search | `ask`, `context`, `session list/search/show/tree`, `message search/show`, `fact list/search/show/related/rebuild` |
| Import | `source list/scan/import/compress`, `maintenance run/list/show/stats`, `maintain` |
| Manage | `db`, `embedding`, `cache`, `benchmark`, `job`, `config`, `skill` |

Run `ompa help COMMAND [SUBCOMMAND]`, or add `-h` to any command, for its options and examples.

## Development

```sh
bun install
bun run check    # type check
bun test         # test suite
```

The test that runs the real embedding model is skipped by default because it downloads the model. Set `OMPA_REAL_MODEL_TEST=1` to run it.

`benchmarks/` holds labeled question sets for measuring search quality:

```sh
ompa benchmark validate benchmarks/public.toml
ompa benchmark run benchmarks/semantic.toml -R hybrid -e direct
```
