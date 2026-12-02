# Running the maze suite: instructions for a coding agent

You are helping a teammate run the maze benchmark suite in this repository on
one or more models. Follow these steps in order.

**Don't change any code, seeds, or prompts.** Only set up, run, and report. If
something fails that these steps don't cover, stop and tell the user what
happened instead of working around it.

## 0. Ask the user first

Before doing anything, ask the user these questions and wait for the answers:

1. **Which client or clients will you benchmark?**
   - **Claude Code**: Claude models, using your Claude subscription
   - **Codex**: OpenAI models, using your ChatGPT subscription
   - **Both**
2. **Which models?** Write each as `client:model`, the form the suite uses:

   | Client | Models | Write as |
   |---|---|---|
   | Claude Code | Opus 5.5, Sonnet 5.5, Haiku 5.5 | `claude:claude-opus-5-5`, `claude:claude-sonnet-5-5`, `claude:claude-haiku-5-5` |
   | Codex | Sol, Astra | `codex:gpt-6.2-sol`, `codex:gpt-6.2-astra` (check the IDs in step 2) |

   Each model should be run by only one person on the team, so check that no
   one else is running the same model.

From here on, MODELS means that list, and you follow only the steps for the
clients the user picked.

## 1. Set up the repository

```console
git fetch origin
git checkout ryan-branch
git pull
python -m venv .venv
```

Activate the venv: `.venv\Scripts\activate` on Windows, `source .venv/bin/activate`
on macOS or Linux. Then:

```console
pip install -e ".[mazes]"
```

Run every later command from the repository root, with the venv active.

## 2. Set up each client the user picked

### If Claude Code was picked

```console
npm i -g @anthropic-ai/claude-code
claude --version        # must be 2.1.332 or later
claude auth status      # if not signed in: claude auth login
```

The `claude` found on PATH must be the new version. An old npm copy, for example
1.x, can come earlier on PATH than a newer one installed through a Node version
manager such as fnm or nvm. If `claude --version` shows an old version after
updating, find which `claude` runs (`where claude` on Windows, `which -a claude`
elsewhere) and tell the user.

### If Codex was picked

```console
npm i -g @openai/codex
codex --version         # must be 0.172.0 or later
codex login
codex debug models      # find the exact IDs for Sol and Astra
```

If the Sol or Astra ID differs from the table in step 0, use the ID that
`codex debug models` lists, and tell the user.

## 3. Check the suite (plays nothing)

```console
python -m minigrid.mazes.suite --check
```

This should list 9 mazes with their seeds and optimal moves, and no errors.

## 4. One short test run per model

For each model in MODELS:

```console
python -m minigrid.mazes --client <claude|codex> --model <model id> --headless
```

Each takes about a minute. It should end in one of these outcomes: `goal`,
`trap`, `visit_limit`, `move_limit`, or `gave_up`. If it ends in
`tool_protocol_error`, `api_error`, or a client check error, stop and report the
message to the user.

**Codex models only:** open that run's `events.jsonl` (under
`runs/codex-<model id>/<newest folder>/`) and report two things:

- (a) whether any `"maze.move_refused"` events appear;
- (b) whether several `"item.started"` events for `mcp_tool_call` come one
  after another with no `reasoning` or `agent_message` item between them.

If (b) happens, stop and tell the user before going on. It means Codex sends
several moves per turn without the suite catching it.

## 5. Run the suite

Use one command with one `--model` flag for each model in MODELS:

```console
python -m minigrid.mazes.suite --model <client:model> --model <client:model> ...
```

- It plays pass 1 (2 seeds of each of 9 mazes per model), then pass 2 (1 more
  seed) automatically if nothing went wrong outside the maze. Each model runs in
  its own parallel stream. Expect about 30–45 minutes.
- Never start a second suite for a model that is already running. Two copies
  play the same mazes and spend twice the tokens.
- Don't open `runs/index.csv` in Excel while it runs, because Excel locks the file.
- If it stops with failures "outside the maze", such as a client error or a
  usage limit, fix the cause or wait for the limit to reset. Then rerun the same
  command with `--resume`, which plays only the runs still missing.
- Several models on one subscription share its usage limit. If limits are hit,
  add `--per-client 2`, which allows at most 2 runs at once per client.

A model failing a maze is a result, not an error. Falling into a trap, hitting a
limit, or giving up (`gave_up`) are all recorded, and the suite carries on.

## 6. Report and package the results

When the suite finishes, show the user:

1. the suite's final summary lines;
2. any `FAIL` lines, with their log files under `runs/suite/logs/`;
3. the output of the analysis:

   ```console
   python -m minigrid.mazes.analyze --since 2026-12-02T20:50
   ```

Then zip the whole `runs/` folder so the user can send it to the team.
`runs/` is not tracked by git, so it has to be sent this way.
