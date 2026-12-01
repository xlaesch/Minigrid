[![Python](https://img.shields.io/pypi/pyversions/minigrid.svg)](https://badge.fury.io/py/minigrid)
[![PyPI version](https://badge.fury.io/py/minigrid.svg)](https://badge.fury.io/py/minigrid)
[![Tests](https://github.com/Farama-Foundation/Minigrid/actions/workflows/tests.yml/badge.svg)](https://github.com/Farama-Foundation/Minigrid/actions/workflows/tests.yml)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit&logoColor=white)](https://pre-commit.com/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

<p align="center">
    <a href = "https://minigrid.farama.org/" target = "_blank" > <img src="https://raw.githubusercontent.com/Farama-Foundation/Minigrid/main/minigrid-text.png" width="500px"/> </a>
</p>

<p align="center">
  <img src="figures/door-key-curriculum.gif" width=200 alt="Figure Door Key Curriculum">
</p>

The Minigrid library contains a collection of discrete grid-world environments to conduct research on Reinforcement Learning. The environments follow the [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) standard API and they are designed to be lightweight, fast, and easily customizable.

The documentation website is at [minigrid.farama.org](https://minigrid.farama.org/), and we have a public discord server (which we also use to coordinate development work) that you can join here: [https://discord.gg/bnJ6kubTg6](https://discord.gg/bnJ6kubTg6)

Note that the library was previously known as gym-minigrid and it has been referenced in several publications. If your publication uses the Minigrid library and you wish for it to be included in the [list of publications](https://minigrid.farama.org/content/publications/), please create an issue in the [GitHub repository](https://github.com/Farama-Foundation/Minigrid/issues/new/choose).

See the [Project Roadmap](https://github.com/Farama-Foundation/Minigrid/issues/363) for details regarding the long-term plans.

# Installation

To install the Minigrid library use `pip install minigrid`.

# Environments
The included environments can be divided in two groups. The original `Minigrid` environments and the `BabyAI` environments.

## Minigrid
The list of the environments that were included in the original `Minigrid` library can be found in the [documentation](https://minigrid.farama.org/environments/minigrid/). These environments have in common a triangle-like agent with a discrete action space that has to navigate a 2D map with different obstacles (Walls, Lava, Dynamic obstacles) depending on the environment. The task to be accomplished is described by a `mission` string returned by the observation of the agent. These mission tasks include different goal-oriented and hierarchical missions such as picking up boxes, opening doors with keys or navigating a maze to reach a goal location. Each environment provides one or more configurations registered with Gymansium. Each environment is also programmatically tunable in terms of size/complexity, which is useful for curriculum learning or to fine-tune difficulty.

## BabyAI
These environments have been imported from the [BabyAI](https://github.com/mila-iqia/babyai) project library and the list of environments can also be found in the [documentation](https://minigrid.farama.org/environments/babyai/). The purpose of this collection of environments is to perform research on grounded language learning. The environments are derived from the `Minigrid` grid-world environments and include an additional functionality that generates synthetic
natural-looking instructions (e.g. “put the red ball next to the box on your left”) that command the the agent to navigate the world (including unlocking doors) and move objects to specified locations in order to accomplish the task.

# Training an Agent
The [rl-starter-files](https://github.com/lcswillems/torch-rl) is a repository with examples on how to train `Minigrid` environments with RL algorithms. This code has been tested and is known to work with this environment. The default hyper-parameters are also known to converge.

# Constraint mazes

The default benchmark is a plain 2D maze. Each constraint you choose is layered
on top of it, so you can test one rule at a time or combine them. The maze is a
MiniGrid `Grid`, and constraints use MiniGrid's own objects, such as `Door` and
`Key`. The model moves with one tool that takes `north`, `south`, `east`, or
`west`.

```console
python -m minigrid.mazes --list-constraints
python -m minigrid.mazes --client claude --model sonnet                         # baseline
python -m minigrid.mazes --client claude --model sonnet --constraint doors_keys
python -m minigrid.mazes --client claude --model sonnet --constraint doors_keys=2 --full
```

| Constraint | What it does |
|---|---|
| `doors_keys[=N]` | N locked doors (default 1, at most 6) on the only route to the goal. Each key starts in a side branch before its door, so every door costs a detour. The model is told where the keys are and sees a door when it is next to it. Walking onto a key picks it up. The model holds one key at a time; picking up another swaps them. Walking into the door with its key unlocks it and uses up the key. |
| `3d` | Coming next: Alex's cube maze as a constraint. For now, run it with `python -m minigrid.maze3d`. |

`--size N` sets the cells per side (default 8), and `--seed S` sets the first
seed to try. A constraint like `doors_keys` needs enough side branches, so a
seed that cannot hold it is skipped and the next one is used. The seed is
always recorded. `--full` runs five fitting seeds per size from 6 to 30, stopping
after the first size with no solves. The other options (`--headless`,
`--native-cli`, `--show-reasoning`, `--output`, `--runs`, `--no-runs`) work as
they do for the 3D benchmark below.

The optimal path follows the same rules as the model. The solver searches over
the position plus each constraint's state, such as which key is held and which
doors are open, using the same step function as real moves. Efficiency is
therefore measured against a path that fetches the keys.

Runs are saved and rendered the same way as 3D runs (see
[Replaying runs as video](#replaying-runs-as-video)). They share `runs/` and
`index.csv`, which has `maze`, `constraints`, and `constraint_metrics` columns
(for example, door bumps and doors opened). A 2D run renders as a board, with
each constraint drawing its own objects and lines in the stats panel:

```console
python -m minigrid.mazes.render runs/claude-sonnet/20261201-215829-2d-doors_keys2-size10-seed0 --captions
```

To add a constraint, write a `Constraint` subclass in
`minigrid/mazes/constraints/` and add it to `REGISTRY` there. A constraint
places its objects, keeps a hashable state, decides each move (`enter`), adds
observation fields and prompt text, reports metrics, and draws itself. The
solver, runner, recording, replay check, and renderer need no changes.
`doors_keys.py` is the worked example.

# 3D maze benchmark

The benchmark uses local MiniGrid grids and walls to build cubic mazes. The
model receives coordinates and six wall distances and navigates through one
local MCP tool. The spectator window follows the model with a top-down floor
map and a labeled 3D cutaway. It marks visited cells, the start, the goal, and
passages up and down.

Install the benchmark extra, then use the CLI for your subscription. The extra
also installs `imageio[ffmpeg]` for rendering runs as video.

```console
python -m pip install -e '.[maze3d]'

# ChatGPT Plus via Codex CLI
codex login
python -m minigrid.maze3d --client codex --model gpt-6.2-sol

# Claude Pro via Claude Code
claude auth login
python -m minigrid.maze3d --client claude --model sonnet
```

The clients use their signed-in subscriptions. The runner uses an isolated
working directory, disables built-in execution tools, and exposes a
loopback-only maze server. For Codex it switches the selected model to direct
tool calling in a temporary catalog and checks the advertised tools before
starting an episode. Use Codex CLI 0.172.0 and Claude Code 2.1.332 or later.
Check with `claude --version`. An older global install (for example 1.x) fails
on the login check, so update it with `npm i -g @anthropic-ai/claude-code`.

On Windows, `--headless` runs work with Claude Code. Set
`PYTHONIOENCODING=utf-8` when redirecting the terminal output to a file, so the
arrows and dots in the audit lines are saved correctly. `--native-cli` is
Linux-only.

The terminal you launch from shows the client’s tool inventory and tool calls
alongside the maze's move receipts. Add `--raw-events` for the original client
JSON events and the maze receipts as JSON. On Linux, you can open the audit and
spectator side by side from a new terminal using
`xdg-terminal-exec -- python -m minigrid.maze3d --client codex --model gpt-5.6-luna`.

In automated mode, each Codex episode starts a fresh `codex exec --json` session.
The terminal displays its session ID, prompt, tool calls, and replies. Add
`--show-reasoning` to request the detailed reasoning summaries Codex can
publish, and `--transcript session.jsonl` to save all emitted events plus the
maze's prompt, receipts, and outcome. The transcript contains the client-visible
session. The model's private reasoning is unavailable.

Use `--native-cli` on Linux to open the actual interactive client in a
separate terminal alongside the maze. This requires `xdg-terminal-exec`.
Claude Code runs in restricted mode. Codex attaches its terminal to a
separate, locally audited app-server thread using the signed-in, file-backed
Codex login.

```console
python -m minigrid.maze3d --client codex --model gpt-5.6-luna --native-cli --show-reasoning
python -m minigrid.maze3d --client claude --model sonnet --native-cli
```

Use Ctrl+O in Claude Code to expand its transcript. During a benchmark, use
the terminal for viewing so the model receives only the benchmark prompt and
maze observations.

The default run uses a single 5×5×5 maze with seed 0. Add `--full` to run
five seeds per size from 5 through 15, stopping after the first size with zero
solves. Add `--headless` to skip the window and `--output results.jsonl` to
append episode records to a file. By default, JSONL goes to stdout and the
audit and per-size summary go to stderr. Escape or closing the window ends the run.

The maze stops when the model reaches the goal, enters a cell for the tenth
time, or uses three move attempts per cell. Efficiency is shortest-path length
divided by attempts on successful runs. The results characterize the models
with their respective CLI harnesses on this 3D task. The benchmark is inspired
by [MazeEval](https://arxiv.org/html/2507.20395v1).

## Replaying runs as video

Every episode is also saved in its own folder under `runs/` (change it with
`--runs DIR`, or turn it off with `--no-runs`):

```
runs/
  index.csv                         one row per run, rebuilt after every save
  claude-sonnet/                    <client>-<model>
    20261201-193622-size5-seed0/    <UTC start time>-size<N>-seed<S>
      run.json                      the replayable record
      events.jsonl                  every client and maze event of the episode
      floors-captions.mp4           renders land here by default
  comparisons/                      side-by-side renders
```

The contents of `runs/` are git-ignored, so results and videos stay on your
machine. Only the empty folder is tracked. Share a run by sending its episode
folder; anyone can render it again from `run.json` alone.

`run.json` holds the maze's size, seed, and a copy of every open passage. It
also has the prompt, each move attempt with its direction, resulting position,
wall hit, and timestamp, the model's messages, and the final result. `index.csv`
lists outcome, attempts, shortest path, wall hits, reversals, efficiency,
duration, and tokens for every run, ready for a spreadsheet.

Render a run afterwards without calling the model again. Give it the episode
folder (or its `run.json`):

```console
python -m minigrid.mazes.render runs/claude-sonnet/20261201-193622-size5-seed0
python -m minigrid.mazes.render runs/claude-sonnet/20261201-193622-size5-seed0 --style floors --captions
python -m minigrid.mazes.render runs/claude-sonnet/A --compare runs/claude-opus/B
python -m minigrid.mazes.render runs/claude-sonnet/20261201-193622-size5-seed0 --check
```

Without `--out`, a render is saved in the episode folder and named after its
settings, such as `floors-captions.mp4` or `live-real.mp4`. A comparison goes to
`runs/comparisons/`. Use `--format gif` or `--format png` for other file types.

To look after the folder:

```console
python -m minigrid.maze3d.runs list       # table of every run
python -m minigrid.maze3d.runs index      # rebuild index.csv
python -m minigrid.maze3d.runs organize   # move old flat run files into folders
```

Before drawing, the renderer rebuilds the maze from the stored passages and
replays every move through `Maze3D.move`. If any position, wall hit, or outcome
differs from the file, it refuses to render. If a later change to the generator
means the seed no longer produces the recorded maze, it warns and renders from
the stored passages.

- `--style live` (default) is the spectator window's view, drawn off-screen.
  `--style floors` shows every level at once, with the shortest path shaded, the
  model's trail, a red mark on each wall it hit, and a running stats panel.
- `--timing fixed` (default) gives each move `--step-seconds` (0.3). `--timing real`
  follows the recorded pace and shortens pauses to at most `--max-pause` (2 s).
  `--speed` scales either one.
- `--captions` shows the model's messages and reasoning summaries under the maze.
  Fixed timing holds each one long enough to read. Runs made with Codex
  `--native-cli` record no messages, so they have no captions.
- `--compare` plays a second run beside the first, for example two models on the
  same seed.
- The output can be `.mp4`, `.gif`, or `.png` (the final frame). `--size WxH` sets
  each run's view. A 70-move run renders to MP4 in about 6 seconds. MP4 is the
  better choice for long runs, because GIFs get large.

The benchmark's tests, including recording, replay checks, and rendering, run
without a model subscription:

```console
python -m pytest tests/test_maze3d.py tests/test_maze3d_runner.py tests/test_maze3d_replay.py
```

# Citation

The original `gym-minigrid` environments were created as part of work done at [Mila](https://mila.quebec). The Dynamic obstacles environment were added as part of work done at [IAS in TU Darmstadt](https://www.ias.informatik.tu-darmstadt.de/) and the University of Genoa for mobile robot navigation with dynamic obstacles.

To cite this project please use:

```bibtex
@inproceedings{MinigridMiniworld23,
  author       = {Maxime Chevalier{-}Boisvert and Bolun Dai and Mark Towers and Rodrigo Perez{-}Vicente and Lucas Willems and Salem Lahlou and Suman Pal and Pablo Samuel Castro and Jordan Terry},
  title        = {Minigrid {\&} Miniworld: Modular {\&} Customizable Reinforcement Learning Environments for Goal-Oriented Tasks},
  booktitle    = {Advances in Neural Information Processing Systems 36, New Orleans, LA, USA},
  month        = {December},
  year         = {2023},
}
```

If using the `BabyAI` environments please also cite the following:

```bibtex
@article{chevalier2018babyai,
  title={Babyai: A platform to study the sample efficiency of grounded language learning},
  author={Chevalier-Boisvert, Maxime and Bahdanau, Dzmitry and Lahlou, Salem and Willems, Lucas and Saharia, Chitwan and Nguyen, Thien Huu and Bengio, Yoshua},
  journal={arXiv preprint arXiv:1810.08272},
  year={2018}
}
```
