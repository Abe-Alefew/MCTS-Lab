# MCTS Lab

A from-scratch, neural-network-free Monte Carlo Tree Search implementation with:

- an immutable Tic-Tac-Toe environment;
- a synthetic clinic appointment-scheduling environment;
- UCT selection, lazy expansion, uniform random rollout, and mathematically explicit backup;
- legal-action masking and safe subtree reuse;
- an interactive Rich/Typer CLI;
- a Streamlit visual laboratory;
- a complete pytest suite


## Safety and scope

The clinic environment is a synthetic operations-planning demonstration. It does not use real patient data and does not recommend diagnoses or treatments. Room, clinician, specialty, duration, and time-window rules are hard constraints: invalid assignments never enter the MCTS action set.

## The mathematics implemented

Every MCTS iteration performs:

1. **Selection** through fully expanded nodes using UCT.
2. **Expansion** of exactly one untried legal action.
3. **Simulation** with uniformly sampled legal actions until terminal.
4. **Backpropagation** of the observed value to the root.

The selection formula is:

```text
UCT(s,a) = Q(s,a) + c * sqrt(ln(N(s)) / N(s,a))
```

- `Q(s,a)` is exploitation: the empirical mean outcome.
- `N(s)` is the parent visit count.
- `N(s,a)` is the selected child's visit count.
- `c` controls exploration.
- unvisited expanded children receive infinite priority so each is tried.

### Value perspective

Each node stores:

```text
Q(node) = value_sum / visits
```

from the perspective of the player to move at that node. In Tic-Tac-Toe, a child's value belongs to the opponent, so UCT negates the child's mean when the parent evaluates it. Backup also negates once per level. Clinic scheduling has one decision-maker, so neither selection nor backup changes the sign.

### Tree reuse

After a real action is played, its matching child becomes the next root. The child's visits, values, and descendants survive. If that action was not expanded or its state does not match the observed state, the engine creates a safe fresh root.

## Project structure

```text
src/mcts_lab/
  core/                 generic MCTS, nodes, protocol, traces
  environments/         Tic-Tac-Toe and clinic scheduling
  cli.py                Rich/Typer application
  serialization.py      JSON trace/export helpers
app/streamlit_app.py     interactive visualizer
configs/                 example YAML configuration
tests/                   unit and integration tests
```

## Implementation components in detail

This section maps the concepts in MCTS to the concrete modules in the project. It is the best place to start before reading the code.

### 1. Environment contract

File: `src/mcts_lab/core/environment.py`

`SearchEnvironment` defines the interface between the generic search algorithm and a problem domain. The MCTS engine only needs these operations:

- `initial_state()` creates the starting state;
- `legal_actions(state)` returns every and only legal choice;
- `next_state(state, action)` applies an action without mutating the parent state;
- `is_terminal(state)` identifies finished states;
- `current_player(state)` identifies whose perspective owns the node;
- `terminal_value(state, perspective)` returns a result in `[-1, 1]`;
- `heuristic_value(state, perspective)` evaluates a rollout stopped by a depth limit;
- `state_key(state)` provides a stable identity for tree-reuse checks;
- `action_label(action)` provides readable CLI and trace labels.

Because both environments implement this contract, the core MCTS code contains no Tic-Tac-Toe or clinic-specific logic.

### 2. Search node and statistics

File: `src/mcts_lab/core/node.py`

Each `Node` represents one state and stores:

- the immutable environment state and its key;
- the player or decision-maker to move;
- its parent and the action that created it;
- expanded children indexed by action;
- legal actions that have not yet been expanded;
- `visits`, corresponding to `N`;
- `value_sum`, corresponding to `W`;
- `mean_value = value_sum / visits`, corresponding to `Q`.

The node calculates the UCT score and converts a child's value into its parent's perspective. An unvisited child receives an infinite UCT score so it is sampled before visited alternatives are compared normally.

### 3. Search configuration

File: `src/mcts_lab/core/search.py`

`SearchConfig` controls:

- number of simulations per decision;
- UCT exploration constant;
- optional maximum rollout depth;
- whether tree reuse is enabled;
- deterministic random seed;
- number of detailed simulation traces to retain.

The same configuration type is used by the API, CLI, tests, and Streamlit application.

### 4. Pure MCTS engine

File: `src/mcts_lab/core/search.py`

`MCTS.search()` repeatedly performs the four phases:

1. `_select_and_expand()` follows UCT through fully expanded nodes.
2. It randomly selects one legal untried action and creates exactly one child.
3. `_rollout()` samples legal actions uniformly until terminal or the configured depth limit.
4. `_backpropagate()` updates `N`, `W`, and `Q` from the leaf to the root.

After the simulation budget is exhausted, the engine uses the **robust-child rule**: it selects the root action with the largest visit count. Mean value is used only as a tie-breaker.

The implementation is pure MCTS: it has no policy network, value network, PUCT prior, symmetry canonicalization, or transposition table.

### 5. Zero-sum and single-agent backup

The engine supports two value semantics through `environment.is_zero_sum`:

- Tic-Tac-Toe sets `is_zero_sum = True`. Moving to a parent changes players, so backup negates the value once per edge. When a parent evaluates a child, it also reads the negative of the child's mean value.
- Clinic scheduling sets `is_zero_sum = False`. Every node belongs to the scheduler, so values are propagated without a sign change.

Keeping this decision explicit avoids mixing game-specific negamax logic into the scheduling environment.

### 6. Legal-action masking

Action masking is implemented by the environments' `legal_actions()` methods rather than as a separate post-processing step.

- Tic-Tac-Toe returns only empty cells.
- Clinic scheduling returns only assignments that satisfy clinician specialty, clinician availability, room availability, duration, and scheduling-window constraints.

Illegal actions never become nodes, never receive UCT scores, and never appear in rollouts.

### 7. Tree reuse

File: `src/mcts_lab/core/search.py`, method `advance_root()`

After a real action is observed:

1. the engine calculates the resulting state's exact key;
2. it checks whether the corresponding child was already expanded;
3. if the child and state key match, the child is detached and promoted to root;
4. its visits, values, and descendants are retained;
5. if no matching child exists, a clean root is created.

This optimization saves previous search work without risking the reuse of statistics from the wrong state.

### 8. Tic-Tac-Toe environment

File: `src/mcts_lab/environments/tictactoe.py`

Important types and behavior:

- `TicTacToeState` is a frozen dataclass containing a nine-cell tuple and the player to move;
- `next_state()` creates a new state instead of changing the existing board;
- `winner()` checks the eight possible winning lines;
- `terminal_value()` returns `+1`, `0`, or `-1` for a specified player;
- `parse_state()` accepts notation such as `XX./OO./...` and rejects inconsistent positions;
- `board_rows()` prepares a readable board for the CLI.

The environment infers whose turn it is from mark counts when parsing a supplied position. X always moves first.

### 9. Clinic scheduling environment

File: `src/mcts_lab/environments/clinic_scheduling.py`

The main data components are:

- `Clinician` and `Room`, representing available resources;
- `AppointmentRequest`, containing specialty, duration, time window, priority, and expected no-show probability;
- `ClinicAction`, representing scheduling or deferral;
- `Assignment`, recording a processed request;
- `ClinicState`, storing the next request, occupied slots, and assignments;
- `ClinicConfig`, loading and validating YAML configuration;
- `ClinicEnvironment`, generating actions, transitions, rewards, and display rows.

The terminal reward combines:

```text
expected served priority
- waiting_weight * priority-weighted waiting
- defer_penalty * deferred priority
```

It is normalized to `[-1, 1]` so its scale is compatible with UCT. No-show probability contributes through expected attendance rather than real patient data.

### 10. Search tracing and JSON export

Files:

- `src/mcts_lab/core/tracing.py`
- `src/mcts_lab/serialization.py`

A retained simulation records:

- its selection path;
- the expanded action;
- every random rollout action;
- the leaf value;
- updated visits, value sums, and means during backup.

`serialization.py` converts a complete `SearchResult` into JSON-compatible data and writes exports while creating the destination directory when needed.

### 11. Interactive CLI

File: `src/mcts_lab/cli.py`

The Typer/Rich CLI provides:

- `play`: interactive human-versus-MCTS Tic-Tac-Toe;
- `solve`: analyze a supplied board;
- `benchmark`: compare MCTS and random agents;
- `trace`: export individual MCTS simulations;
- `schedule`: run MCTS, greedy, or random clinic scheduling;
- `app`: launch the Streamlit interface.

Rich panels, tables, colors, prompts, status spinners, and validation messages make the search behavior visible without changing the core algorithm.

### 12. Streamlit visualizer

File: `app/streamlit_app.py`

The application contains:

- an interactive board and MCTS move button;
- root visit/value statistics;
- a tree inspector with complete simulation traces;
- an adjustable UCT formula laboratory;
- clinic scheduling with MCTS and baseline comparisons;
- explanations of backup perspective and tree reuse.

Streamlit calls the same package classes used by the CLI; it does not contain a second MCTS implementation.

### 13. Configuration files

Files:

- `configs/tictactoe.yaml`
- `configs/clinic.yaml`

The clinic YAML is the primary editable example. It defines time slots, clinicians, specialties, rooms, requests, time windows, durations, priority weights, expected no-show probabilities, and reward weights.

### 14. Test suite

Directory: `tests/`

- `test_tictactoe.py` checks rules, immutability, parsing, masking, wins, and perspectives;
- `test_selection_and_backup.py` checks UCT, visits, action legality, and zero-sum backup;
- `test_tree_reuse.py` checks child promotion, safe fallback, and disabled reuse;
- `test_clinic_constraints.py` checks capacity rules, rewards, single-agent backup, and completed schedules;
- `test_tracing_and_serialization.py` checks phase traces and JSON round trips;
- `test_cli.py` checks help, JSON solving, and invalid-input exit codes.

### End-to-end execution flow

For either environment, a complete decision follows this path:

```text
CLI or Streamlit
  -> construct environment and SearchConfig
  -> create MCTS engine
  -> set or reuse the root state
  -> run repeated MCTS simulations
       -> legal-action masking
       -> UCT selection
       -> one-child expansion
       -> random rollout
       -> perspective-aware backup
  -> choose the most-visited root action
  -> apply the real action in the environment
  -> promote the matching child for tree reuse
  -> display or export results
```

## Installation

Use Python 3.11 or newer. From this directory:

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

If PowerShell blocks activation, you can call the virtual-environment interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

### Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## CLI run guide

Display help:

```bash
mcts-lab --help
```

If the console entry point is unavailable, every command can be run as:

```bash
python -m mcts_lab --help
```

### Play interactively

```bash
mcts-lab play tictactoe --human X --simulations 1500 --seed 42
```

Useful controls:

```bash
mcts-lab play tictactoe --human O --simulations 3000 --exploration 1.2
mcts-lab play tictactoe --human X --no-reuse
```

Empty squares display numbers 1-9. The CLI renders MCTS's chosen move, root value, elapsed time, and child UCT statistics after every AI decision.

### Solve a position

```bash
mcts-lab solve "XX./OO./..." --simulations 2000 --seed 7
mcts-lab solve "X.O/.../..." --simulations 2000 --json
```

Board notation uses `X`, `O`, and `.`. Slashes are optional.

### Benchmark agents

```bash
mcts-lab benchmark --x-agent mcts --o-agent random --games 100 --simulations 500 --seed 42
mcts-lab benchmark --x-agent mcts --o-agent mcts --games 50 --simulations 1000
```

### Export detailed search traces

```bash
mcts-lab trace ".../.../..." --simulations 100 --trace-simulations 10 --output outputs/tree-trace.json
```

Each retained simulation records its selection path, expanded action, random rollout, leaf value, and leaf-to-root statistic updates.

### Build a synthetic clinic schedule

```bash
mcts-lab schedule --config configs/clinic.yaml --method mcts --simulations 1500 --seed 42
mcts-lab schedule --config configs/clinic.yaml --method greedy
mcts-lab schedule --config configs/clinic.yaml --method random --export outputs/random-schedule.json
```

The CLI prints the complete schedule and decomposes its reward into expected served priority, waiting, deferrals, raw score, and normalized reward.

Edit `configs/clinic.yaml` to change:

- time slots;
- clinicians and specialties;
- rooms;
- synthetic appointment requests;
- request windows, duration, priority, and expected no-show probability;
- waiting and deferral reward weights.

`earliest_slot` and `latest_slot` are zero-based indices into `slots`; `latest_slot` is the latest allowed **start**.

## Streamlit visualizer

Launch through the CLI:

```bash
mcts-lab app
```

or directly:

```bash
streamlit run app/streamlit_app.py
```

The visualizer contains:

- an interactive Tic-Tac-Toe board;
- a root-statistics and simulation-trace inspector;
- an adjustable UCT formula laboratory;
- clinic schedule generation with MCTS, greedy, and random methods;
- concise explanations of value perspective and tree reuse.

## Tests

The test code is in `tests/`. It covers rules, immutable transitions, legal-action masking, UCT, zero-sum backup, single-agent backup, visit accounting, tree reuse, clinic constraints, trace serialization, and CLI behavior.

The implementation was delivered without executing verification tests, per request. When you are ready to verify it yourself:

```bash
pytest
```

For coverage:

```bash
pytest --cov=mcts_lab --cov-report=term-missing
```

## Suggested first exploration

1. Run `mcts-lab solve "XX./OO./..." --simulations 50` and inspect the move table.
2. Repeat with 500 and 5,000 simulations; watch visit concentration change.
3. Play once with tree reuse and once with `--no-reuse`.
4. Export ten traces and follow one complete MCTS iteration.
5. Run the clinic example with `mcts`, `greedy`, and `random`, exporting each result for comparison.
