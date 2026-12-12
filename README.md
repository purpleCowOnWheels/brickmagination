# brickplan

Turn an image or description into a buildable LEGO model and instructions. See `docs/PLAN.md`.

## Install

```
uv sync
uv run python -m bricknet fetch-meshes   # ~1 GB collider meshes, needed by collision/stability checks
```

On macOS with recent clang, `pybullet` fails to compile unless you set a flag:

```
CFLAGS="-Dfdopen=fdopen" uv sync
```

Rendering uses LPub3D (`/Applications/LPub3D.app`); tests that need it are skipped if it is missing.

## Build a model from a description or image (Phase 3)

```
echo 'GEMINI_API_KEY=...' > .env        # git-ignored; read by providers.py, never logged or written to runs
uv run brickplan build --prompt "a small red house with a sloped roof and a door" --model gemini-4-hydrogen
uv run brickplan build --prompt "a small red house" --image reference.png --model gemini-4-hydrogen
uv run brickplan compare --prompt "a simple green tree" --models gemini-4-hydrogen,gemini-4-neon
```

Each run writes `runs/<timestamp>-<slug>-<model>/` with the prompt, brief, every build script version and engine
report, every render, `transcript.jsonl`, the final `build.py` and `model.mpd`, and `result.json`
(valid, parts, turns, tokens, seconds, stop reason). `compare` writes `comparison.md` and a contact sheet.

The model places bricks only through the engine (`brickagent` plus the small grid helper `brickplan.kit.put`).
**Build scripts are untrusted model-written Python run locally.** They run in a subprocess with the run folder as
working directory, a timeout, and any environment variable whose name contains KEY, TOKEN, SECRET or PASSWORD
removed. That is not a sandbox: they can still read and write files your user can. Run it on a machine where that
is acceptable.

LPub3D is used for renders and allows only one instance at a time in practice: a long PDF export started elsewhere
blocks renders until it finishes.

### One command: description or image to instructions PDF

```
uv run brickplan run --prompt "a small yellow duck" --model gemini-4-hydrogen
uv run brickplan run --image ref.png --prompt "the object in the image" --model gemini-4-neon --max-parts 60
uv run brickplan instructions runs/<run-folder>      # PDF from an existing run, no model call
```

`run` = brief, build loop, then the instructions booklet in the same run folder (`<subject>_instructions.pdf`,
`<subject>_cover.png`, `<subject>.mpd`; the reference image goes on the cover). `instructions` takes a run folder or
its `build.py` / `model.mpd`; it rebuilds the model from `build.py` under the run's `palette.json` in a scrubbed
subprocess (it needs `build.py`, not just an .mpd).

- **Key:** put `GEMINI_API_KEY=...` in the git-ignored `.env` (or the environment). Hydrogen has a free tier; neon and
  carbon need a paid key. `gemini-4-argon` is retired (404).
- **Timing (this Mac, see `docs/findings-phase3.md`):** the model build takes about 2 to 25 minutes depending on the
  model (hydrogen about 3 to 5 min, neon 3 to 10, carbon 6 to 24). The booklet adds several minutes: every step page is
  an LPub3D launch of several seconds.
- **LPub3D:** all launches go through `src/brickplan/lpub.py` (one lock, timeout, retries,
  `-ApplePersistenceIgnoreState YES`). Never pass `--fade-steps` or `--highlight-step`: they persist in your LPub3D
  preferences and slow every later launch.

### Run caps (cost, time, turns)

Every `build`, `run` and `compare` model run is bounded. The caps are printed when the run starts and the totals when it ends (stderr), and recorded in `result.json`.

| flag | default | meaning |
|---|---|---|
| `--max-turns` | 25 | model turns |
| `--max-cost` | 3.00 | USD per model run, estimated from cumulative input+output tokens (brief call included) with the price table in `providers.py`; Gemini 4 input is counted at 1.25x as the pricing page says, so the estimate errs high |
| `--max-total-tokens` | 1,000,000 | used **instead of** `--max-cost` for a model with no known price (the run output says so) |
| `--wall-clock` | 1800 s | checked before every call; each API call's timeout is also capped to the time left (never below 60 s) and no retry starts past the deadline |
| `--max-output-tokens` | 250,000 | total output (thinking included) |
| `--max-renders` | 20 | `view` calls (each renders and sends an image; the result says how many remain) (images drive input tokens) |

The loop checks the caps before each model call and stops with `stop_reason` `max_cost`, `max_total_tokens`, `wall_clock`, `max_output_tokens` or `max_turns`. When a run stops on any cap (or an error) after at least one valid build exists, the **last valid build is kept**: `valid` is true, `kept_version` says which, and `stop_reason` shows the cap.

The model is told the limits in its first message and every tool result ends with a line such as
`[budget: turns 7/25, cost $1.12/$3.00, time 540/1800 s, renders 3/20, last valid build build_05 (57 parts)]`.
When the tightest budget (turns, cost or tokens, time, output tokens) passes 75% it is told to stop exploring and converge; at 90% (or 2 turns left) to make only the fixes needed for validity and call `finish`. The wording says whether a valid build already exists.
