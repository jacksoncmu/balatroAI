# Balatro win-rate agent

The agent plays Red Deck at White Stake and stops when it beats the ante 8 boss or loses. It uses score previews from Jackdaw, a small model trained on expert card selections, and a shop and risk policy tuned through repeated simulated runs.

The policy receives the player-visible game state, including the unordered deck view. Jackdaw reconstructs a separate planning state with stand-in randomness and draw order. The game runner keeps the true seed and RNG outside the policy.

## Run

The commands below use PowerShell and 64-bit Python 3.12 or newer on Windows. For this workspace, the installed dependencies already work with `$env:PYTHONPATH = (Join-Path $PWD '.deps/site')`.

```powershell
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python play.py
.venv/Scripts/python run.py evaluate --model runs/model.json --output runs/new-evaluation.json --runs 500 --baselines
```

`play.py` generates a new seed by default. Supply `--seed` to replay a run. Its JSON result includes the outcome and action tape. Pass `--legality balatrobot` to use the action set supported by the real-game API. Benchmarks count action-limit truncations as losses and report a Wilson 95% confidence interval. The evaluation command saves the seed list alongside the report for replay.

## Play in the game

With BalatroBot v1.5.2 running, `python play.py --backend live` starts a fresh run through its local API. Add `--attach` to take over a manually started Red Deck, White Stake run at its first blind-selection screen. The client checks for divergence against its game-state shadow and writes diagnostic files under `runs/work/divergences`. A fresh run replaces any run currently open in that BalatroBot instance.

On this machine, `python play.py --backend lua` runs the Lua in the local `Balatro` folder with the LuaJIT DLL from the Steam installation. The reference harness uses an isolated settings folder and unlocks card availability in memory. On another setup, pass `--game-dll`, `--game-src`, `--exact` (RealMyth21's harness, commit `98ade1a`), and `--balatrobot` (coder's v1.5.2 checkout) as needed. The local Lua runner avoids modifying the Steam install or the player's save profile.

## Retrain

Download the nine `train-*.parquet` and two `validation-*.parquet` files from `data/expert_decisions` at the pinned revision below into one directory. These commands fit the demonstration model and tune the policy.

```powershell
python imitation.py .deps/demonstrations runs/work/imitation.json
python run.py train --imitation runs/work/imitation.json --output runs/new-model.json --workers 8
```

The demonstration model ranks played or discarded cards from their visible features. The dataset's training split has no Red Deck, White Stake examples. The fit emphasizes Red Deck and White Stake where each is available, and gameplay training uses the target configuration throughout. Evolutionary search compares policies on common training seeds, ranks them by wins with blinds beaten as a tiebreaker, and selects a checkpoint on separate validation seeds. Use `--resume` to start a new search from an existing checkpoint.

## Red Deck curriculum through Gold Stake

The main long-running trainer uses Forkei's packed Rust vector environment, an expert-policy imitation warm start, and PPO on the local GPU. Each stake starts from the previous stake's qualified checkpoint. To advance, the agent must beat ante 8 in at least 570 of 600 fresh seeded runs in each of two independent test batches. Screens and promotion tests use the full unlock pool with tactical search disabled.

```powershell
.\native\start-forkei.ps1            # -ChunkSteps 15000000 by default
Get-Content runs/forkei/status.json -Raw
```

Each chunk resumes from the latest checkpoint with its optimizer state, then runs a 160-game screen. Forkei's published curve is a useful yardstick: mean ante about 5.5 at 100M steps, 35–41% wins at 300M, 81% at 847M, and 95% White after roughly 1B steps. At about 3,800 steps per second on this laptop GPU, 1B steps takes about three days of continuous training.

Forkei's source is under `.deps/forkei/source` at commit `227a83b`. The CUDA PyTorch install is under `.deps/cuda`. Use `.\native\build-forkei.ps1` to rebuild the Rust binding in `.deps/forkei/quality-site` while the trainer is stopped.

The PPO objective includes blind progress, a bonus for the deepest ante reached on a loss, and the ante-8 win reward. A win earns up to another 0.06 reward from three signals measured before the run ends: peak single-hand score, peak total score in any round, and total money earned over the run. Money earned adds up every increase in dollars, so spending doesn't reduce it. A run that earns $1,000 and spends $999 scores higher than one that earns $500 and keeps it. The score and money terms are logarithmic and capped ($1,000 for money). Each stake gate counts wins on fresh seeds.

In the first three stakes, once PPO has four million steps at the current stake, about 30% of training episodes restart from positions the policy reached naturally in antes 5–8. Each restart samples a new hidden future. Full-run evaluation and promotion always start at ante 1. On White Stake, a supervised challenger can learn from complete expert wins. It replaces the PPO starting checkpoint only if it gains at least three wins on a separate, paired screening batch. Any promotion still requires the two 600-run tests.

The independent Jackdaw curriculum uses the native engine with compiled hand search and shop forecasts. Its forecasts sample hypothetical deals from the player-visible deck composition. It keeps the full legal action set and uses the same 95% stake gates.

```powershell
.\native\start-training.ps1 -Workers 5
Get-Content runs/curriculum/status.json -Raw
```

The portable checkpoint won 207 of 600 unseen White Stake runs. The native forecast checkpoint won 124 of 300 fresh runs in a separate evaluation. To play using that checkpoint, set the native extension first in the module search path.

```powershell
$env:PYTHONPATH = "$(Join-Path $PWD '.deps/native/site');$(Join-Path $PWD '.deps/site')"
python play.py --model runs/native-model.json
```

The contextual challenger estimates which hands are realistic from the visible deck composition and compares their scoring potential with the current hand levels and Jokers. The fixed `pair_bias` is used only when reproducing older checkpoint behavior. The paired comparison in `runs/hand-plan-comparison.json` covers 200 identical White Stake seeds for both policies and includes the winning runs' peak hands, peak rounds, and cash.

Create a file named `STOP` in the relevant run directory to stop after the current training block. Remove it before relaunching to resume. The Jackdaw extension can be rebuilt with `.\native\build.ps1` using the cached toolchain, checkout and dependencies.

## Sources

- Simulator, score previews, and baseline. [Jackdaw v0.3.2](https://github.com/TylerFlar/jackdaw-balatro/releases/tag/v0.3.2)
- Game control and local Lua validation. [BalatroBot v1.5.2](https://github.com/coder/balatrobot/tree/v1.5.2) · [RealMyth21's reference harness](https://github.com/RealMyth21/balatro-bot/tree/98ade1a/engine)
- Alternative PPO stack reviewed during design. [balatroagent](https://github.com/jahankazimi078/balatroagent)
- Vectorized Rust environment, expert policy, and PPO trainer. [Forkei's BalatroAI](https://github.com/Forkei/BalatroAI/tree/227a83b75a53a277c4aeac2636b6c3f3a01fe823)
- Expert demonstrations by Marco Costa, CC BY 4.0. [Balatro Imitation Learning](https://huggingface.co/datasets/marco-costa-ml/balatro-imitation-learning/tree/8f858b01a35c2099d18f9f8ff4d00788e965de45/data/expert_decisions)
