# isaac-rl

Train a PPO agent to play The Binding of Isaac: Repentance. The immediate benchmark is clearing the first floor boss and descending in natural runs. Later benchmarks cover consecutive floors and route-specific endings.

## Setup

1. Install Repentance and enable the game's debug console. Run the game with `--luadebug` so the mod can use LuaSocket.
2. Install the contents of `mod/` in the game's `mods/isaac_rl_bridge/` directory and enable the mod. Deploy the Lua and Python files together because they share a versioned state packet.
3. From the mod directory, install the Python dependencies with `python -m pip install -r requirements.txt`.

The PowerShell launcher uses the Windows Steam installation by default. Set `-GameDir` for another install location. If starting a game instance manually, set its `ISAAC_RL_PORT` and `ISAAC_RL_BOSS` environment variables before launch. Without overrides, the mod runs a full floor on local port 5555. A local `port.txt` can set the manual port.

## Training and evaluation

```powershell
# One full-run client for a smoke run.
.\run_training.ps1 -Envs 1 -Steps 2048

# Twelve training clients, including three first-floor boss arenas.
.\run_training.ps1 -Envs 12 -BossEnvs 3 -FromV2

# Use the same budget and split for a fresh-weight comparison.
.\run_training.ps1 -Envs 12 -BossEnvs 3 -Fresh
```

The launcher defaults to three arena workers when enough instances are available. Use `-BossEnvs 0` for a full-run-only comparison. Full-run workers keep health, items, and resources through room and floor transitions. Training workers report optional stall resets separately from deaths. Set `-StallTicks 2700` to add a 90-second gameplay limit without progress. `-FrameRepeat 4` holds each action for four game updates. Set `-FrameRepeat 6` in a separate checkpoint directory to compare with the previous cadence.

The trainer resumes v5 by default. If no v5 checkpoint exists, it can warm-start the actor from the local `ppo_isaac_v2_best.pt` with a fresh critic and optimizer. Pass `-FromV2` to choose that actor explicitly. The PowerShell launcher stores `-Fresh` runs in a separate directory by default. Use `-CheckpointDir` to name an experiment directory.

The launcher waits for Python to load the checkpoint and reserve the ports before it opens Isaac. Keep PowerShell open to see startup errors and Isaac exit codes. If automatic menu input fails, add `-ManualStart` to a single-instance run and start a new run in the window that opens.

Supply a seed file containing one Isaac seed such as `ABCD EFGH` per line. Keep those seeds out of training and use another seed set for a final performance estimate. With `-EvalSeeds`, a separate full-run client evaluates checkpoints every `-EvalEvery` updates and at the end. Without that file, the best checkpoint is selected from training outcomes. To compare saved checkpoints on the same seeds, run evaluation separately for each checkpoint directory.

```powershell
.\run_training.ps1 -Envs 12 -BossEnvs 3 -EvalSeeds .\heldout.txt
.\run_training.ps1 -EvalOnly -EvalSeeds .\heldout.txt -CheckpointDir .\checkpoints
```

Compare descents per run, boss clears per entry, treasure actually picked up, and hearts lost by damage source. Runs that hit the evaluation budget are reported as time limits. Keep the game version, difficulty, unlock state, and frame repeat fixed when comparing checkpoints.

## Implementation

- `main.lua` sends Isaac's state and events once per action over a lockstep TCP connection. Damage is recorded after checking for an HP loss. The bridge sends boss and room clears, floor transitions, and game outcomes separately.
- `isaac_env.py` supplies a goal from the explored floor graph and uses keys to route to locked treasure rooms. The policy observes nearby contact threats, projectiles, hazards, obstacles, and its current weapon stats. Movement and cardinal shooting remain separate discrete controls.
- `train_ppo.py` handles PPO, episode accounting, and checkpoint selection. It resets ended vector slots explicitly and uses the actual final state to bootstrap time-limited transitions.
