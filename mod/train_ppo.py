"""Train PPO on parallel Isaac instances and score checkpoints by game outcomes."""

from __future__ import annotations

import argparse
from collections import deque
from functools import partial
from pathlib import Path
import time

from gymnasium.vector import AsyncVectorEnv, AutoresetMode
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from isaac_env import DAMAGE_SOURCES, IsaacCombatEnv, SEED_PATTERN


CHECKPOINT_VERSION = 5
PREFIX = "ppo_isaac_v5"
LEGACY_V2 = Path(__file__).resolve().parent / "checkpoints" / "ppo_isaac_v2_best.pt"


def layer(inputs, outputs, gain=np.sqrt(2)):
    result = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(result.weight, gain)
    nn.init.zeros_(result.bias)
    return result


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()

        def trunk():
            return nn.Sequential(layer(IsaacCombatEnv.OBS_DIM, 256), nn.Tanh(),
                                 layer(256, 256), nn.Tanh())

        self.actor_trunk, self.critic_trunk = trunk(), trunk()
        self.move_head = layer(256, len(IsaacCombatEnv.MOVE_MAP), 0.01)
        self.shoot_head = layer(256, len(IsaacCombatEnv.SHOOT_MAP), 0.01)
        self.critic = layer(256, 1, 1.0)

    def get_value(self, obs):
        return self.critic(self.critic_trunk(obs)).squeeze(-1)

    def get_action_and_value(self, obs, action=None, greedy=False):
        hidden = self.actor_trunk(obs)
        move = Categorical(logits=self.move_head(hidden))
        shoot = Categorical(logits=self.shoot_head(hidden))
        if action is None:
            choice = (move.probs.argmax(dim=-1), shoot.probs.argmax(dim=-1)) if greedy else (
                move.sample(), shoot.sample()
            )
            action = torch.stack(choice, dim=-1)
        log_prob = move.log_prob(action[:, 0]) + shoot.log_prob(action[:, 1])
        return action, log_prob, move.entropy() + shoot.entropy(), self.get_value(obs)


def warm_start_v2(policy, path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    source = checkpoint.get("model_state_dict", checkpoint)
    target = policy.state_dict()
    for name in target:
        if not name.startswith(("actor_trunk.", "move_head.", "shoot_head.")):
            continue
        weights = source[name]
        if name == "actor_trunk.0.weight":
            expected = (target[name].shape[0], IsaacCombatEnv.V2_OBS_DIM)
            if weights.shape != expected:
                raise ValueError(f"Expected v2 input weights shaped {expected}, got {tuple(weights.shape)}")
            target[name].zero_()
            target[name][:, :IsaacCombatEnv.V2_OBS_DIM].copy_(weights)
        else:
            if target[name].shape != weights.shape:
                raise ValueError(f"Incompatible v2 actor layer {name}")
            target[name].copy_(weights)
    policy.load_state_dict(target)
    print(f"[PPO] Warm-started actor from {path} (source steps {checkpoint.get('total_steps', 0):,}).",
          flush=True)


def save_checkpoint(path, policy, optimizer, steps, generation, session, best, score_basis, frame_repeat):
    temporary = path.with_suffix(".tmp")
    torch.save({
        "format": CHECKPOINT_VERSION, "model_state_dict": policy.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(), "total_steps": steps,
        "generation": generation, "session": session, "best": best,
        "score_basis": score_basis, "frame_repeat": frame_repeat,
    }, temporary)
    temporary.replace(path)


def load_v5(path, policy, optimizer, args, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("format") != CHECKPOINT_VERSION:
        raise ValueError(f"{path} is not a v5 checkpoint. Use --from-v2 for the legacy actor.")
    if checkpoint["frame_repeat"] != args.frame_repeat:
        raise ValueError("Checkpoint frame repeat differs from this run. Use a separate warm-start experiment.")
    if args.reset_critic:
        actor = {k: v for k, v in checkpoint["model_state_dict"].items() if not k.startswith("critic")}
        policy.load_state_dict(actor, strict=False)
    else:
        policy.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", "--num-envs", type=int, default=12)
    parser.add_argument("--boss-envs", type=int, default=3, help="Trailing training instances that start in boss rooms")
    parser.add_argument("--steps", "--total-steps", type=int, default=4_000_000)
    parser.add_argument("--port", "--base-port", type=int, default=5555)
    parser.add_argument("--frame-repeat", type=int, default=4)
    parser.add_argument("--stall-ticks", type=int, default=0, help="Optional training stagnation limit")
    parser.add_argument("--max-run-ticks", type=int, default=0, help="Full-run training limit, 0 disables")
    parser.add_argument("--rollout-steps", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--gamma", type=float, default=0.993)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.02)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--v2-checkpoint", type=Path, default=LEGACY_V2)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", type=Path)
    source.add_argument("--from-v2", action="store_true")
    source.add_argument("--fresh", action="store_true")
    parser.add_argument("--no-from-v2", action="store_true", help="Disable the automatic v2 fallback")
    parser.add_argument("--reset-critic", action="store_true")
    parser.add_argument("--continue-session", action="store_true", help="Reuse a resumed checkpoint's step budget")
    parser.add_argument("--eval-seeds", type=Path, help="Fixed held-out seeds, one ABCD EFGH per line")
    parser.add_argument("--eval-every", type=int, default=50, help="PPO updates between held-out evaluations")
    parser.add_argument("--eval-max-ticks", type=int, default=54_000)
    parser.add_argument("--eval-only", action="store_true", help="Evaluate a checkpoint on a single floor client")
    parser.add_argument("--seed", type=int, default=42, help="Policy and training RNG seed")
    parser.add_argument("--launcher-ready-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 0 <= args.boss_envs <= args.envs or args.envs < 1:
        parser.error("--boss-envs must be between 0 and --envs")
    if not 1 <= args.frame_repeat <= 12:
        parser.error("--frame-repeat must be between 1 and 12")
    if min(args.steps, args.rollout_steps, args.minibatch_size, args.update_epochs, args.eval_every,
           args.eval_max_ticks) < 1 or min(args.stall_ticks, args.max_run_ticks) < 0:
        parser.error("Step budgets, training sizes and evaluation intervals must be valid")
    if args.eval_only and not args.eval_seeds:
        parser.error("--eval-only requires --eval-seeds")
    return args


def read_seeds(path):
    if path is None:
        return ()
    seeds = tuple(" ".join(line.upper().split()) for line in path.read_text(encoding="utf-8-sig").splitlines()
                  if line.strip() and not line.lstrip().startswith("#"))
    if not seeds or len(set(seeds)) != len(seeds) or any(not SEED_PATTERN.fullmatch(seed) for seed in seeds):
        raise ValueError("Evaluation file must contain unique Isaac seeds in ABCD EFGH format")
    return seeds


def advantages_for_rollout(rewards, values, next_values, terminal, truncated, valid, gamma, lam):
    """Bootstrap genuine timeouts while breaking traces at every episode boundary."""
    advantages = torch.zeros_like(rewards)
    carry = torch.zeros_like(rewards[0])
    for step in reversed(range(len(rewards))):
        bootstrap = valid[step] & ~terminal[step]
        trace = bootstrap & ~truncated[step]
        delta = rewards[step] + gamma * next_values[step] * bootstrap - values[step]
        carry = torch.where(valid[step], delta + gamma * lam * carry * trace, 0.0)
        advantages[step] = carry
    return advantages


def tensor(obs, device):
    return torch.as_tensor(obs, dtype=torch.float32, device=device)


def summary(episodes):
    count = len(episodes)
    if not count:
        return (0.0,) * 5
    wins = sum(ep["reason"] == "win" for ep in episodes) / count
    descents = sum(ep["descents"] > 0 for ep in episodes) / count
    entries = sum(ep["first_boss_entered"] for ep in episodes)
    kills = sum(ep["first_boss_killed"] for ep in episodes) / max(1, entries)
    items = sum(ep["treasure_items"] > 0 for ep in episodes) / count
    contact = sum(ep["contact"] for ep in episodes) / count
    return tuple(float(value) for value in (wins, descents, kills, items, -contact))


def print_summary(label, episodes, arena=False):
    if not episodes:
        print(f"{label}: no completed episodes", flush=True)
        return
    wins, descents, kills, items, _ = summary(episodes)
    entries = sum(ep["first_boss_entered"] for ep in episodes)
    health = " ".join(f"{source}={np.mean([ep[source] for ep in episodes]) / 2:.2f}"
                      for source in DAMAGE_SOURCES)
    combat = f"First boss clear {kills:.0%} ({entries} entries)"
    progress = f"Win {wins:.0%} | Descent {descents:.0%} | Treasure pickup {items:.0%} | "
    stalls = [ep for ep in episodes if ep["reason"] == "stall"]
    start_stalls = sum(ep["rooms"] == 1 for ep in stalls)
    progress += f"Stalls {len(stalls)} ({start_stalls} in start room) | "
    print(f"{label} n={len(episodes)} | {'' if arena else progress}{combat} | Hearts lost/run {health}", flush=True)


def print_episode(label, info):
    print(f"{label} {info['seed']} | {info['reason']} | {info['steps']} steps | rooms {info['rooms']} | "
          f"boss {info['boss_id']} ({info['boss_kills']}/{info['boss_entries']}) | "
          f"descents {info['descents']} | items {info['items']} ({info['treasure_items']} treasure) | "
          f"keys picked up {info['keys_picked_up']}", flush=True)


def evaluate(policy, env, seeds, device):
    results = []
    for seed in seeds:
        for _ in range(3):
            obs, _ = env.reset(options={"game_seed": seed})
            while True:
                with torch.no_grad():
                    action, _, _, _ = policy.get_action_and_value(tensor(obs[None], device), greedy=True)
                obs, _, terminated, truncated, info = env.step(action[0].cpu().numpy())
                if terminated or truncated:
                    print_episode("[Eval]", info)
                    break
            if info["valid"]:
                results.append(info)
                break
        else:
            raise RuntimeError(f"Evaluation failed three times for seed {seed}")
    print_summary("[Held-out]", results)
    return summary(results)


def optimize(policy, optimizer, args, obs, actions, log_probs, advantages, returns, valid, entropy_coef):
    indices = np.flatnonzero(valid.flatten().cpu().numpy())
    if not len(indices):
        return float("nan")
    obs = obs.flatten(0, 1)
    actions = actions.flatten(0, 1)
    log_probs, advantages, returns = (batch.flatten() for batch in (log_probs, advantages, returns))
    losses = []
    for _ in range(args.update_epochs):
        np.random.shuffle(indices)
        for start in range(0, len(indices), args.minibatch_size):
            batch = indices[start:start + args.minibatch_size]
            _, new_log_prob, entropy, value = policy.get_action_and_value(obs[batch], actions[batch])
            ratio = (new_log_prob - log_probs[batch]).exp()
            adv = advantages[batch]
            if len(batch) > 1:
                adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
            clipped = ratio.clamp(1.0 - args.clip_coef, 1.0 + args.clip_coef)
            policy_loss = -torch.minimum(ratio * adv, clipped * adv).mean()
            value_loss = 0.5 * (value - returns[batch]).square().mean()
            loss = policy_loss + args.vf_coef * value_loss - entropy_coef * entropy.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
            optimizer.step()
            losses.append(loss.item())
    return float(np.mean(losses))


def train(args, envs, eval_env, seeds, policy, optimizer, device, steps, generation, session, best, score_basis):
    floor_count = args.envs - args.boss_envs
    latest = args.checkpoint_dir / f"{PREFIX}_latest.pt"
    best_path = args.checkpoint_dir / f"{PREFIX}_best.pt"
    floors, arenas = deque(maxlen=100), deque(maxlen=100)
    start, goal = session
    # Autoreset is disabled so we can bootstrap external time limits from their
    # last observation. Stalls are training failures and keep a zero continuation value.
    obs, _ = envs.reset()
    obs = tensor(obs, device)
    update = 0
    try:
        while steps < goal:
            started = time.monotonic()
            remaining = max(1, (goal - steps + args.envs - 1) // args.envs)
            length = min(args.rollout_steps, remaining)
            shape = (length, args.envs)
            observations = torch.empty((*shape, IsaacCombatEnv.OBS_DIM), device=device)
            actions = torch.empty((*shape, 2), dtype=torch.long, device=device)
            rewards, log_probs, values, timeout_values = (torch.zeros(shape, device=device) for _ in range(4))
            terminal, truncated, valid = (torch.empty(shape, dtype=torch.bool, device=device) for _ in range(3))
            progress = min(1, (steps - start) / max(1, goal - start))
            for group in optimizer.param_groups:
                group["lr"] = args.lr * (1 - 0.5 * progress)
            for t in range(length):
                observations[t] = obs
                with torch.no_grad():
                    actions[t], log_probs[t], _, values[t] = policy.get_action_and_value(obs)
                next_obs, reward, terminated, shortened, infos = envs.step(actions[t].cpu().numpy())
                valid_np = infos["valid"]
                timeouts = shortened & ~terminated & valid_np & (infos["reason"] == "time_limit")
                if np.any(timeouts):
                    with torch.no_grad():
                        timeout_values[t, timeouts] = policy.get_value(tensor(next_obs[timeouts], device))
                rewards[t] = tensor(reward, device)
                terminal[t] = torch.as_tensor(terminated, device=device)
                truncated[t] = torch.as_tensor(shortened, device=device)
                valid[t] = torch.as_tensor(valid_np, device=device)
                steps += int(valid_np.sum())

                done = terminated | shortened
                for i in np.flatnonzero(done):
                    info = {key: val[i] for key, val in infos.items() if not key.startswith("_")}
                    print_episode(f"[{'Arena' if i >= floor_count else 'Floor'} {i}]", info)
                    if info["valid"]:
                        (arenas if i >= floor_count else floors).append(info)
                if np.any(done):
                    next_obs, _ = envs.reset(options={"reset_mask": done})
                obs = tensor(next_obs, device)

            with torch.no_grad():
                next_values = torch.cat((values[1:], policy.get_value(obs)[None]))
                next_values = torch.where(truncated & ~terminal & valid, timeout_values, next_values)
                advantages = advantages_for_rollout(rewards, values, next_values, terminal, truncated,
                                                    valid, args.gamma, args.gae_lambda)
            if not torch.any(valid):
                raise ConnectionError("No valid transitions in the rollout")
            loss = optimize(policy, optimizer, args, observations, actions, log_probs, advantages,
                            advantages + values, valid, args.ent_coef * (1 - 0.6 * progress))
            generation += 1
            update += 1
            fps = int(valid.sum().item() / max(time.monotonic() - started, 0.001))
            print(f"Gen {generation} | {steps:,}/{goal:,} valid steps | FPS {fps} | PPO loss {loss:+.4f}", flush=True)
            print_summary("[Training floors]", floors)
            if args.boss_envs:
                print_summary("[Training arenas]", arenas, arena=True)

            score = None
            if seeds and (update % args.eval_every == 0 or steps >= goal):
                score = evaluate(policy, eval_env, seeds, device)
            elif not seeds:
                episodes = floors if floor_count else arenas
                if len(episodes) >= 15:
                    score = summary(episodes)
            if score is not None and (best is None or score > tuple(best)):
                best = score
                save_checkpoint(best_path, policy, optimizer, steps, generation, session, best, score_basis, args.frame_repeat)
                print(f"[PPO] Saved {'held-out' if seeds else 'training-progress'} best: {best_path}", flush=True)
            save_checkpoint(latest, policy, optimizer, steps, generation, session, best, score_basis, args.frame_repeat)
    except KeyboardInterrupt:
        # The latest completed update is already saved. A partial rollout does
        # not advance the checkpoint's step count.
        print("\n[PPO] Interrupted", flush=True)
        return


def main():
    args = parse_args()
    if args.from_v2 and not args.v2_checkpoint.is_file():
        raise SystemExit(f"[PPO] v2 checkpoint missing at {args.v2_checkpoint}")
    seeds = read_seeds(args.eval_seeds)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = ActorCritic().to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    latest = args.checkpoint_dir / f"{PREFIX}_latest.pt"
    best_path = args.checkpoint_dir / f"{PREFIX}_best.pt"
    resume = args.resume
    if resume is None and not (args.fresh or args.from_v2):
        candidates = (best_path, latest) if args.eval_only else (latest, best_path)
        resume = next((path for path in candidates if path.is_file()), None)

    checkpoint = None
    if resume is not None:
        checkpoint = load_v5(resume, policy, optimizer, args, device)
        print(f"[PPO] Resumed {resume} at {checkpoint['total_steps']:,} steps", flush=True)
    elif args.from_v2 or (not args.fresh and not args.no_from_v2 and args.v2_checkpoint.is_file()):
        warm_start_v2(policy, args.v2_checkpoint, device)
    elif args.eval_only:
        raise ValueError("Evaluation needs a v5 checkpoint or a v2 actor")
    else:
        print("[PPO] Starting from fresh weights", flush=True)

    env = partial(IsaacCombatEnv, frame_repeat=args.frame_repeat)
    if args.eval_only:
        with env(port=args.port, stall_ticks=0, max_run_ticks=args.eval_max_ticks) as eval_env:
            if args.launcher_ready_file is not None:
                eval_env.listen()
                args.launcher_ready_file.touch()
            evaluate(policy, eval_env, seeds, device)
        return

    checkpoint = checkpoint or {}
    steps = checkpoint.get("total_steps", 0)
    session = checkpoint["session"] if args.continue_session and checkpoint else (steps, steps + args.steps)
    generation = checkpoint.get("generation", 0)
    score_basis = (seeds, args.eval_max_ticks) if seeds else (
        "training", args.envs, args.boss_envs, args.stall_ticks, args.max_run_ticks
    )
    best = checkpoint.get("best") if checkpoint.get("score_basis") == score_basis and not args.reset_critic else None
    floor_count = args.envs - args.boss_envs
    print(f"[PPO] {device} | {floor_count} floor, {args.boss_envs} arena | frame repeat {args.frame_repeat}", flush=True)
    factory = [partial(env, port=args.port + i, is_boss_env=i >= floor_count,
                       stall_ticks=args.stall_ticks, max_run_ticks=args.max_run_ticks if i < floor_count else 0)
               for i in range(args.envs)]
    eval_env = env(port=args.port + args.envs, stall_ticks=0, max_run_ticks=args.eval_max_ticks) if seeds else None
    if session[1] <= steps:
        print("[PPO] Session step budget is already complete", flush=True)
        return
    envs = AsyncVectorEnv(factory, autoreset_mode=AutoresetMode.DISABLED)
    try:
        # Catch an unavailable port before the Windows launcher opens the game.
        if args.launcher_ready_file is not None:
            envs.call("listen")
            if eval_env is not None:
                eval_env.listen()
            args.launcher_ready_file.touch()
        train(args, envs, eval_env, seeds, policy, optimizer, device, steps, generation, session, best, score_basis)
    finally:
        envs.close(timeout=2)
        if eval_env is not None:
            eval_env.close()


if __name__ == "__main__":
    main()
