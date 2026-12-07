import os
import time
import inspect
import argparse
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from gymnasium.vector import AsyncVectorEnv

from isaac_env import IsaacCombatEnv


def make_env(port: int, is_boss_env: bool = False):
    def _init():
        sig = inspect.signature(IsaacCombatEnv.__init__)
        kwargs = {"host": "0.0.0.0", "port": port}
        if "is_boss_env" in sig.parameters:
            kwargs["is_boss_env"] = is_boss_env
        return IsaacCombatEnv(**kwargs)
    return _init


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 126, hidden_dim: int = 256):
        super().__init__()
        self.actor_trunk = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
        )
        self.critic_trunk = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
        )
        self.move_head = layer_init(nn.Linear(hidden_dim, 9), std=0.01)
        self.shoot_head = layer_init(nn.Linear(hidden_dim, 5), std=0.01)
        self.critic = layer_init(nn.Linear(hidden_dim, 1), std=1.0)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(self.critic_trunk(x))

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor | None = None):
        actor_h = self.actor_trunk(x)
        move_dist = Categorical(logits=self.move_head(actor_h))
        shoot_dist = Categorical(logits=self.shoot_head(actor_h))

        if action is None:
            action = torch.stack([move_dist.sample(), shoot_dist.sample()], dim=-1)

        log_prob = move_dist.log_prob(action[:, 0]) + shoot_dist.log_prob(action[:, 1])
        entropy = move_dist.entropy() + shoot_dist.entropy()
        value = self.critic(self.critic_trunk(x))
        return action, log_prob, entropy, value


def load_checkpoint_with_surgery(
    ckpt_path: str,
    policy: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    fresh_critic: bool = False,
):
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt["model_state_dict"] if (isinstance(ckpt, dict) and "model_state_dict" in ckpt) else ckpt
    model_dict = policy.state_dict()

    transferred, expanded = 0, 0
    for k, v in state_dict.items():
        if k not in model_dict:
            continue
        if fresh_critic and k.startswith("critic"):
            continue

        target = model_dict[k]
        if v.shape == target.shape:
            model_dict[k] = v.to(device)
            transferred += 1
        elif len(v.shape) == 2 and v.shape[0] == target.shape[0] and v.shape[1] < target.shape[1]:
            new_w = torch.zeros_like(target, device=device)
            new_w[:, : v.shape[1]] = v.to(device)
            model_dict[k] = new_w
            expanded += 1

    policy.load_state_dict(model_dict)

    if expanded == 0 and not fresh_critic and isinstance(ckpt, dict) and "optimizer_state_dict" in ckpt:
        try:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        except Exception:
            pass

    gen = int(ckpt.get("generation", 1)) if isinstance(ckpt, dict) else 1
    steps = int(ckpt.get("total_steps", 0)) if isinstance(ckpt, dict) else 0
    best_ret = float(ckpt.get("best_avg_return", -float("inf"))) if isinstance(ckpt, dict) else -float("inf")
    return gen, steps, best_ret, transferred, expanded


def save_checkpoint(
    path: str,
    policy: nn.Module,
    optimizer: optim.Optimizer,
    generation: int,
    total_steps: int,
    best_avg_return: float,
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    torch.save(
        {
            "model_state_dict": policy.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "generation": generation,
            "total_steps": total_steps,
            "best_avg_return": best_avg_return,
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


def parse_args():
    parser = argparse.ArgumentParser(description="Multi-instance PPO Trainer for The Binding of Isaac")
    parser.add_argument("--envs", "--num-envs", dest="num_envs", type=int, default=12, help="Number of parallel Isaac instances")
    parser.add_argument("--boss-envs", dest="boss_envs", type=int, default=3, help="Number of trailing boss-curriculum instances")
    parser.add_argument("--steps", "--total-steps", dest="total_steps", type=int, default=4_000_000, help="Total training steps for this session")
    parser.add_argument("--port", "--base-port", dest="base_port", type=int, default=5555, help="Starting TCP port for Isaac clients")
    parser.add_argument("--rollout-steps", type=int, default=512, help="Steps per environment per PPO update")
    parser.add_argument("--lr", type=float, default=2.5e-4, help="Adam learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda")
    parser.add_argument("--clip-coef", type=float, default=0.2, help="PPO clipping coefficient")
    parser.add_argument("--ent-coef", type=float, default=0.03, help="Entropy bonus coefficient")
    parser.add_argument("--vf-coef", type=float, default=0.5, help="Value loss coefficient")
    parser.add_argument("--max-grad-norm", type=float, default=0.5, help="Gradient clipping norm")
    parser.add_argument("--update-epochs", type=int, default=4, help="PPO epochs per rollout")
    parser.add_argument("--minibatch-size", type=int, default=512, help="Minibatch size")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Directory for model checkpoints")
    parser.add_argument("--resume", type=str, default=None, help="Optional explicit checkpoint path to resume from")
    parser.add_argument("--from-v2", dest="from_v2", action="store_true", help="Seed directly from checkpoints/ppo_isaac_v2_best.pt")
    parser.add_argument("--reset-critic", dest="reset_critic", action="store_true", help="Reinitialize critic weights on resume")
    parser.add_argument("--fresh", action="store_true", help="Start from scratch without loading any checkpoint")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    boss_envs = max(0, min(args.boss_envs, args.num_envs))
    floor_envs = args.num_envs - boss_envs
    print(f"[PPO] Training on device: {device} with {args.num_envs} instances ({floor_envs} full-floor, {boss_envs} boss-arena)")

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_ckpt_path = os.path.join(args.checkpoint_dir, "ppo_isaac_v3_best.pt")
    latest_ckpt_path = os.path.join(args.checkpoint_dir, "ppo_isaac_v3_latest.pt")
    v2_best_path = os.path.join(args.checkpoint_dir, "ppo_isaac_v2_best.pt")

    obs_dim = 126
    policy = ActorCritic(obs_dim=obs_dim, hidden_dim=256).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)

    generation = 0
    prior_steps = 0
    best_avg_return = -float("inf")

    if not args.fresh:
        candidate_ckpt = None
        if args.resume and os.path.exists(args.resume):
            candidate_ckpt = args.resume
        elif args.from_v2 and os.path.exists(v2_best_path):
            candidate_ckpt = v2_best_path
        elif os.path.exists(latest_ckpt_path):
            candidate_ckpt = latest_ckpt_path
        elif os.path.exists(best_ckpt_path):
            candidate_ckpt = best_ckpt_path
        elif os.path.exists(v2_best_path):
            candidate_ckpt = v2_best_path

        if candidate_ckpt is not None:
            generation, prior_steps, best_avg_return, transferred, expanded = load_checkpoint_with_surgery(
                candidate_ckpt, policy, optimizer, device, fresh_critic=args.reset_critic
            )
            if expanded > 0 or args.reset_critic or candidate_ckpt == v2_best_path:
                best_avg_return = -float("inf")
            best_str = f"{best_avg_return:+.2f}" if best_avg_return > -1e8 else "N/A"
            print(
                f"[PPO] Loaded Gen {generation} from {candidate_ckpt} | "
                f"Transferred {transferred}, expanded {expanded} (fresh_critic={args.reset_critic}) | "
                f"Prior Steps: {prior_steps:,} | Best Score: {best_str}"
            )
        else:
            print("[PPO] Starting fresh policy at Gen 0")
    else:
        print("[PPO] --fresh flag set: starting policy from scratch at Gen 0")

    for pg in optimizer.param_groups:
        pg["lr"] = args.lr

    env_is_boss = [i >= floor_envs for i in range(args.num_envs)]
    envs = AsyncVectorEnv([make_env(args.base_port + i, is_boss_env=env_is_boss[i]) for i in range(args.num_envs)])

    batch_size = args.num_envs * args.rollout_steps
    num_updates = max(1, args.total_steps // batch_size)

    obs_buf = torch.zeros((args.rollout_steps, args.num_envs, obs_dim), device=device)
    actions_buf = torch.zeros((args.rollout_steps, args.num_envs, 2), dtype=torch.long, device=device)
    logprobs_buf = torch.zeros((args.rollout_steps, args.num_envs), device=device)
    rewards_buf = torch.zeros((args.rollout_steps, args.num_envs), device=device)
    dones_buf = torch.zeros((args.rollout_steps, args.num_envs), device=device)
    values_buf = torch.zeros((args.rollout_steps, args.num_envs), device=device)

    ep_returns = np.zeros(args.num_envs, dtype=np.float32)
    ep_lengths = np.zeros(args.num_envs, dtype=np.int32)
    ep_boss_kills = np.zeros(args.num_envs, dtype=np.int32)

    floor_returns = deque(maxlen=20)
    floor_rooms = deque(maxlen=20)
    floor_treasure = deque(maxlen=20)
    floor_boss = deque(maxlen=20)
    floor_hatches = deque(maxlen=20)

    arena_returns = deque(maxlen=20)
    arena_boss = deque(maxlen=20)

    total_boss_kills_session = 0

    next_obs_np, _ = envs.reset()
    next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
    next_done = torch.zeros(args.num_envs, dtype=torch.float32, device=device)

    global_step = 0
    start_time = time.time()

    try:
        for update in range(1, num_updates + 1):
            update_start = time.time()
            progress_frac = (update - 1) / max(num_updates, 1)
            cur_lr = args.lr * (1.0 - 0.5 * progress_frac)
            cur_ent = args.ent_coef * (1.0 - 0.6 * progress_frac)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            for step in range(args.rollout_steps):
                global_step += args.num_envs
                obs_buf[step] = next_obs
                dones_buf[step] = next_done

                with torch.no_grad():
                    action, logprob, _, value = policy.get_action_and_value(next_obs)
                    values_buf[step] = value.flatten()

                actions_buf[step] = action
                logprobs_buf[step] = logprob

                next_obs_np, reward_np, terminations, truncations, infos = envs.step(action.cpu().numpy())
                done_np = np.logical_or(terminations, truncations)

                rewards_buf[step] = torch.as_tensor(reward_np, dtype=torch.float32, device=device)
                next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
                next_done = torch.as_tensor(done_np, dtype=torch.float32, device=device)

                ep_returns += reward_np
                ep_lengths += 1

                rooms_arr = infos.get("rooms_visited", np.ones(args.num_envs, dtype=np.int32))
                boss_now_arr = infos.get("boss_killed", np.zeros(args.num_envs, dtype=bool))
                treasure_arr = infos.get("treasure_found", np.zeros(args.num_envs, dtype=bool))
                hatches_arr = infos.get("floors_descended", np.zeros(args.num_envs, dtype=np.int32))
                final_infos = infos.get("final_info", [None] * args.num_envs)

                for i in range(args.num_envs):
                    f_info = final_infos[i] if (final_infos is not None and final_infos[i] is not None) else None
                    killed_this_tick = bool(f_info["boss_killed"]) if f_info is not None else bool(boss_now_arr[i])
                    rooms_now = int(f_info["rooms_visited"]) if f_info is not None else int(rooms_arr[i])
                    tres_now = bool(f_info.get("treasure_found", False)) if f_info is not None else bool(treasure_arr[i])
                    hatch_now = int(f_info.get("floors_descended", 0)) if f_info is not None else int(hatches_arr[i])

                    if killed_this_tick:
                        ep_boss_kills[i] += 1
                        total_boss_kills_session += 1
                        mode_tag = " [ARENA]" if env_is_boss[i] else " [FLOOR]"
                        print(
                            f"  >>> [BOSS KILLED!{mode_tag}] Env {i:2d} | Gen {generation + 1} | "
                            f"Step {prior_steps + global_step:,} | Rooms: {rooms_now} | "
                            f"Session Boss Kills: {total_boss_kills_session} <<<"
                        )

                    if done_np[i]:
                        ep_boss = max(
                            int(f_info["boss_kills"]) if (f_info is not None and "boss_kills" in f_info) else 0,
                            int(ep_boss_kills[i]),
                        )
                        if env_is_boss[i]:
                            arena_returns.append(float(ep_returns[i]))
                            arena_boss.append(1.0 if ep_boss > 0 else 0.0)
                        else:
                            floor_returns.append(float(ep_returns[i]))
                            floor_rooms.append(rooms_now)
                            floor_treasure.append(1.0 if tres_now else 0.0)
                            floor_boss.append(1.0 if ep_boss > 0 else 0.0)
                            floor_hatches.append(float(hatch_now))

                        arena_tag = " [ARENA]" if env_is_boss[i] else ""
                        tres_tag = " [ITEM]" if (not env_is_boss[i] and tres_now) else ""
                        hatch_tag = f" [HATCH x{hatch_now}]" if (not env_is_boss[i] and hatch_now > 0) else ""
                        boss_tag = f" [BOSS x{ep_boss}]" if ep_boss > 0 else ""
                        print(
                            f"  [Env {i:2d} Done{arena_tag}] Step {prior_steps + global_step:7d} | "
                            f"Return: {ep_returns[i]:+7.2f} | Length: {ep_lengths[i]:4d} | "
                            f"Rooms: {rooms_now}{tres_tag}{boss_tag}{hatch_tag}"
                        )
                        ep_returns[i] = 0.0
                        ep_lengths[i] = 0
                        ep_boss_kills[i] = 0

            with torch.no_grad():
                next_value = policy.get_value(next_obs).reshape(1, -1)
                advantages = torch.zeros_like(rewards_buf, device=device)
                lastgaelam = 0.0
                for t in reversed(range(args.rollout_steps)):
                    if t == args.rollout_steps - 1:
                        nextnonterminal = 1.0 - next_done
                        nextvalues = next_value
                    else:
                        nextnonterminal = 1.0 - dones_buf[t + 1]
                        nextvalues = values_buf[t + 1]
                    delta = rewards_buf[t] + args.gamma * nextvalues * nextnonterminal - values_buf[t]
                    advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                returns = advantages + values_buf

            b_obs = obs_buf.reshape((-1, obs_dim))
            b_logprobs = logprobs_buf.reshape(-1)
            b_actions = actions_buf.reshape((-1, 2))
            b_advantages = advantages.reshape(-1)
            b_returns = returns.reshape(-1)
            b_values = values_buf.reshape(-1)

            b_inds = np.arange(batch_size)
            pg_losses = []
            v_losses = []

            for _ in range(args.update_epochs):
                np.random.shuffle(b_inds)
                for start in range(0, batch_size, args.minibatch_size):
                    mb_inds = b_inds[start : start + args.minibatch_size]
                    _, newlogprob, entropy, newvalue = policy.get_action_and_value(
                        b_obs[mb_inds], b_actions[mb_inds]
                    )
                    logratio = newlogprob - b_logprobs[mb_inds]
                    ratio = logratio.exp()

                    mb_advantages = b_advantages[mb_inds]
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                    pg_loss1 = -mb_advantages * ratio
                    pg_loss2 = -mb_advantages * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    newvalue = newvalue.view(-1)
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds], -args.clip_coef, args.clip_coef
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                    entropy_loss = entropy.mean()
                    loss = pg_loss - cur_ent * entropy_loss + args.vf_coef * v_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
                    optimizer.step()

                    pg_losses.append(pg_loss.item())
                    v_losses.append(v_loss.item())

            generation += 1
            total_steps_so_far = prior_steps + global_step
            fps = batch_size / max(time.time() - update_start, 1e-5)

            f_ret = float(np.mean(floor_returns)) if floor_returns else 0.0
            f_rooms = float(np.mean(floor_rooms)) if floor_rooms else 0.0
            f_tres = float(np.mean(floor_treasure) * 100.0) if floor_treasure else 0.0
            f_boss = float(np.mean(floor_boss) * 100.0) if floor_boss else 0.0
            f_hatch = float(np.mean(floor_hatches)) if floor_hatches else 0.0

            a_ret = float(np.mean(arena_returns)) if arena_returns else 0.0
            a_boss = float(np.mean(arena_boss) * 100.0) if arena_boss else 0.0

            print(
                f"Gen {generation:4d} (Upd {update:3d}/{num_updates}) | Step {total_steps_so_far:8d} | "
                f"FPS: {fps:3.0f} | Floor20: {f_ret:+6.2f} (R:{f_rooms:3.1f} T:{f_tres:3.0f}% B:{f_boss:3.0f}% H:{f_hatch:3.1f}) | "
                f"Arena20: {a_ret:+6.2f} (B:{a_boss:3.0f}%) | PG: {np.mean(pg_losses):+.4f} | V: {np.mean(v_losses):.4f}"
            )

            ready = (floor_envs == 0 or len(floor_returns) >= 15) and (boss_envs == 0 or len(arena_returns) >= 10)
            if ready:
                composite = (0.7 * f_ret + 0.3 * a_ret) if (floor_envs > 0 and boss_envs > 0) else (f_ret if floor_envs > 0 else a_ret)
                if composite > best_avg_return:
                    best_avg_return = composite
                    save_checkpoint(best_ckpt_path, policy, optimizer, generation, total_steps_so_far, best_avg_return)
                    print(f"  [New Best Model] Gen {generation} | Composite: {best_avg_return:+.2f} | Floor20: {f_ret:+.2f} | Arena20: {a_ret:+.2f}")

            if update % 5 == 0:
                save_checkpoint(latest_ckpt_path, policy, optimizer, generation, total_steps_so_far, best_avg_return)

            if update % 20 == 0:
                periodic_path = os.path.join(args.checkpoint_dir, f"ppo_isaac_v3_gen{generation}_step{total_steps_so_far}.pt")
                save_checkpoint(periodic_path, policy, optimizer, generation, total_steps_so_far, best_avg_return)
                print(f"  [Saved Checkpoint] {periodic_path}")

    except KeyboardInterrupt:
        interrupted_path = os.path.join(args.checkpoint_dir, f"ppo_isaac_v3_gen{generation}_interrupted.pt")
        save_checkpoint(interrupted_path, policy, optimizer, generation, prior_steps + global_step, best_avg_return)
        print(f"\n[PPO] Interrupted — saved Gen {generation} to {interrupted_path}")
    finally:
        envs.close()
        elapsed = (time.time() - start_time) / 60.0
        print(f"[PPO] Training finished at Gen {generation} ({elapsed:.1f} min).")


if __name__ == "__main__":
    main()