import os
import time
import argparse
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from gymnasium.vector import SyncVectorEnv

from isaac_env import IsaacCombatEnv


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, action_dims: list[int]):
        super().__init__()
        self.action_dims = action_dims
        self.shared = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
        )
        self.actor = layer_init(nn.Linear(256, sum(action_dims)), std=0.01)
        self.critic = layer_init(nn.Linear(256, 1), std=1.0)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(self.shared(x)).squeeze(-1)

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor = None):
        hidden = self.shared(x)
        logits = self.actor(hidden)
        split_logits = torch.split(logits, self.action_dims, dim=-1)
        dists = [Categorical(logits=lg) for lg in split_logits]

        if action is None:
            action = torch.stack([d.sample() for d in dists], dim=-1)

        log_prob = torch.stack([d.log_prob(action[..., i]) for i, d in enumerate(dists)], dim=-1).sum(dim=-1)
        entropy = torch.stack([d.entropy() for d in dists], dim=-1).sum(dim=-1)
        value = self.critic(hidden).squeeze(-1)
        return action, log_prob, entropy, value


def make_env(port: int):
    def _init():
        return IsaacCombatEnv(host="0.0.0.0", port=port)
    return _init


def save_checkpoint(
    path: str,
    policy: ActorCritic,
    optimizer: optim.Optimizer,
    generation: int,
    total_steps: int,
    best_avg_return: float,
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model_state_dict": policy.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "generation": generation,
            "total_steps": total_steps,
            "best_avg_return": best_avg_return,
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser(description="PPO Trainer for The Binding of Isaac")
    parser.add_argument("--envs", type=int, default=14, help="Number of parallel Isaac instances")
    parser.add_argument("--steps", type=int, default=2200000, help="Total training steps to run")
    parser.add_argument("--base-port", type=int, default=5555, help="Starting TCP port")
    parser.add_argument("--rollout-steps", type=int, default=512, help="Steps per env per PPO update")
    parser.add_argument("--lr", type=float, default=2.5e-4, help="Adam learning rate")
    parser.add_argument("--ent-coef", type=float, default=0.025, help="Entropy bonus coefficient")
    parser.add_argument("--vf-coef", type=float, default=0.5, help="Value loss coefficient")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda")
    parser.add_argument("--clip-coef", type=float, default=0.2, help="PPO surrogate clip coefficient")
    parser.add_argument("--update-epochs", type=int, default=4, help="PPO epochs per rollout")
    parser.add_argument("--minibatch-size", type=int, default=512, help="Minibatch size")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints", help="Checkpoint directory")
    parser.add_argument(
        "--resume",
        type=str,
        default=os.path.join("checkpoints", "ppo_isaac_v2_best.pt"),
        help="Path to checkpoint to resume from",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PPO] Training on device: {device} with {args.envs} parallel instances")

    envs = SyncVectorEnv([make_env(args.base_port + i) for i in range(args.envs)])
    obs_dim = envs.single_observation_space.shape[0]
    action_dims = envs.single_action_space.nvec.tolist()

    policy = ActorCritic(obs_dim, action_dims).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)

    generation = 0
    prior_steps = 0
    best_avg_return = -float("inf")

    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            policy.load_state_dict(ckpt["model_state_dict"])
            if "optimizer_state_dict" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            generation = int(ckpt.get("generation", 0))
            prior_steps = int(ckpt.get("total_steps", 0))
            best_avg_return = float(ckpt.get("best_avg_return", -float("inf")))
        else:
            policy.load_state_dict(ckpt)
        print(
            f"[PPO] Resumed Gen {generation} from {args.resume} | "
            f"Prior Steps: {prior_steps:,} | Best Avg20 Return: {best_avg_return:+.2f}"
        )
    else:
        print("[PPO] Starting fresh v2 weights from Gen 0")

    batch_size = args.envs * args.rollout_steps
    num_updates = max(1, args.steps // batch_size)

    obs_buf = torch.zeros((args.rollout_steps, args.envs, obs_dim), device=device)
    act_buf = torch.zeros((args.rollout_steps, args.envs, len(action_dims)), dtype=torch.long, device=device)
    logp_buf = torch.zeros((args.rollout_steps, args.envs), device=device)
    rew_buf = torch.zeros((args.rollout_steps, args.envs), device=device)
    done_buf = torch.zeros((args.rollout_steps, args.envs), device=device)
    val_buf = torch.zeros((args.rollout_steps, args.envs), device=device)

    ep_returns = np.zeros(args.envs, dtype=np.float64)
    ep_lengths = np.zeros(args.envs, dtype=np.int64)
    ep_boss_killed = np.zeros(args.envs, dtype=bool)

    recent_returns = deque(maxlen=20)
    recent_rooms = deque(maxlen=20)
    recent_bosses = deque(maxlen=20)
    total_boss_kills = 0

    next_obs_np, _ = envs.reset()
    next_obs = torch.tensor(next_obs_np, dtype=torch.float32, device=device)
    next_done = torch.zeros(args.envs, dtype=torch.float32, device=device)

    global_step = 0
    best_path = os.path.join(args.ckpt_dir, "ppo_isaac_v2_best.pt")

    try:
        for update in range(1, num_updates + 1):
            update_start = time.time()

            for step in range(args.rollout_steps):
                global_step += args.envs
                obs_buf[step] = next_obs
                done_buf[step] = next_done

                with torch.no_grad():
                    action, log_prob, _, value = policy.get_action_and_value(next_obs)

                act_buf[step] = action
                logp_buf[step] = log_prob
                val_buf[step] = value

                next_obs_np, rewards, terminations, truncations, infos = envs.step(action.cpu().numpy())
                dones = np.logical_or(terminations, truncations)

                rew_buf[step] = torch.tensor(rewards, dtype=torch.float32, device=device)
                next_obs = torch.tensor(next_obs_np, dtype=torch.float32, device=device)
                next_done = torch.tensor(dones, dtype=torch.float32, device=device)

                ep_returns += rewards
                ep_lengths += 1

                # Parse per-env info from SyncVectorEnv
                boss_flags = infos.get("boss_killed", [False] * args.envs)
                rooms_arr = infos.get("rooms_visited", [1] * args.envs)

                for i in range(args.envs):
                    if bool(boss_flags[i]):
                        ep_boss_killed[i] = True
                        total_boss_kills += 1
                        print(
                            f"  >>> [BOSS KILLED!] Env {i:2d} | Gen {generation + 1} | "
                            f"Step {prior_steps + global_step:,} | Rooms: {int(rooms_arr[i])} | "
                            f"Total Boss Kills: {total_boss_kills} <<<"
                        )

                    if dones[i]:
                        # Skip 1-2 tick socket reconnect truncations from stats
                        if ep_lengths[i] > 5:
                            recent_returns.append(float(ep_returns[i]))
                            recent_rooms.append(int(rooms_arr[i]))
                            recent_bosses.append(1.0 if ep_boss_killed[i] else 0.0)
                            boss_tag = " [BOSS]" if ep_boss_killed[i] else ""
                            print(
                                f"  [Env {i:2d} Done] Step {prior_steps + global_step:8d} | "
                                f"Return: {ep_returns[i]:+7.2f} | Length: {ep_lengths[i]:4d} | "
                                f"Rooms: {int(rooms_arr[i])}{boss_tag}"
                            )
                        ep_returns[i] = 0.0
                        ep_lengths[i] = 0
                        ep_boss_killed[i] = False

            # Compute GAE advantages
            with torch.no_grad():
                next_value = policy.get_value(next_obs)
                advantages = torch.zeros_like(rew_buf, device=device)
                last_gae = 0.0
                for t in reversed(range(args.rollout_steps)):
                    if t == args.rollout_steps - 1:
                        next_nonterminal = 1.0 - next_done
                        next_vals = next_value
                    else:
                        next_nonterminal = 1.0 - done_buf[t + 1]
                        next_vals = val_buf[t + 1]
                    delta = rew_buf[t] + args.gamma * next_vals * next_nonterminal - val_buf[t]
                    last_gae = delta + args.gamma * args.gae_lambda * next_nonterminal * last_gae
                    advantages[t] = last_gae
                returns = advantages + val_buf

            b_obs = obs_buf.reshape((-1, obs_dim))
            b_act = act_buf.reshape((-1, len(action_dims)))
            b_logp = logp_buf.reshape(-1)
            b_adv = advantages.reshape(-1)
            b_ret = returns.reshape(-1)
            b_val = val_buf.reshape(-1)

            b_inds = np.arange(batch_size)
            pg_losses, v_losses = [], []

            for _ in range(args.update_epochs):
                np.random.shuffle(b_inds)
                for start in range(0, batch_size, args.minibatch_size):
                    mb_inds = b_inds[start : start + args.minibatch_size]

                    _, new_logp, entropy, new_val = policy.get_action_and_value(b_obs[mb_inds], b_act[mb_inds])
                    log_ratio = new_logp - b_logp[mb_inds]
                    ratio = log_ratio.exp()

                    mb_adv = b_adv[mb_inds]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    # Clipped value loss to prevent critic spikes
                    v_loss_unclipped = (new_val - b_ret[mb_inds]) ** 2
                    v_clipped = b_val[mb_inds] + torch.clamp(
                        new_val - b_val[mb_inds], -args.clip_coef, args.clip_coef
                    )
                    v_loss_clipped = (v_clipped - b_ret[mb_inds]) ** 2
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                    entropy_loss = entropy.mean()
                    loss = pg_loss - args.ent_coef * entropy_loss + args.vf_coef * v_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    optimizer.step()

                    pg_losses.append(pg_loss.item())
                    v_losses.append(v_loss.item())

            generation += 1
            elapsed = max(time.time() - update_start, 1e-6)
            fps = batch_size / elapsed

            avg_ret = float(np.mean(recent_returns)) if recent_returns else -10.0
            avg_rooms = float(np.mean(recent_rooms)) if recent_rooms else 1.0
            boss_pct = (float(np.mean(recent_bosses)) * 100.0) if recent_bosses else 0.0

            print(
                f"Gen {generation:4d} (Upd {update:3d}/{num_updates}) | Step {prior_steps + global_step:8d} | "
                f"FPS: {fps:3.0f} | Avg20 Ret: {avg_ret:+6.2f} | Avg20 Rooms: {avg_rooms:3.1f} | "
                f"Boss%20: {boss_pct:3.0f}% | PG: {np.mean(pg_losses):+.4f} | V: {np.mean(v_losses):.4f}"
            )

            # Only overwrite best checkpoint once we have at least 10 completed episodes and beat the prior record
            if len(recent_returns) >= 10 and avg_ret > best_avg_return:
                best_avg_return = avg_ret
                save_checkpoint(best_path, policy, optimizer, generation, prior_steps + global_step, best_avg_return)
                print(
                    f"  [New Best Model] Gen {generation} | Avg20 Return: {best_avg_return:+.2f} | "
                    f"Avg20 Rooms: {avg_rooms:.1f}"
                )

            if update % 20 == 0:
                periodic_path = os.path.join(args.ckpt_dir, f"ppo_isaac_v2_gen{generation}_step{prior_steps + global_step}.pt")
                save_checkpoint(periodic_path, policy, optimizer, generation, prior_steps + global_step, best_avg_return)
                print(f"  [Saved Checkpoint] {periodic_path}")

    except KeyboardInterrupt:
        print("\n[PPO] Training interrupted by user; saving emergency checkpoint...")
        interrupted_path = os.path.join(args.ckpt_dir, f"ppo_isaac_v2_gen{generation}_interrupted.pt")
        save_checkpoint(interrupted_path, policy, optimizer, generation, prior_steps + global_step, best_avg_return)
        print(f"[PPO] Saved to {interrupted_path}")
    finally:
        envs.close()


if __name__ == "__main__":
    main()