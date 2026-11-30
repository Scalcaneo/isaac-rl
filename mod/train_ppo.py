import os
import time
import argparse
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from gymnasium.vector import AsyncVectorEnv

from isaac_env import IsaacCombatEnv


def make_env(port: int):
    def _init():
        return IsaacCombatEnv(host="0.0.0.0", port=port)
    return _init


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 114, hidden_dim: int = 256):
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


def save_checkpoint(
    path: str,
    policy: nn.Module,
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


def parse_args():
    parser = argparse.ArgumentParser(description="Multi-instance PPO Trainer for The Binding of Isaac")
    parser.add_argument("--envs", "--num-envs", dest="num_envs", type=int, default=14, help="Number of parallel Isaac instances")
    parser.add_argument("--steps", "--total-steps", dest="total_steps", type=int, default=2_200_000, help="Total training steps for this session")
    parser.add_argument("--port", "--base-port", dest="base_port", type=int, default=5555, help="Starting TCP port for Isaac clients")
    parser.add_argument("--rollout-steps", type=int, default=512, help="Steps per environment per PPO update")
    parser.add_argument("--lr", type=float, default=2.5e-4, help="Adam learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda")
    parser.add_argument("--clip-coef", type=float, default=0.2, help="PPO clipping coefficient")
    parser.add_argument("--ent-coef", type=float, default=0.02, help="Entropy bonus coefficient")
    parser.add_argument("--vf-coef", type=float, default=0.5, help="Value loss coefficient")
    parser.add_argument("--max-grad-norm", type=float, default=0.5, help="Gradient clipping norm")
    parser.add_argument("--update-epochs", type=int, default=4, help="PPO epochs per rollout")
    parser.add_argument("--minibatch-size", type=int, default=512, help="Minibatch size")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Directory for model checkpoints")
    parser.add_argument("--resume", type=str, default=None, help="Optional explicit checkpoint path to resume from")
    parser.add_argument("--fresh", action="store_true", help="Start from scratch without loading ppo_isaac_v2_best.pt")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PPO] Training on device: {device} with {args.num_envs} parallel instances")

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    best_ckpt_path = os.path.join(args.checkpoint_dir, "ppo_isaac_v2_best.pt")

    obs_dim = 114
    policy = ActorCritic(obs_dim=obs_dim, hidden_dim=256).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)

    generation = 0
    prior_steps = 0
    best_avg_return = -float("inf")

    ckpt_to_load = None
    if not args.fresh:
        if args.resume and os.path.exists(args.resume):
            ckpt_to_load = args.resume
        elif os.path.exists(best_ckpt_path):
            ckpt_to_load = best_ckpt_path

    if ckpt_to_load is not None:
        ckpt = torch.load(ckpt_to_load, map_location=device)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            policy.load_state_dict(ckpt["model_state_dict"])
            if "optimizer_state_dict" in ckpt:
                try:
                    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                except Exception:
                    pass
            generation = int(ckpt.get("generation", 1))
            prior_steps = int(ckpt.get("total_steps", 0))
            best_avg_return = float(ckpt.get("best_avg_return", -float("inf")))
        else:
            policy.load_state_dict(ckpt)
            generation = 1
            prior_steps = 0
            best_avg_return = -float("inf")

        for pg in optimizer.param_groups:
            pg["lr"] = args.lr

        best_str = f"{best_avg_return:+.2f}" if best_avg_return > -1e8 else "N/A"
        print(
            f"[PPO] Resumed Gen {generation} from {ckpt_to_load} | "
            f"Prior Steps: {prior_steps:,} | Best Avg20 Return: {best_str}"
        )
    else:
        print("[PPO] Starting fresh policy at Gen 0")

    envs = AsyncVectorEnv([make_env(args.base_port + i) for i in range(args.num_envs)])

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

    recent_returns = deque(maxlen=20)
    recent_rooms = deque(maxlen=20)
    recent_boss_kills = deque(maxlen=20)
    total_boss_kills_session = 0

    next_obs_np, _ = envs.reset()
    next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
    next_done = torch.zeros(args.num_envs, dtype=torch.float32, device=device)

    global_step = 0
    start_time = time.time()

    try:
        for update in range(1, num_updates + 1):
            update_start = time.time()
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
                final_infos = infos.get("final_info", [None] * args.num_envs)

                for i in range(args.num_envs):
                    f_info = final_infos[i] if (final_infos is not None and final_infos[i] is not None) else None
                    killed_this_tick = bool(f_info["boss_killed"]) if f_info is not None else bool(boss_now_arr[i])
                    rooms_now = int(f_info["rooms_visited"]) if f_info is not None else int(rooms_arr[i])

                    if killed_this_tick:
                        ep_boss_kills[i] += 1
                        total_boss_kills_session += 1
                        print(
                            f"  >>> [BOSS KILLED!] Env {i:2d} | Gen {generation + 1} | "
                            f"Step {prior_steps + global_step:,} | Rooms: {rooms_now} | "
                            f"Session Boss Kills: {total_boss_kills_session} <<<"
                        )

                    if done_np[i]:
                        ep_boss = int(f_info["boss_kills"]) if f_info is not None else int(ep_boss_kills[i])
                        recent_returns.append(float(ep_returns[i]))
                        recent_rooms.append(rooms_now)
                        recent_boss_kills.append(1.0 if ep_boss > 0 else 0.0)

                        boss_tag = f" | BOSS: {ep_boss}" if ep_boss > 0 else ""
                        print(
                            f"  [Env {i:2d} Done] Step {prior_steps + global_step:7d} | "
                            f"Return: {ep_returns[i]:+7.2f} | Length: {ep_lengths[i]:4d} | "
                            f"Rooms: {rooms_now}{boss_tag}"
                        )
                        ep_returns[i] = 0.0
                        ep_lengths[i] = 0
                        ep_boss_kills[i] = 0

            # Compute GAE advantages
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

            # Flatten rollout batch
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

                    # Policy loss
                    pg_loss1 = -mb_advantages * ratio
                    pg_loss2 = -mb_advantages * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    # Clipped value loss
                    newvalue = newvalue.view(-1)
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds], -args.clip_coef, args.clip_coef
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                    entropy_loss = entropy.mean()
                    loss = pg_loss - args.ent_coef * entropy_loss + args.vf_coef * v_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
                    optimizer.step()

                    pg_losses.append(pg_loss.item())
                    v_losses.append(v_loss.item())

            generation += 1
            total_steps_so_far = prior_steps + global_step
            fps = batch_size / max(time.time() - update_start, 1e-5)

            avg_ret = float(np.mean(recent_returns)) if recent_returns else 0.0
            avg_rooms = float(np.mean(recent_rooms)) if recent_rooms else 0.0
            boss_pct = float(np.mean(recent_boss_kills) * 100.0) if recent_boss_kills else 0.0

            print(
                f"Gen {generation:4d} (Upd {update:3d}/{num_updates}) | Step {total_steps_so_far:8d} | "
                f"FPS: {fps:3.0f} | Avg20 Return: {avg_ret:+6.2f} | Avg20 Rooms: {avg_rooms:3.1f} | "
                f"Boss%20: {boss_pct:4.0f}% | PG Loss: {np.mean(pg_losses):+.4f} | V Loss: {np.mean(v_losses):.4f}"
            )

            # Save best model only after a full 20-episode window and only if strictly higher
            if len(recent_returns) >= 20 and avg_ret > best_avg_return:
                best_avg_return = avg_ret
                save_checkpoint(best_ckpt_path, policy, optimizer, generation, total_steps_so_far, best_avg_return)
                print(f"  [New Best Model] Gen {generation} | Avg20 Return: {best_avg_return:+.2f} | Avg20 Rooms: {avg_rooms:.1f}")

            # Save periodic checkpoint every 20 updates
            if update % 20 == 0:
                periodic_path = os.path.join(args.checkpoint_dir, f"ppo_isaac_v2_gen{generation}_step{total_steps_so_far}.pt")
                save_checkpoint(periodic_path, policy, optimizer, generation, total_steps_so_far, best_avg_return)
                print(f"  [Saved Checkpoint] {periodic_path}")

    except KeyboardInterrupt:
        interrupted_path = os.path.join(args.checkpoint_dir, f"ppo_isaac_v2_gen{generation}_interrupted.pt")
        save_checkpoint(interrupted_path, policy, optimizer, generation, prior_steps + global_step, best_avg_return)
        print(f"\n[PPO] Interrupted — saved Gen {generation} to {interrupted_path}")
    finally:
        envs.close()
        elapsed = (time.time() - start_time) / 60.0
        print(f"[PPO] Training finished at Gen {generation} ({elapsed:.1f} min).")


if __name__ == "__main__":
    main()