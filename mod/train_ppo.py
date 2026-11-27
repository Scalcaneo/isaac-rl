# Core RL Concepts Implemented:
#
# Multi-Discrete Actor-Critic Network:
#   * The observation is a 90-float vector, and your action is MultiDiscrete([9, 5]) 
#   (movement and shooting are chosen simultaneously).
#   * A shared MLP trunk (90 → 256 → 256 with Tanh activations and orthogonal weight initialization)
#     extracts spatial features, then splits into:
#       - Actor Movement Head: 9 logits → Categorical distribution over movement directions.
#       - Actor Shooting Head: 5 logits → Categorical distribution over shooting directions.
#       - Critic Head: 1 scalar output V(s) estimating the expected future discounted reward from the current state.
#
#   Because movement and shooting are sampled independently given state 's', the joint log-probability is simply log(pi(a_move, a_shoot | s)) = log(pi(a_move|mid s)) + log(pi(a_shoot|s)).
#
# Generalized Advantage Estimation (GAE):
#   * Collecting a rollout of T = 512 steps (~34 seconds of game time), we compute temporal-difference residuals delta_t = r_t + gamma(V(s_(t+1))) - V(s_t) 
#     and smooth them backward using lambda = 0.95 so actions taken seconds before clearing a room or picking up an item receive proper credit.
# 
# Clipped Surrogate Objective + Entropy Bonus:
#   *PPO constrains policy updates within [1 - epsilon, 1 + epsilon]$ (epsilon = 0.2) so a lucky batch doesn't
#    overwrite good dodging habits, while a small entropy bonus (0.015) keeps Isaac exploring different doors instead of prematurely
#    collapsing onto a single movement direction.

import os
import time
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from isaac_env import IsaacCombatEnv


def layer_init(layer: nn.Linear, std: float = math.sqrt(2), bias_const: float = 0.0) -> nn.Linear:
    """Orthogonal initialization stabilizes early RL policy gradients."""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, move_dim: int, shoot_dim: int):
        super().__init__()
        # Separate trunks so value-function spikes never overwrite policy weights
        self.actor_trunk = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
        )
        self.critic_trunk = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
        )
        self.move_head = layer_init(nn.Linear(256, move_dim), std=0.01)
        self.shoot_head = layer_init(nn.Linear(256, shoot_dim), std=0.01)
        self.critic = layer_init(nn.Linear(256, 1), std=1.0)

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(self.critic_trunk(x)).squeeze(-1)

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor = None):
        actor_h = self.actor_trunk(x)
        move_dist = Categorical(logits=self.move_head(actor_h))
        shoot_dist = Categorical(logits=self.shoot_head(actor_h))

        if action is None:
            move_act = move_dist.sample()
            shoot_act = shoot_dist.sample()
            action = torch.stack([move_act, shoot_act], dim=-1)
        else:
            move_act = action[:, 0]
            shoot_act = action[:, 1]

        log_prob = move_dist.log_prob(move_act) + shoot_dist.log_prob(shoot_act)
        entropy = move_dist.entropy() + shoot_dist.entropy()
        value = self.critic(self.critic_trunk(x)).squeeze(-1)
        return action, log_prob, entropy, value


def train():
    # --- Hyperparameters ---
    total_timesteps = 500_000
    rollout_steps = 512
    batch_size = 128
    update_epochs = 4
    learning_rate = 2.5e-4
    gamma = 0.99
    gae_lambda = 0.95
    clip_coef = 0.2
    ent_coef = 0.005           # Reduced 10x (0.05 -> 0.005) so PG updates actually stick
    vf_coef = 0.5
    max_grad_norm = 0.5
    target_kl = 0.03           # Early-stop epochs if policy shifts too abruptly
    checkpoint_dir = "checkpoints"
    env = IsaacCombatEnv(host="0.0.0.0", port=5555, max_steps=3000, max_no_progress=450)
    os.makedirs(checkpoint_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PPO] Training on device: {device}")

    env = IsaacCombatEnv(host="0.0.0.0", port=5555, max_steps=3000, max_no_progress=450)
    obs_dim = env.observation_space.shape[0]
    move_dim, shoot_dim = env.action_space.nvec

    agent = ActorCritic(obs_dim, int(move_dim), int(shoot_dim)).to(device)

    # Resume from best checkpoint if available
    resume_path = os.path.join(checkpoint_dir, "ppo_isaac_best.pt")
    if os.path.exists(resume_path):
        agent.load_state_dict(torch.load(resume_path, map_location=device))
        print(f"[PPO] Resumed weights from {resume_path}")
        
    optimizer = optim.Adam(agent.parameters(), lr=learning_rate, eps=1e-5)

    # Pre-allocate rollout buffers on GPU
    obs_buf = torch.zeros((rollout_steps, obs_dim), dtype=torch.float32, device=device)
    actions_buf = torch.zeros((rollout_steps, 2), dtype=torch.long, device=device)
    logprobs_buf = torch.zeros(rollout_steps, dtype=torch.float32, device=device)
    rewards_buf = torch.zeros(rollout_steps, dtype=torch.float32, device=device)
    dones_buf = torch.zeros(rollout_steps, dtype=torch.float32, device=device)
    values_buf = torch.zeros(rollout_steps, dtype=torch.float32, device=device)

    global_step = 0
    num_updates = total_timesteps // rollout_steps
    start_time = time.time()

    next_obs_np, _ = env.reset()
    next_obs = torch.tensor(next_obs_np, dtype=torch.float32, device=device)
    next_done = torch.tensor(0.0, dtype=torch.float32, device=device)

    ep_return = 0.0
    ep_len = 0
    completed_returns = []
    completed_rooms = []

    best_avg_return = -float("inf")
    
    try:
        for update in range(1, num_updates + 1):
            # Linear learning rate annealing
            frac = 1.0 - (update - 1.0) / num_updates
            optimizer.param_groups[0]["lr"] = frac * learning_rate

            # 1. Collect rollout_steps of experience from Isaac
            for step in range(rollout_steps):
                global_step += 1
                obs_buf[step] = next_obs
                dones_buf[step] = next_done

                with torch.no_grad():
                    action, logprob, _, value = agent.get_action_and_value(next_obs.unsqueeze(0))

                actions_buf[step] = action.squeeze(0)
                logprobs_buf[step] = logprob.squeeze(0)
                values_buf[step] = value.squeeze(0)

                next_obs_np, reward, terminated, truncated, _ = env.step(action.squeeze(0).cpu().numpy())
                done = terminated or truncated

                rewards_buf[step] = reward
                ep_return += reward
                ep_len += 1

                if done:
                    rooms_found = len(env.visited_rooms)
                    completed_returns.append(ep_return)
                    completed_rooms.append(rooms_found)
                    print(
                        f"  [Episode Done] Step {global_step:6d} | Return: {ep_return:+6.2f} | "
                        f"Length: {ep_len:4d} | Rooms Visited: {rooms_found}"
                    )
                    ep_return = 0.0
                    ep_len = 0
                    next_obs_np, _ = env.reset()

                next_obs = torch.tensor(next_obs_np, dtype=torch.float32, device=device)
                next_done = torch.tensor(float(terminated), dtype=torch.float32, device=device)

            # 2. Compute Generalized Advantage Estimation (GAE)
            with torch.no_grad():
                next_value = agent.get_value(next_obs.unsqueeze(0)).squeeze(0)
                advantages = torch.zeros_like(rewards_buf)
                last_gae = 0.0
                for t in reversed(range(rollout_steps)):
                    if t == rollout_steps - 1:
                        next_non_terminal = 1.0 - next_done
                        next_val = next_value
                    else:
                        next_non_terminal = 1.0 - dones_buf[t + 1]
                        next_val = values_buf[t + 1]
                    delta = rewards_buf[t] + gamma * next_val * next_non_terminal - values_buf[t]
                    last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
                    advantages[t] = last_gae
                returns = advantages + values_buf

            # 3. Optimize Policy & Value networks over mini-batches
            b_inds = np.arange(rollout_steps)
            for _ in range(update_epochs):
                np.random.shuffle(b_inds)
                for start in range(0, rollout_steps, batch_size):
                    mb_inds = b_inds[start : start + batch_size]

                    _, new_logprob, entropy, new_value = agent.get_action_and_value(
                        obs_buf[mb_inds], actions_buf[mb_inds]
                    )
                    log_ratio = new_logprob - logprobs_buf[mb_inds]
                    ratio = log_ratio.exp()

                    mb_adv = advantages[mb_inds]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    # Clipped surrogate policy loss
                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    # Value loss
                    v_loss = nn.functional.smooth_l1_loss(new_value, returns[mb_inds])

                    # Entropy bonus
                    entropy_loss = entropy.mean()

                    loss = pg_loss - ent_coef * entropy_loss + vf_coef * v_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
                    optimizer.step()
                # Stop updating early if KL divergence exceeds target_kl
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                if approx_kl > target_kl:
                    break

            # 4. Logging & Checkpointing
            fps = int(global_step / (time.time() - start_time))
            avg_ret = np.mean(completed_returns[-10:]) if completed_returns else ep_return
            avg_rooms = np.mean(completed_rooms[-10:]) if completed_rooms else len(env.visited_rooms)
            print(
                f"Update {update:4d}/{num_updates} | Step {global_step:6d} | FPS: {fps:3d} | "
                f"Avg10 Return: {avg_ret:+6.2f} | Avg10 Rooms: {avg_rooms:.1f} | "
                f"PG Loss: {pg_loss.item():.4f} | V Loss: {v_loss.item():.4f}"
            )
            

            if update % 20 == 0:
                ckpt_path = os.path.join(checkpoint_dir, f"ppo_isaac_step{global_step}.pt")
                torch.save(agent.state_dict(), ckpt_path)
                print(f"  [Saved Checkpoint] {ckpt_path}")
            if len(completed_returns) >= 5 and avg_ret > best_avg_return:
                best_avg_return = avg_ret
                torch.save(agent.state_dict(), os.path.join(checkpoint_dir, "ppo_isaac_best.pt"))
                print(f"  [New Best Model] Avg10 Return: {best_avg_return:+.2f}")

    except KeyboardInterrupt:
        print("\n[PPO] Training interrupted by user. Saving emergency checkpoint...")
        torch.save(agent.state_dict(), os.path.join(checkpoint_dir, "ppo_isaac_interrupted.pt"))
    finally:
        env.close()


if __name__ == "__main__":
    train()