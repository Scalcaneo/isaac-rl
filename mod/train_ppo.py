import argparse
import os
import time
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from gymnasium.vector import AsyncVectorEnv

from isaac_env import IsaacCombatEnv


def parse_args():
    parser = argparse.ArgumentParser(description="Train PPO agent for Isaac RL")
    parser.add_argument("--envs", type=int, default=8, help="Number of parallel Isaac instances (e.g., 8 or 14)")
    parser.add_argument("--steps", type=int, default=3_000_000, help="Total environment timesteps")
    parser.add_argument("--port", type=int, default=5555, help="Starting TCP port")
    parser.add_argument("--fresh", action="store_true", help="Ignore v2 checkpoint and transfer from v1")
    return parser.parse_args()


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, move_dim: int, shoot_dim: int):
        super().__init__()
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


def load_with_obs_transfer(agent: ActorCritic, checkpoint_dir: str, device: torch.device, fresh: bool = False):
    v2_path = os.path.join(checkpoint_dir, "ppo_isaac_v2_best.pt")
    v1_path = os.path.join(checkpoint_dir, "ppo_isaac_best.pt")

    if not fresh and os.path.exists(v2_path):
        agent.load_state_dict(torch.load(v2_path, map_location=device))
        print(f"[PPO] Resumed v2 weights from {v2_path}")
        return

    if not os.path.exists(v1_path):
        print("[PPO] No prior checkpoint found; starting fresh.")
        return

    old_sd = torch.load(v1_path, map_location=device)
    new_sd = agent.state_dict()

    for key, new_tensor in new_sd.items():
        if key not in old_sd:
            continue
        old_tensor = old_sd[key]
        if old_tensor.shape == new_tensor.shape:
            new_sd[key] = old_tensor
        elif old_tensor.ndim == 2 and old_tensor.shape[1] == 106 and new_tensor.shape[1] == 114:
            transferred = torch.zeros_like(new_tensor)
            transferred[:, 0:8] = old_tensor[:, 0:8]
            transferred[:, 8:24:2] = old_tensor[:, 8:16]
            transferred[:, 24:114] = old_tensor[:, 16:106]
            new_sd[key] = transferred

    agent.load_state_dict(new_sd)
    print(f"[PPO] Transferred 106-dim weights -> 114-dim model from {v1_path}")


def make_env(port: int):
    def _thunk():
        return IsaacCombatEnv(port=port)
    return _thunk


def train():
    args = parse_args()
    num_envs = args.envs
    base_port = args.port
    total_timesteps = args.steps

    rollout_steps = 512
    batch_size = num_envs * rollout_steps
    minibatch_size = max(512, batch_size // 8)
    update_epochs = 4
    gamma = 0.99
    gae_lambda = 0.95
    clip_coef = 0.2
    ent_coef_start = 0.02
    ent_coef_end = 0.005
    vf_coef = 0.5
    max_grad_norm = 0.5
    learning_rate = 2.5e-4

    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PPO] Training on device: {device} with {num_envs} parallel instances")

    env_fns = [make_env(base_port + i) for i in range(num_envs)]
    envs = AsyncVectorEnv(env_fns)
    obs_dim = envs.single_observation_space.shape[0]
    move_dim, shoot_dim = envs.single_action_space.nvec

    agent = ActorCritic(obs_dim, int(move_dim), int(shoot_dim)).to(device)
    load_with_obs_transfer(agent, checkpoint_dir, device, fresh=args.fresh)

    optimizer = optim.Adam(agent.parameters(), lr=learning_rate, eps=1e-5)

    obs_buf = torch.zeros((rollout_steps, num_envs, obs_dim), device=device)
    actions_buf = torch.zeros((rollout_steps, num_envs, 2), dtype=torch.long, device=device)
    logprobs_buf = torch.zeros((rollout_steps, num_envs), device=device)
    rewards_buf = torch.zeros((rollout_steps, num_envs), device=device)
    dones_buf = torch.zeros((rollout_steps, num_envs), device=device)
    values_buf = torch.zeros((rollout_steps, num_envs), device=device)

    global_step = 0
    num_updates = total_timesteps // batch_size

    obs_np, _ = envs.reset()
    next_obs = torch.tensor(obs_np, dtype=torch.float32, device=device)
    next_done = torch.zeros(num_envs, dtype=torch.float32, device=device)

    ep_returns = np.zeros(num_envs, dtype=np.float32)
    ep_lengths = np.zeros(num_envs, dtype=np.int32)
    completed_returns = deque(maxlen=20)
    completed_rooms = deque(maxlen=20)
    best_avg_score = 10.0
    #best_avg_score = -float("inf")

    start_time = time.time()

    try:
        for update in range(1, num_updates + 1):
            progress = (update - 1.0) / num_updates
            frac = 1.0 - progress
            optimizer.param_groups[0]["lr"] = max(frac * learning_rate, 2.5e-5)
            ent_coef = ent_coef_start + progress * (ent_coef_end - ent_coef_start)

            # 1. Collect parallel rollouts across all instances
            for step in range(rollout_steps):
                global_step += num_envs
                obs_buf[step] = next_obs
                dones_buf[step] = next_done

                with torch.no_grad():
                    action, logprob, _, value = agent.get_action_and_value(next_obs)
                    values_buf[step] = value

                actions_buf[step] = action
                logprobs_buf[step] = logprob

                next_obs_np, rewards, terminateds, truncateds, infos = envs.step(action.cpu().numpy())
                episode_ended = np.logical_or(terminateds, truncateds)

                # Bootstrap value on truncation using final_observation so GAE never leaks across resets
                step_rewards = rewards.copy()
                if "final_observation" in infos:
                    for i in range(num_envs):
                        if truncateds[i] and not terminateds[i] and infos["final_observation"][i] is not None:
                            with torch.no_grad():
                                fin_obs = torch.tensor(
                                    infos["final_observation"][i], dtype=torch.float32, device=device
                                ).unsqueeze(0)
                                step_rewards[i] += gamma * agent.get_value(fin_obs).item()

                rewards_buf[step] = torch.tensor(step_rewards, dtype=torch.float32, device=device)

                ep_returns += rewards
                ep_lengths += 1

                for i in range(num_envs):
                    if episode_ended[i]:
                        rooms = 1
                        if "final_info" in infos and infos["final_info"][i] is not None:
                            rooms = infos["final_info"][i].get("rooms_visited", 1)
                        elif "rooms_visited" in infos:
                            rooms = int(infos["rooms_visited"][i])

                        completed_returns.append(float(ep_returns[i]))
                        completed_rooms.append(rooms)
                        print(
                            f"  [Env {i} Done] Step {global_step:7d} | Return: {ep_returns[i]:+6.2f} | "
                            f"Length: {ep_lengths[i]:4d} | Rooms: {rooms}"
                        )
                        ep_returns[i] = 0.0
                        ep_lengths[i] = 0

                next_obs = torch.tensor(next_obs_np, dtype=torch.float32, device=device)
                next_done = torch.tensor(episode_ended.astype(np.float32), dtype=torch.float32, device=device)

            # 2. Vectorized Generalized Advantage Estimation (GAE)
            with torch.no_grad():
                next_value = agent.get_value(next_obs)
                advantages = torch.zeros_like(rewards_buf, device=device)
                lastgaelam = torch.zeros(num_envs, device=device)
                for t in reversed(range(rollout_steps)):
                    if t == rollout_steps - 1:
                        nextnonterminal = 1.0 - next_done
                        nextvalues = next_value
                    else:
                        nextnonterminal = 1.0 - dones_buf[t + 1]
                        nextvalues = values_buf[t + 1]
                    delta = rewards_buf[t] + gamma * nextvalues * nextnonterminal - values_buf[t]
                    advantages[t] = lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
                returns = advantages + values_buf

            # 3. Flatten (rollout_steps, num_envs) -> (batch_size,) and run PPO update
            b_obs = obs_buf.reshape((-1, obs_dim))
            b_logprobs = logprobs_buf.reshape(-1)
            b_actions = actions_buf.reshape((-1, 2))
            b_advantages = advantages.reshape(-1)
            b_returns = returns.reshape(-1)

            b_inds = np.arange(batch_size)
            for _ in range(update_epochs):
                np.random.shuffle(b_inds)
                for start in range(0, batch_size, minibatch_size):
                    mb_inds = b_inds[start : start + minibatch_size]
                    _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                        b_obs[mb_inds], b_actions[mb_inds]
                    )
                    logratio = newlogprob - b_logprobs[mb_inds]
                    ratio = logratio.exp()

                    mb_advantages = b_advantages[mb_inds]
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                    pg_loss1 = -mb_advantages * ratio
                    pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    v_loss = nn.functional.smooth_l1_loss(newvalue, b_returns[mb_inds])
                    entropy_loss = entropy.mean()
                    loss = pg_loss - ent_coef * entropy_loss + vf_coef * v_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
                    optimizer.step()

            fps = int(global_step / max(time.time() - start_time, 1e-5))
            avg_ret = np.mean(completed_returns) if completed_returns else 0.0
            avg_rooms = np.mean(completed_rooms) if completed_rooms else 0.0
            print(
                f"Update {update:4d}/{num_updates} | Step {global_step:7d} | FPS: {fps:3d} | "
                f"Avg20 Return: {avg_ret:+6.2f} | Avg20 Rooms: {avg_rooms:3.1f} | "
                f"PG Loss: {pg_loss.item():+.4f} | V Loss: {v_loss.item():.4f}"
            )

            composite_score = avg_ret + (avg_rooms * 2.0)
            if len(completed_returns) >= 15 and avg_ret > 4.0 and composite_score > best_avg_score:
                best_avg_score = composite_score
                torch.save(agent.state_dict(), os.path.join(checkpoint_dir, "ppo_isaac_v2_best.pt"))
                print(f"  [New Best Model] Avg20 Return: {avg_ret:+.2f} | Avg20 Rooms: {avg_rooms:.1f}")

            if update % 20 == 0:
                ckpt_path = os.path.join(checkpoint_dir, f"ppo_isaac_v2_step{global_step}.pt")
                torch.save(agent.state_dict(), ckpt_path)
                print(f"  [Saved Checkpoint] {ckpt_path}")

    except KeyboardInterrupt:
        print("\n[PPO] Training interrupted by user. Saving emergency checkpoint...")
        torch.save(agent.state_dict(), os.path.join(checkpoint_dir, "ppo_isaac_v2_interrupted.pt"))
    finally:
        envs.close()


if __name__ == "__main__":
    train()