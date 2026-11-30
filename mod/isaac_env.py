import socket
import math
from collections import deque
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class IsaacCombatEnv(gym.Env):
    """
    Custom Gymnasium environment for aggressive, low-damage combat and full-floor exploration
    in The Binding of Isaac.
    """

    metadata = {"render_modes": ["human"]}

    MOVE_MAP = [
        (0.0, 0.0),
        (0.0, -1.0),
        (0.0, 1.0),
        (-1.0, 0.0),
        (1.0, 0.0),
        (-0.707, -0.707),
        (0.707, -0.707),
        (-0.707, 0.707),
        (0.707, 0.707),
    ]

    SHOOT_MAP = [
        (0.0, 0.0),
        (0.0, -1.0),
        (0.0, 1.0),
        (-1.0, 0.0),
        (1.0, 0.0),
    ]

    ROOM_TYPE_BUCKETS = {
        1: 0,   # ROOM_DEFAULT
        4: 1,   # ROOM_TREASURE
        12: 1,  # ROOM_LIBRARY
        24: 1,  # ROOM_PLANETARIUM
        5: 2,   # ROOM_BOSS
        6: 2,   # ROOM_MINIBOSS
        2: 3,   # ROOM_SHOP
        9: 3,   # ROOM_ARCADE
        20: 3,  # ROOM_CHEST
        21: 3,  # ROOM_DICE
        7: 4,   # ROOM_SECRET
        8: 4,   # ROOM_SUPERSECRET
        14: 5,  # ROOM_DEVIL
        15: 5,  # ROOM_ANGEL
        13: 6,  # ROOM_SACRIFICE
        10: 7,  # ROOM_CURSE
        11: 7,  # ROOM_CHALLENGE
    }

    ROOM_DISCOVERY_REWARD = {
        1: 2.50,    # Normal room
        4: 5.00,    # Treasure room
        12: 4.00,   # Library
        24: 5.00,   # Planetarium
        5: 6.00,    # Boss room
        6: 3.50,    # Mini-boss
        2: 2.00,    # Shop
        7: 3.50,    # Secret room
        8: 3.50,    # Super secret room
        14: 4.50,   # Devil room
        15: 4.50,   # Angel room
        13: -0.50,  # Sacrifice room
        10: -0.50,  # Curse room
    }

    MAX_ENEMIES = 5
    MAX_PROJECTILES = 5
    MAX_DOORS = 4
    MAX_PICKUPS = 3

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 5555,
        max_no_progress: int = 600,
        max_episode_steps: int = 2000,
    ):
        super().__init__()
        self.host = host
        self.port = port
        self.max_no_progress = max_no_progress
        self.max_episode_steps = max_episode_steps

        self.no_progress_steps = 0.0
        self.clear_room_steps = 0
        self.pickup_chase_steps = 0
        self.button_sweep_idx = 0
        self.dmg_since_progress_reset = 0.0
        self.boss_kills = 0
        self.last_pos = None
        self.stuck_ticks = 0

        self.room_dmg_reward_by_idx = {}
        self.room_visit_counts = {}
        self.best_target_dist_by_room = {}
        self.room_dmg_taken = 0.0

        self.action_space = spaces.MultiDiscrete([len(self.MOVE_MAP), len(self.SHOOT_MAP)])

        # 6 (self) + 2 (frontier compass dx, dy) + 16 (wall sensors) + 8 (room)
        # + 25 (enemies) + 25 (projs) + 20 (doors) + 12 (pickups) = 114
        obs_dim = (
            6
            + 2
            + 16
            + 8
            + (self.MAX_ENEMIES * 5)
            + (self.MAX_PROJECTILES * 5)
            + (self.MAX_DOORS * 5)
            + (self.MAX_PICKUPS * 4)
        )
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(obs_dim,), dtype=np.float32)

        self.server_sock = None
        self.conn = None
        self.stream = None
        self.has_initial_packet = False
        self._open_listener()

        self.prev_hp = None
        self.prev_total_enemy_hp = None
        self.prev_enemy_count = 0
        self.prev_room_idx = None
        self.visited_rooms = set()
        self.room_neighbors = {}
        self.room_has_unvisited = {}
        self.prev_item_count = 0
        self.prev_pickup_count = 0
        self.prev_is_clear = True
        self.sweep_target_dist = None
        self.step_count = 0

    def _open_listener(self):
        if self.server_sock:
            try:
                self.server_sock.close()
            except Exception:
                pass
        self.server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_sock.bind((self.host, self.port))
        self.server_sock.listen(1)

    def _drop_client(self):
        for obj in (self.stream, self.conn):
            if obj:
                try:
                    obj.close()
                except Exception:
                    pass
        self.stream = None
        self.conn = None
        self.has_initial_packet = False

    def _ensure_connected(self):
        if self.conn is None:
            if self.server_sock is None or self.server_sock.fileno() == -1:
                self._open_listener()
            print(f"[IsaacEnv] Waiting for Isaac client on {self.host}:{self.port}...")
            self.conn, addr = self.server_sock.accept()
            self.conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.conn.settimeout(15.0)
            self.stream = self.conn.makefile("r", encoding="utf-8")
            self.server_sock.close()
            self.server_sock = None
            self.has_initial_packet = False
            print(f"[IsaacEnv] Connected to {addr} on port {self.port}!")

    def _send_command(self, cmd: str):
        self.conn.sendall((cmd + "\n").encode("utf-8"))

    def _read_state_packet(self):
        line = self.stream.readline()
        if not line:
            raise ConnectionError("Isaac disconnected unexpectedly.")
        parts = line.strip().split("|")

        tick = int(parts[0])
        hp = float(parts[1])
        max_hp = max(float(parts[2]), 1.0)
        px, py = float(parts[3]), float(parts[4])
        vx, vy = float(parts[5]), float(parts[6])
        tl_x, tl_y = float(parts[7]), float(parts[8])
        br_x, br_y = float(parts[9]), float(parts[10])
        is_clear = int(parts[11]) == 1
        room_type = int(parts[12])
        room_idx = int(parts[13])
        item_count = int(parts[14])
        collides_grid = int(parts[15]) == 1

        wall_sensors = (
            [float(x) for x in parts[16].split(",")]
            if len(parts) > 16 and parts[16]
            else [0.0] * 16
        )

        enemies = []
        if len(parts) > 17 and parts[17]:
            for item in parts[17].split(";"):
                ex, ey, evx, evy, ehp = map(float, item.split(","))
                enemies.append((ex, ey, evx, evy, ehp))

        projectiles = []
        if len(parts) > 18 and parts[18]:
            for item in parts[18].split(";"):
                bx, by, bvx, bvy = map(float, item.split(","))
                projectiles.append((bx, by, bvx, bvy))

        doors = []
        if len(parts) > 19 and parts[19]:
            for item in parts[19].split(";"):
                dx, dy, is_open, target_type, target_idx = map(float, item.split(","))
                doors.append((dx, dy, int(is_open), int(target_type), int(target_idx)))

        pickups = []
        if len(parts) > 20 and parts[20]:
            for item in parts[20].split(";"):
                ix, iy, variant, subtype = map(float, item.split(","))
                pickups.append((ix, iy, int(variant), int(subtype)))

        return {
            "tick": tick,
            "hp": hp,
            "max_hp": max_hp,
            "pos": (px, py),
            "vel": (vx, vy),
            "bounds": (tl_x, tl_y, br_x, br_y),
            "is_clear": is_clear,
            "room_type": room_type,
            "room_idx": room_idx,
            "item_count": item_count,
            "collides_grid": collides_grid,
            "wall_sensors": wall_sensors,
            "enemies": enemies,
            "projectiles": projectiles,
            "doors": doors,
            "pickups": pickups,
        }

    def _update_floor_graph(self, state: dict):
        r_idx = state["room_idx"]
        neighbors = self.room_neighbors.setdefault(r_idx, set())
        has_unvisited = False
        for _, _, is_open, target_type, target_idx in state["doors"]:
            if target_idx >= 0 and is_open == 1:
                neighbors.add(target_idx)
                if target_idx not in self.visited_rooms and target_type not in (10, 13):
                    has_unvisited = True
        self.room_has_unvisited[r_idx] = has_unvisited

    def _get_frontier_door(self, state: dict):
        px, py = state["pos"]
        open_doors = [d for d in state["doors"] if d[2] == 1 and d[4] >= 0]
        if not open_doors:
            return None

        unvisited = [d for d in open_doors if d[4] not in self.visited_rooms and d[3] not in (10, 13)]
        if unvisited:
            return min(unvisited, key=lambda d: math.hypot(d[0] - px, d[1] - py))

        start = state["room_idx"]
        queue = deque([(start, None)])
        seen = {start}
        while queue:
            curr, first_step_room = queue.popleft()
            if curr != start and self.room_has_unvisited.get(curr, False):
                matching = [d for d in open_doors if d[4] == first_step_room]
                if matching:
                    return matching[0]
            for nxt in self.room_neighbors.get(curr, ()):
                if nxt not in seen and nxt in self.visited_rooms:
                    seen.add(nxt)
                    queue.append((nxt, nxt if first_step_room is None else first_step_room))

        return min(open_doors, key=lambda d: math.hypot(d[0] - px, d[1] - py))

    def _encode_room_type(self, room_type: int) -> list:
        vec = [0.0] * 8
        bucket = self.ROOM_TYPE_BUCKETS.get(room_type, 7)
        vec[bucket] = 1.0
        return vec

    def _compute_nav_target(self, state: dict):
        px, py = state["pos"]

        # Uncleared room with 0 enemies = floor buttons/plates; sweep room quadrants to press them
        if not state["is_clear"] and len(state["enemies"]) == 0:
            tl_x, tl_y, br_x, br_y = state["bounds"]
            cx, cy = (tl_x + br_x) * 0.5, (tl_y + br_y) * 0.5
            ox, oy = (br_x - tl_x) * 0.26, (br_y - tl_y) * 0.26
            waypoints = [
                (cx, cy),
                (cx - ox, cy - oy),
                (cx + ox, cy - oy),
                (cx + ox, cy + oy),
                (cx - ox, cy + oy),
            ]
            wp = waypoints[self.button_sweep_idx % len(waypoints)]
            if math.hypot(wp[0] - px, wp[1] - py) < 40.0:
                self.button_sweep_idx = (self.button_sweep_idx + 1) % len(waypoints)
                self.sweep_target_dist = None
                wp = waypoints[self.button_sweep_idx]
            return wp

        if state["pickups"] and self.pickup_chase_steps < 45:
            collectibles = [p for p in state["pickups"] if p[2] == 100]
            pool = collectibles if collectibles else state["pickups"]
            best_p = min(pool, key=lambda p: math.hypot(p[0] - px, p[1] - py))
            return (best_p[0], best_p[1])

        frontier_door = self._get_frontier_door(state)
        if frontier_door is not None:
            return (frontier_door[0], frontier_door[1])
        return None

    def _build_obs(self, state: dict) -> np.ndarray:
        px, py = state["pos"]
        vx, vy = state["vel"]
        tl_x, tl_y, br_x, br_y = state["bounds"]

        room_w = max(br_x - tl_x, 1.0)
        room_h = max(br_y - tl_y, 1.0)
        cx, cy = (tl_x + br_x) * 0.5, (tl_y + br_y) * 0.5

        # 1. Self state (6 floats)
        obs = [
            (px - cx) / (room_w * 0.5),
            (py - cy) / (room_h * 0.5),
            vx / 10.0,
            vy / 10.0,
            state["hp"] / state["max_hp"],
            1.0 if state["is_clear"] else 0.0,
        ]

        # 2. Frontier Compass: normalized vector to next unexplored room/pickup/button sweep (2 floats)
        nav_target = self._compute_nav_target(state)
        if nav_target is not None:
            obs.extend([(nav_target[0] - px) / room_w, (nav_target[1] - py) / room_h])
        else:
            obs.extend([0.0, 0.0])

        # 3. 8-direction x 2-radius local wall/obstacle sensors (16 floats)
        walls = state["wall_sensors"][:16]
        if len(walls) < 16:
            walls.extend([0.0] * (16 - len(walls)))
        obs.extend(walls)

        # 4. Current room type one-hot (8 floats)
        obs.extend(self._encode_room_type(state["room_type"]))

        # 5. Nearest MAX_ENEMIES (25 floats)
        sorted_enemies = sorted(
            state["enemies"], key=lambda e: math.hypot(e[0] - px, e[1] - py)
        )[: self.MAX_ENEMIES]
        for ex, ey, evx, evy, ehp in sorted_enemies:
            obs.extend([
                (ex - px) / room_w,
                (ey - py) / room_h,
                evx / 10.0,
                evy / 10.0,
                min(ehp / 100.0, 4.0),
            ])
        obs.extend([0.0] * (5 * (self.MAX_ENEMIES - len(sorted_enemies))))

        # 6. Nearest MAX_PROJECTILES (25 floats)
        sorted_projs = sorted(
            state["projectiles"], key=lambda b: math.hypot(b[0] - px, b[1] - py)
        )[: self.MAX_PROJECTILES]
        for bx, by, bvx, bvy in sorted_projs:
            dx = (bx - px) / room_w
            dy = (by - py) / room_h
            obs.extend([dx, dy, bvx / 15.0, bvy / 15.0, math.hypot(dx, dy)])
        obs.extend([0.0] * (5 * (self.MAX_PROJECTILES - len(sorted_projs))))

        # 7. Doors sorted by unvisited first, then distance (4 * 5 = 20 floats)
        sorted_doors = sorted(
            state["doors"],
            key=lambda d: (1 if d[4] in self.visited_rooms else 0, math.hypot(d[0] - px, d[1] - py)),
        )[: self.MAX_DOORS]
        for dx_pos, dy_pos, is_open, target_type, target_idx in sorted_doors:
            target_bucket = self.ROOM_TYPE_BUCKETS.get(target_type, 7) / 7.0
            is_unvisited = 0.0 if target_idx in self.visited_rooms else 1.0
            obs.extend([
                (dx_pos - px) / room_w,
                (dy_pos - py) / room_h,
                float(is_open),
                target_bucket,
                is_unvisited,
            ])
        obs.extend([0.0] * (5 * (self.MAX_DOORS - len(sorted_doors))))

        # 8. Nearest Pickups / Pedestal Items (3 * 4 = 12 floats)
        sorted_pickups = sorted(
            state["pickups"], key=lambda p: math.hypot(p[0] - px, p[1] - py)
        )[: self.MAX_PICKUPS]
        for ix, iy, variant, subtype in sorted_pickups:
            is_collectible = 1.0 if variant == 100 else 0.0
            obs.extend([
                (ix - px) / room_w,
                (iy - py) / room_h,
                is_collectible,
                min(variant / 100.0, 2.0),
            ])
        obs.extend([0.0] * (4 * (self.MAX_PICKUPS - len(sorted_pickups))))

        return np.clip(np.array(obs, dtype=np.float32), -10.0, 10.0)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        while True:
            try:
                self._ensure_connected()
                if not self.has_initial_packet:
                    state = self._read_state_packet()
                    self.has_initial_packet = True
                else:
                    self._send_command("RESET")
                    while True:
                        state = self._read_state_packet()
                        if state["tick"] <= 12 and state["hp"] > 0:
                            break
                        self._send_command("0.0,0.0,0.0,0.0")
                break
            except (ConnectionError, OSError) as e:
                print(f"[IsaacEnv:{self.port}] Connection lost during reset ({e}); waiting for reconnect...")
                self._drop_client()

        self.step_count = 0
        self.no_progress_steps = 0.0
        self.clear_room_steps = 0
        self.pickup_chase_steps = 0
        self.button_sweep_idx = 0
        self.dmg_since_progress_reset = 0.0
        self.boss_kills = 0
        self.last_pos = state["pos"]
        self.stuck_ticks = 0

        self.room_dmg_reward_by_idx = {}
        self.room_visit_counts = {state["room_idx"]: 1}
        self.best_target_dist_by_room = {}
        self.room_dmg_taken = 0.0

        self.prev_hp = state["hp"]
        self.prev_total_enemy_hp = sum(e[4] for e in state["enemies"])
        self.prev_enemy_count = len(state["enemies"])
        self.prev_room_idx = state["room_idx"]
        self.visited_rooms = {state["room_idx"]}
        self.room_neighbors = {}
        self.room_has_unvisited = {}
        self._update_floor_graph(state)

        self.prev_item_count = state["item_count"]
        self.prev_pickup_count = len(state["pickups"])
        self.prev_is_clear = state["is_clear"]
        self.sweep_target_dist = None

        nav_target = self._compute_nav_target(state)
        if nav_target is not None:
            self.best_target_dist_by_room[state["room_idx"]] = math.hypot(
                nav_target[0] - state["pos"][0], nav_target[1] - state["pos"][1]
            )

        return self._build_obs(state), {
            "rooms_visited": len(self.visited_rooms),
            "boss_killed": False,
            "boss_kills": 0,
        }

    def step(self, action):
        move_idx, shoot_idx = int(action[0]), int(action[1])
        mx, my = self.MOVE_MAP[move_idx]
        sx, sy = self.SHOOT_MAP[shoot_idx]

        try:
            self._send_command(f"{mx:.3f},{my:.3f},{sx:.3f},{sy:.3f}")
            state = self._read_state_packet()
        except (ConnectionError, OSError) as e:
            print(f"[IsaacEnv:{self.port}] Connection dropped mid-step ({e}); truncating episode & reconnecting...")
            self._drop_client()
            obs, info = self.reset()
            return obs, 0.0, False, True, info

        self.step_count += 1

        reward = -0.002
        made_progress = False
        is_boss_room = state["room_type"] in (5, 6)

        # Physical stuck detector (pushing into rocks/corners without moving)
        px, py = state["pos"]
        if self.last_pos is not None and (abs(mx) + abs(my)) > 0.0:
            if math.hypot(px - self.last_pos[0], py - self.last_pos[1]) < 1.5:
                self.stuck_ticks += 1
            else:
                self.stuck_ticks = 0
        else:
            self.stuck_ticks = 0
        self.last_pos = (px, py)

        if self.stuck_ticks > 15:
            reward -= 0.05
            self.no_progress_steps += 2.0

        # 1. Room transition, discovery reward & strict anti-door-bounce penalty
        curr_room = state["room_idx"]
        if curr_room != self.prev_room_idx:
            self.clear_room_steps = 0
            self.pickup_chase_steps = 0
            self.button_sweep_idx = 0
            self.sweep_target_dist = None
            self.room_dmg_taken = 0.0
            self.dmg_since_progress_reset = 0.0
            self.stuck_ticks = 0
            self.room_visit_counts[curr_room] = self.room_visit_counts.get(curr_room, 0) + 1

            if curr_room not in self.visited_rooms:
                self.visited_rooms.add(curr_room)
                reward += self.ROOM_DISCOVERY_REWARD.get(state["room_type"], 2.0)
                made_progress = True
            elif self.room_visit_counts[curr_room] > 2:
                reward -= 2.50
                self.no_progress_steps += 40.0

            self.prev_room_idx = curr_room
            self.prev_total_enemy_hp = sum(e[4] for e in state["enemies"])
            self.prev_enemy_count = len(state["enemies"])

            # 2-tick doorway brake when entering an active combat/boss room
            if not state["is_clear"] and len(state["enemies"]) > 0:
                for _ in range(2):
                    try:
                        self._send_command("0.0,0.0,0.0,0.0")
                        state = self._read_state_packet()
                    except (ConnectionError, OSError):
                        break
                px, py = state["pos"]
                self.last_pos = (px, py)

        self._update_floor_graph(state)

        # 2. Aggressive combat damage & kill bonus
        curr_enemy_hp = sum(e[4] for e in state["enemies"])
        curr_enemy_count = len(state["enemies"])
        max_room_dmg_reward = 45.0 if is_boss_room else 6.0
        earned_in_room = self.room_dmg_reward_by_idx.get(curr_room, 0.0)

        if curr_enemy_hp < self.prev_total_enemy_hp:
            dmg_dealt = self.prev_total_enemy_hp - curr_enemy_hp
            self.dmg_since_progress_reset += dmg_dealt
            raw_dmg_rew = min(dmg_dealt * 0.12, 3.0)
            allowed_rew = max(0.0, max_room_dmg_reward - earned_in_room)
            actual_dmg_rew = min(raw_dmg_rew, allowed_rew)
            if actual_dmg_rew > 0.0:
                reward += actual_dmg_rew
                self.room_dmg_reward_by_idx[curr_room] = earned_in_room + actual_dmg_rew
            # Require sustained damage (>= 12 HP) so stray tears don't stall boss fights forever
            if self.dmg_since_progress_reset >= 12.0:
                made_progress = True
                self.dmg_since_progress_reset = 0.0

        if curr_enemy_count < self.prev_enemy_count and earned_in_room < max_room_dmg_reward:
            kills = self.prev_enemy_count - curr_enemy_count
            kill_bonus = (6.0 if is_boss_room else 0.75) * kills
            reward += kill_bonus
            self.room_dmg_reward_by_idx[curr_room] = min(
                max_room_dmg_reward, self.room_dmg_reward_by_idx.get(curr_room, 0.0) + kill_bonus
            )
            made_progress = True

        self.prev_total_enemy_hp = curr_enemy_hp
        self.prev_enemy_count = curr_enemy_count

        # 3. Balanced damage penalty
        if state["hp"] < self.prev_hp:
            hp_lost = self.prev_hp - state["hp"]
            self.room_dmg_taken += hp_lost
            reward -= hp_lost * 2.0
        elif state["hp"] > self.prev_hp:
            reward += (state["hp"] - self.prev_hp) * 1.0
        self.prev_hp = state["hp"]

        # 4. Room clear + Flawless combat bonus + Boss Kill tracking
        boss_killed_now = False
        if state["is_clear"] and not self.prev_is_clear:
            clear_bonus = 12.0 if is_boss_room else 3.0
            flawless_bonus = 3.0 if self.room_dmg_taken == 0 else 0.0
            reward += clear_bonus + flawless_bonus
            made_progress = True
            if state["room_type"] == 5:
                self.boss_kills += 1
                boss_killed_now = True
        self.prev_is_clear = state["is_clear"]

        # 5. Collectible / Pickup acquisition
        if state["item_count"] > self.prev_item_count:
            reward += 4.0 * (state["item_count"] - self.prev_item_count)
            self.pickup_chase_steps = 0
            made_progress = True
        elif state["is_clear"] and len(state["pickups"]) < self.prev_pickup_count:
            reward += 0.75
            self.pickup_chase_steps = 0
            made_progress = True
        self.prev_item_count = state["item_count"]
        self.prev_pickup_count = len(state["pickups"])

        # 6. Anti-corner-camping arena repulsion, projectile avoidance & circle-strafing
        vx, vy = state["vel"]
        speed = math.hypot(vx, vy)
        is_shooting = (abs(sx) + abs(sy)) > 0.0
        tl_x, tl_y, br_x, br_y = state["bounds"]
        cx, cy = (tl_x + br_x) * 0.5, (tl_y + br_y) * 0.5
        half_w = max((br_x - tl_x) * 0.5, 1.0)
        half_h = max((br_y - tl_y) * 0.5, 1.0)

        if len(state["projectiles"]) > 0:
            nearest_b = min(state["projectiles"], key=lambda b: math.hypot(b[0] - px, b[1] - py))
            bdx, bdy = px - nearest_b[0], py - nearest_b[1]
            bdist = math.hypot(bdx, bdy)
            if bdist < 65.0:
                approaching = (bdx * nearest_b[2] + bdy * nearest_b[3]) > 0.0
                scale = 0.045 if approaching else 0.025
                reward -= scale * (1.0 - bdist / 65.0)

        if len(state["enemies"]) > 0:
            norm_x = abs(px - cx) / half_w
            norm_y = abs(py - cy) / half_h
            max_norm = max(norm_x, norm_y)
            if norm_x > 0.70 and norm_y > 0.70:
                reward -= 0.14 if is_boss_room else 0.08
            elif max_norm > 0.80:
                reward -= 0.07 if is_boss_room else 0.04

            inner_walls = state["wall_sensors"][0:16:2]
            inner_wall_hits = sum(1 for w in inner_walls if w > 0.5)
            if inner_wall_hits >= 2:
                reward -= 0.025 * (inner_wall_hits - 1)
            if speed < 1.2:
                reward -= 0.020

            nearest_e = min(state["enemies"], key=lambda e: math.hypot(e[0] - px, e[1] - py))
            edx, edy = nearest_e[0] - px, nearest_e[1] - py
            edist = math.hypot(edx, edy)
            if edist < 75.0:
                reward -= 0.045 * (1.0 - edist / 75.0)
            elif is_shooting and speed >= 1.2 and 100.0 <= edist <= 265.0:
                ux, uy = edx / edist, edy / edist
                aim_align = (sx * ux) + (sy * uy)
                if aim_align > 0.6:
                    tangential_speed = abs((vx * -uy) + (vy * ux))
                    strafe_bonus = 0.008 if tangential_speed > 1.2 else 0.0
                    reward += 0.006 + strafe_bonus
        else:
            if is_shooting:
                reward -= 0.005

        # 7. Floor-persistent frontier navigation & button-room sweep
        if not state["is_clear"] and len(state["enemies"]) == 0:
            nav_target = self._compute_nav_target(state)
            if nav_target is not None:
                dist = math.hypot(nav_target[0] - px, nav_target[1] - py)
                if self.sweep_target_dist is not None and dist < self.sweep_target_dist:
                    reward += float(np.clip((self.sweep_target_dist - dist) * 0.006, 0.0, 0.03))
                self.sweep_target_dist = dist
        elif state["is_clear"] and len(state["enemies"]) == 0:
            self.clear_room_steps += 1
            if state["pickups"]:
                self.pickup_chase_steps += 1
            else:
                self.pickup_chase_steps = 0

            if self.clear_room_steps > 35:
                reward -= 0.020

            nav_target = self._compute_nav_target(state)
            if nav_target is not None:
                dist = math.hypot(nav_target[0] - px, nav_target[1] - py)
                best_dist = self.best_target_dist_by_room.get(curr_room)
                if best_dist is None:
                    self.best_target_dist_by_room[curr_room] = dist
                elif dist < best_dist:
                    reward += float(np.clip((best_dist - dist) * 0.012, 0.0, 0.06))
                    self.best_target_dist_by_room[curr_room] = dist
        else:
            self.clear_room_steps = 0

        # 8. Reset on death, stagnation, or hard 2000-step episode cap
        if made_progress:
            self.no_progress_steps = 0.0
        elif len(state["enemies"]) > 0:
            self.no_progress_steps += 0.55 if is_boss_room else 0.50
        else:
            self.no_progress_steps += 1.0

        terminated = state["hp"] <= 0
        if terminated:
            reward -= 4.0

        stagnated = (self.no_progress_steps >= self.max_no_progress) or (self.step_count >= self.max_episode_steps)
        if stagnated:
            reward -= 5.0

        truncated = stagnated

        info = {
            "rooms_visited": len(self.visited_rooms),
            "boss_killed": boss_killed_now,
            "boss_kills": self.boss_kills,
        }
        return self._build_obs(state), float(np.clip(reward, -10.0, 10.0)), terminated, truncated, info

    def close(self):
        self._drop_client()
        if self.server_sock:
            try:
                self.server_sock.close()
            except Exception:
                pass