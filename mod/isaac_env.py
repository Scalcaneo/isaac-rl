import socket
import math
from collections import deque
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class IsaacCombatEnv(gym.Env):
    """
    Custom Gymnasium environment for aggressive combat and full-floor exploration in The Binding of Isaac.
    Includes a live floor-graph BFS frontier compass so the agent can backtrack out of dead ends.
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
        1: 1.25,    # Normal room
        4: 3.00,    # Treasure room
        12: 2.50,   # Library
        24: 3.00,   # Planetarium
        5: 2.50,    # Boss room
        6: 1.50,    # Mini-boss
        2: 1.00,    # Shop
        7: 2.00,    # Secret room
        8: 2.00,    # Super secret room
        14: 2.50,   # Devil room
        15: 2.50,   # Angel room
        13: -0.50,  # Sacrifice room
        10: -0.50,  # Curse room
    }

    MAX_ENEMIES = 5
    MAX_PROJECTILES = 5
    MAX_DOORS = 4
    MAX_PICKUPS = 3

    def __init__(self, host: str = "0.0.0.0", port: int = 5555, max_steps: int = 3000, max_no_progress: int = 250):
        super().__init__()
        self.host = host
        self.port = port
        self.max_steps = max_steps
        self.max_no_progress = max_no_progress
        self.no_progress_steps = 0
        self.room_aim_bonus_earned = 0.0

        self.action_space = spaces.MultiDiscrete([len(self.MOVE_MAP), len(self.SHOOT_MAP)])

        # 6 (self) + 2 (frontier compass dx, dy) + 8 (obstacles) + 8 (room) + 25 (enemies) + 25 (projs) + 20 (doors) + 12 (pickups) = 106
        obs_dim = (
            6
            + 2
            + 8
            + 8
            + (self.MAX_ENEMIES * 5)
            + (self.MAX_PROJECTILES * 5)
            + (self.MAX_DOORS * 5)
            + (self.MAX_PICKUPS * 4)
        )
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(obs_dim,), dtype=np.float32)

        self.server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_sock.bind((self.host, self.port))
        self.server_sock.listen(1)
        self.conn = None
        self.stream = None

        self.prev_hp = None
        self.prev_total_enemy_hp = None
        self.prev_room_idx = None
        self.visited_rooms = set()
        self.room_neighbors = {}       # room_idx -> set of adjacent target_room_idx
        self.room_has_unvisited = {}   # room_idx -> bool
        self.prev_item_count = 0
        self.prev_pickup_count = 0
        self.prev_is_clear = True
        self.prev_target_dist = None
        self.step_count = 0

    def _ensure_connected(self):
        if self.conn is None:
            print(f"[IsaacEnv] Waiting for Isaac client on {self.host}:{self.port}...")
            self.conn, addr = self.server_sock.accept()
            self.conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.stream = self.conn.makefile("r", encoding="utf-8")
            print(f"[IsaacEnv] Connected to {addr}!")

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

        obstacles = [float(x) for x in parts[15].split(",")] if len(parts) > 15 and parts[15] else [0.0] * 8

        enemies = []
        if len(parts) > 16 and parts[16]:
            for item in parts[16].split(";"):
                ex, ey, evx, evy, ehp = map(float, item.split(","))
                enemies.append((ex, ey, evx, evy, ehp))

        projectiles = []
        if len(parts) > 17 and parts[17]:
            for item in parts[17].split(";"):
                bx, by, bvx, bvy = map(float, item.split(","))
                projectiles.append((bx, by, bvx, bvy))

        doors = []
        if len(parts) > 18 and parts[18]:
            for item in parts[18].split(";"):
                dx, dy, is_open, target_type, target_idx = map(float, item.split(","))
                doors.append((dx, dy, int(is_open), int(target_type), int(target_idx)))

        pickups = []
        if len(parts) > 19 and parts[19]:
            for item in parts[19].split(";"):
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
            "obstacles": obstacles,
            "enemies": enemies,
            "projectiles": projectiles,
            "doors": doors,
            "pickups": pickups,
        }

    def _update_floor_graph(self, state: dict):
        """Record room connectivity so BFS can guide Isaac out of dead-end rooms."""
        r_idx = state["room_idx"]
        neighbors = self.room_neighbors.setdefault(r_idx, set())
        has_unvisited = False
        for _, _, is_open, target_type, target_idx in state["doors"]:
            if target_idx >= 0:
                neighbors.add(target_idx)
                # Ignore Sacrifice (13) and Curse (10) rooms as mandatory frontier targets
                if target_idx not in self.visited_rooms and target_type not in (10, 13):
                    has_unvisited = True
        self.room_has_unvisited[r_idx] = has_unvisited

    def _get_frontier_door(self, state: dict):
        """
        Return the door in the current room leading to an unvisited room,
        or via BFS across visited rooms to the nearest unexplored frontier.
        """
        px, py = state["pos"]
        open_doors = [d for d in state["doors"] if d[2] == 1 and d[4] >= 0]
        if not open_doors:
            return None

        # 1. Direct unvisited door (prefer Treasure/Boss/Normal over Sacrifice/Curse)
        unvisited = [d for d in open_doors if d[4] not in self.visited_rooms and d[3] not in (10, 13)]
        if unvisited:
            return min(unvisited, key=lambda d: math.hypot(d[0] - px, d[1] - py))

        # 2. BFS over known floor graph to find which door leads toward an unexplored room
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

        # 3. Fallback: nearest open door
        return min(open_doors, key=lambda d: math.hypot(d[0] - px, d[1] - py))

    def _encode_room_type(self, room_type: int) -> list:
        vec = [0.0] * 8
        bucket = self.ROOM_TYPE_BUCKETS.get(room_type, 7)
        vec[bucket] = 1.0
        return vec

    def _compute_nav_target(self, state: dict):
        """Returns (target_x, target_y) for pickups or frontier door when room is clear."""
        px, py = state["pos"]
        if state["pickups"]:
            best_p = min(state["pickups"], key=lambda p: math.hypot(p[0] - px, p[1] - py))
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

        # 2. Frontier Compass: normalized vector to next unexplored room/pickup (2 floats)
        nav_target = self._compute_nav_target(state)
        if nav_target is not None:
            obs.extend([(nav_target[0] - px) / room_w, (nav_target[1] - py) / room_h])
        else:
            obs.extend([0.0, 0.0])

        # 3. 8-direction local obstacle sensors (8 floats)
        obs.extend(state["obstacles"][:8])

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
                min(ehp / 50.0, 2.0),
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
        self._ensure_connected()

        self.conn.sendall(b"RESET\n")

        state = self._read_state_packet()
        self.prev_hp = state["hp"]
        self.prev_total_enemy_hp = sum(e[4] for e in state["enemies"])
        self.prev_room_idx = state["room_idx"]
        self.visited_rooms = {self.prev_room_idx}
        self.room_neighbors = {}
        self.room_has_unvisited = {}
        self._update_floor_graph(state)

        self.prev_item_count = state["item_count"]
        self.prev_pickup_count = len(state["pickups"])
        self.prev_is_clear = state["is_clear"]

        nav = self._compute_nav_target(state)
        self.prev_target_dist = math.hypot(nav[0] - state["pos"][0], nav[1] - state["pos"][1]) if nav else None
        self.step_count = 0
        self.step_count = 0
        self.no_progress_steps = 0
        self.room_aim_bonus_earned = 0.0

        return self._build_obs(state), {}

    def step(self, action):
        move_idx, shoot_idx = int(action[0]), int(action[1])
        mx, my = self.MOVE_MAP[move_idx]
        sx, sy = self.SHOOT_MAP[shoot_idx]

        self.conn.sendall(f"{mx},{my},{sx},{sy}\n".encode("utf-8"))

        state = self._read_state_packet()
        self.step_count += 1

        curr_hp = state["hp"]
        curr_enemy_hp = sum(e[4] for e in state["enemies"])
        curr_room_idx = state["room_idx"]
        curr_item_count = state["item_count"]
        curr_pickup_count = len(state["pickups"])
        same_room = (curr_room_idx == self.prev_room_idx)

        if not same_room:
            self.room_aim_bonus_earned = 0.0

        self._update_floor_graph(state)

        # Track whether Isaac made concrete progress on this step
        made_progress = False

        # 1. Capped combat rewards
        raw_damage_dealt = max(0.0, self.prev_total_enemy_hp - curr_enemy_hp) if same_room else 0.0
        damage_dealt = min(raw_damage_dealt, 15.0)
        if damage_dealt > 0.0:
            made_progress = True

        damage_taken = max(0.0, self.prev_hp - curr_hp)
        reward = (0.15 * damage_dealt) - (0.60 * damage_taken) - 0.005

        if same_room and state["is_clear"] and not self.prev_is_clear:
            reward += 2.5
            made_progress = True

        # 2. Dense cardinal aiming reward (capped at +1.5 per room to prevent infinite farming)
        px, py = state["pos"]
        if state["enemies"] and shoot_idx != 0 and self.room_aim_bonus_earned < 1.5:
            for ex, ey, _, _, _ in state["enemies"]:
                dx, dy = ex - px, ey - py
                if (abs(dy) < 32.0 and ((dx < 0 and sx < 0) or (dx > 0 and sx > 0))) or (
                    abs(dx) < 32.0 and ((dy < 0 and sy < 0) or (dy > 0 and sy > 0))
                ):
                    reward += 0.03
                    self.room_aim_bonus_earned += 0.03
                    break

        # 3. Potential-based navigation shaping using BFS frontier target
        nav = self._compute_nav_target(state)
        curr_target_dist = math.hypot(nav[0] - px, nav[1] - py) if nav else None
        if same_room and state["is_clear"] and self.prev_target_dist is not None and curr_target_dist is not None:
            dist_delta = (self.prev_target_dist - curr_target_dist) / 100.0
            reward += float(np.clip(dist_delta * 0.20, -0.06, 0.06))

        # 4. Sacrifice Room center-spike avoidance
        obs = self._build_obs(state)
        if state["room_type"] == 13 and abs(obs[0]) < 0.35 and abs(obs[1]) < 0.35:
            reward -= 0.15

        # 5. Room-type-aware exploration reward
        if curr_room_idx not in self.visited_rooms:
            self.visited_rooms.add(curr_room_idx)
            self._update_floor_graph(state)
            reward += self.ROOM_DISCOVERY_REWARD.get(state["room_type"], 0.75)
            made_progress = True

        # 6. Item & pickup rewards
        if curr_item_count > self.prev_item_count:
            reward += 3.5
            made_progress = True
        elif same_room and curr_pickup_count < self.prev_pickup_count:
            reward += 0.40
            made_progress = True

        # Update stagnation counter
        if made_progress:
            self.no_progress_steps = 0
        else:
            self.no_progress_steps += 1

        terminated = False
        truncated = False

        if curr_hp <= 0:
            reward -= 2.0
            terminated = True
        elif self.no_progress_steps >= self.max_no_progress:
            # Stalled for ~25 seconds without damage, pickups, or new rooms
            reward -= 0.5
            truncated = True
        elif self.step_count >= self.max_steps:
            truncated = True

        self.prev_hp = curr_hp
        self.prev_total_enemy_hp = curr_enemy_hp
        self.prev_room_idx = curr_room_idx
        self.prev_item_count = curr_item_count
        self.prev_pickup_count = curr_pickup_count
        self.prev_is_clear = state["is_clear"]
        self.prev_target_dist = curr_target_dist

        return obs, float(reward), terminated, truncated, {}

    def close(self):
        if self.conn:
            self.conn.close()
        self.server_sock.close()