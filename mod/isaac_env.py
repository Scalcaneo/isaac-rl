import socket
import math
from collections import deque
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class IsaacCombatEnv(gym.Env):
    """
    Custom Gymnasium environment for aggressive combat and full-floor exploration in The Binding of Isaac.
    Includes a live floor-graph BFS frontier compass, 16 dual-radius wall sensors, anti-wall-pinning
    penalties, anti-spawn-camping shaping, and combat-aware stagnation timeouts.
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

    def __init__(self, host: str = "0.0.0.0", port: int = 5555, max_steps: int = 3000, max_no_progress: int = 600):
        super().__init__()
        self.host = host
        self.port = port
        self.max_steps = max_steps
        self.max_no_progress = max_no_progress
        self.no_progress_steps = 0.0
        self.clear_room_steps = 0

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

        self.server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_sock.bind((self.host, self.port))
        self.server_sock.listen(1)
        self.conn = None
        self.stream = None
        self.has_initial_packet = False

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
            self.server_sock.close()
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
        """Record room connectivity using ONLY open doors so BFS never traps Isaac at a locked Shop."""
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

        if not self.has_initial_packet:
            # First handshake after Isaac connects: read initial state without forcing an extra restart
            state = self._read_state_packet()
            self.has_initial_packet = True
        else:
            self._send_command("RESET")
            # Read until Lua confirms the restarted run (tick resets back to <= 12)
            while True:
                state = self._read_state_packet()
                if state["tick"] <= 12 and state["hp"] > 0:
                    break
                self._send_command("0.0,0.0,0.0,0.0")

        self.step_count = 0
        self.no_progress_steps = 0.0
        self.clear_room_steps = 0
        self.prev_hp = state["hp"]
        self.prev_total_enemy_hp = sum(e[4] for e in state["enemies"])
        self.prev_room_idx = state["room_idx"]
        self.visited_rooms = {state["room_idx"]}
        self.room_neighbors = {}
        self.room_has_unvisited = {}
        self._update_floor_graph(state)

        self.prev_item_count = state["item_count"]
        self.prev_pickup_count = len(state["pickups"])
        self.prev_is_clear = state["is_clear"]

        nav_target = self._compute_nav_target(state)
        self.prev_target_dist = (
            math.hypot(nav_target[0] - state["pos"][0], nav_target[1] - state["pos"][1])
            if nav_target is not None
            else None
        )

        return self._build_obs(state), {"rooms_visited": len(self.visited_rooms)}

    def step(self, action):
        move_idx, shoot_idx = int(action[0]), int(action[1])
        mx, my = self.MOVE_MAP[move_idx]
        sx, sy = self.SHOOT_MAP[shoot_idx]

        self._send_command(f"{mx:.3f},{my:.3f},{sx:.3f},{sy:.3f}")
        state = self._read_state_packet()
        self.step_count += 1

        reward = -0.002  # Slight step cost to encourage decisive play
        made_progress = False

        # 1. Room transition & discovery reward
        curr_room = state["room_idx"]
        if curr_room != self.prev_room_idx:
            self.clear_room_steps = 0
            if curr_room not in self.visited_rooms:
                self.visited_rooms.add(curr_room)
                reward += self.ROOM_DISCOVERY_REWARD.get(state["room_type"], 1.0)
                made_progress = True
            self.prev_room_idx = curr_room
            self.prev_total_enemy_hp = sum(e[4] for e in state["enemies"])
            self.prev_target_dist = None

        self._update_floor_graph(state)

        # 2. Combat damage dealt & room clear bonus
        curr_enemy_hp = sum(e[4] for e in state["enemies"])
        if curr_enemy_hp < self.prev_total_enemy_hp:
            dmg_dealt = self.prev_total_enemy_hp - curr_enemy_hp
            reward += min(dmg_dealt * 0.06, 3.0)
            made_progress = True
        self.prev_total_enemy_hp = curr_enemy_hp

        if state["is_clear"] and not self.prev_is_clear:
            reward += 2.50
            made_progress = True
        self.prev_is_clear = state["is_clear"]

        # 3. Damage taken & death penalty
        if state["hp"] < self.prev_hp:
            hp_lost = self.prev_hp - state["hp"]
            reward -= hp_lost * 2.0
        elif state["hp"] > self.prev_hp:
            reward += (state["hp"] - self.prev_hp) * 0.75
        self.prev_hp = state["hp"]

        # 4. Collectible / Pickup acquisition
        if state["item_count"] > self.prev_item_count:
            reward += 2.0 * (state["item_count"] - self.prev_item_count)
            made_progress = True
        elif state["is_clear"] and len(state["pickups"]) < self.prev_pickup_count:
            reward += 0.50
            made_progress = True
        self.prev_item_count = state["item_count"]
        self.prev_pickup_count = len(state["pickups"])

        # 5. Anti-wall-pinning penalty during combat
        speed = math.hypot(state["vel"][0], state["vel"][1])
        wants_to_move = (abs(mx) + abs(my)) > 0.0
        if len(state["enemies"]) > 0 and state["collides_grid"] and wants_to_move and speed < 1.0:
            reward -= 0.012

        # 6. Anti-spawn-camping penalty & frontier navigation shaping when room is clear
        if state["is_clear"] and len(state["enemies"]) == 0:
            self.clear_room_steps += 1
            if self.clear_room_steps > 45:
                reward -= 0.015

            nav_target = self._compute_nav_target(state)
            if nav_target is not None:
                dist = math.hypot(nav_target[0] - state["pos"][0], nav_target[1] - state["pos"][1])
                if self.prev_target_dist is not None:
                    delta_dist = self.prev_target_dist - dist
                    reward += float(np.clip(delta_dist * 0.004, -0.04, 0.04))
                self.prev_target_dist = dist
            else:
                self.prev_target_dist = None
        else:
            self.clear_room_steps = 0
            self.prev_target_dist = None

        # 7. Combat-aware stagnation timeout (prevents mid-boss & backtracking truncation)
        if made_progress:
            self.no_progress_steps = 0.0
        elif len(state["enemies"]) > 0:
            is_boss = state["room_type"] in (5, 6)
            self.no_progress_steps += 0.20 if is_boss else 0.45
        else:
            self.no_progress_steps += 1.0

        terminated = state["hp"] <= 0
        if terminated:
            reward -= 4.0

        stagnated = self.no_progress_steps >= self.max_no_progress
        if stagnated and state["is_clear"]:
            reward -= 4.0  # Ensures camping Room 1 is never cheaper than fighting

        truncated = stagnated or (self.step_count >= self.max_steps)

        info = {"rooms_visited": len(self.visited_rooms)}
        return self._build_obs(state), float(reward), terminated, truncated, info

    def close(self):
        if self.stream:
            try:
                self.stream.close()
            except Exception:
                pass
        if self.conn:
            try:
                self.conn.close()
            except Exception:
                pass
        if self.server_sock:
            try:
                self.server_sock.close()
            except Exception:
                pass