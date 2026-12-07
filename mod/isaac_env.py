import socket
import math
from collections import deque
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class IsaacCombatEnv(gym.Env):
    """
    Custom Gymnasium environment focused on full-floor combat, projectile dodging,
    item acquisition/snowballing, and room exploration in The Binding of Isaac.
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

    ROOM_PRIORITY = {
        4: 0,   # Treasure Room
        5: 1,   # Boss Room
        12: 2,  # Library
        24: 2,  # Planetarium
        7: 2,   # Secret Room
        8: 2,   # Super Secret Room
        2: 3,   # Shop
        6: 3,   # Mini-Boss
        1: 4,   # Normal Room
    }

    ROOM_DISCOVERY_REWARD = {
        1: 3.75,    # Normal room
        4: 10.50,   # Treasure room
        12: 5.00,   # Library
        24: 6.50,   # Planetarium
        5: 8.00,    # Boss room
        6: 4.50,    # Mini-boss
        2: 3.00,    # Shop
        7: 4.50,    # Secret room
        8: 4.50,    # Super secret room
        14: 5.00,   # Devil room
        15: 5.50,   # Angel room
        13: -0.50,  # Sacrifice room
        10: -0.50,  # Curse room
    }

    MAX_ENEMIES = 5
    MAX_PROJECTILES = 5
    MAX_DOORS = 4
    MAX_PICKUPS = 3
    BASE_OBS_DIM = 114
    EXTRA_OBS_DIM = 12

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 5555,
        is_boss_env: bool = False,
        max_no_progress: int = 260,
        max_room1_steps: int = 220,
        max_episode_steps: int = 1500,
    ):
        super().__init__()
        self.host = host
        self.port = port
        self.is_boss_env = is_boss_env
        self.max_no_progress = max_no_progress
        self.max_room1_steps = max_room1_steps
        self.max_episode_steps = max_episode_steps

        self.no_progress_steps = 0.0
        self.room1_steps = 0
        self.camp_ticks = 0
        self.clear_room_steps = 0
        self.pickup_chase_steps = 0
        self.button_sweep_idx = 0
        self.dmg_since_progress_reset = 0.0
        self.boss_kills = 0
        self.floors_descended = 0
        self.treasure_found = False
        self.boss_found = False
        self.last_pos = None
        self.pos_history = deque(maxlen=25)
        self.stuck_ticks = 0
        self.boss_initial_hp = None

        self.room_dmg_reward_by_idx = {}
        self.room_visit_counts = {}
        self.best_target_dist_by_room = {}
        self.best_poop_dist_by_room = {}
        self.room_dmg_taken = 0.0
        self.room_history = deque(maxlen=6)
        self.committed_door_target = None

        self.action_space = spaces.MultiDiscrete([len(self.MOVE_MAP), len(self.SHOOT_MAP)])

        obs_dim = self.BASE_OBS_DIM + self.EXTRA_OBS_DIM  # 126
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
        self.prev_stage = 1
        self.visited_rooms = set()
        self.room_neighbors = {}
        self.room_frontier_priority = {}
        self.known_special_rooms = {}
        self.prev_item_count = 0
        self.prev_pickup_count = 0
        self.prev_is_clear = True
        self.prev_has_poop = False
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
                vals = item.split(",")
                ex, ey, evx, evy, ehp = map(float, vals[:5])
                has_los = (int(float(vals[5])) == 1) if len(vals) >= 6 else True
                enemies.append((ex, ey, evx, evy, ehp, has_los))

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

        any_los = True
        has_poop = False
        poop_pos = (0.0, 0.0)
        stage_num = 1
        has_trapdoor = False
        trapdoor_pos = (0.0, 0.0)

        if len(parts) > 21 and parts[21]:
            extra_parts = parts[21].split(",")
            if len(extra_parts) >= 4:
                any_los = int(float(extra_parts[0])) == 1
                has_poop = int(float(extra_parts[1])) == 1
                poop_pos = (float(extra_parts[2]), float(extra_parts[3]))
            if len(extra_parts) >= 8:
                stage_num = int(float(extra_parts[4]))
                has_trapdoor = int(float(extra_parts[5])) == 1
                trapdoor_pos = (float(extra_parts[6]), float(extra_parts[7]))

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
            "stage": stage_num,
            "item_count": item_count,
            "collides_grid": collides_grid,
            "wall_sensors": wall_sensors,
            "enemies": enemies,
            "projectiles": projectiles,
            "doors": doors,
            "pickups": pickups,
            "any_los": any_los,
            "has_poop": has_poop,
            "poop_pos": poop_pos,
            "has_trapdoor": has_trapdoor,
            "trapdoor_pos": trapdoor_pos,
        }

    def _reset_floor_graph(self, init_room_idx: int):
        self.visited_rooms = {init_room_idx}
        self.room_neighbors = {}
        self.room_frontier_priority = {}
        self.known_special_rooms = {}
        self.room_visit_counts = {init_room_idx: 1}
        self.room_history = deque([init_room_idx], maxlen=6)
        self.committed_door_target = None

    def _update_floor_graph(self, state: dict):
        r_idx = state["room_idx"]
        neighbors = self.room_neighbors.setdefault(r_idx, set())
        best_prio = None

        for _, _, is_open, target_type, target_idx in state["doors"]:
            if target_idx >= 0 and is_open == 1:
                neighbors.add(target_idx)
                if target_idx not in self.visited_rooms and target_type not in (10, 13):
                    prio = self.ROOM_PRIORITY.get(target_type, 4)
                    if best_prio is None or prio < best_prio:
                        best_prio = prio
                    if target_type in (4, 5):
                        self.known_special_rooms[target_idx] = target_type
                elif target_idx in self.known_special_rooms:
                    self.known_special_rooms.pop(target_idx, None)

        self.room_frontier_priority[r_idx] = best_prio

    def _bfs_frontier_step(self, start_room: int):
        local_prio = self.room_frontier_priority.get(start_room)
        best_candidate = (local_prio, 1, start_room) if local_prio is not None else None

        queue = deque([(start_room, None, 0)])
        seen = {start_room}
        while queue:
            curr, first_step, dist = queue.popleft()
            if curr != start_room:
                prio = self.room_frontier_priority.get(curr)
                if prio is not None:
                    cand = (prio, dist + 1, first_step)
                    if best_candidate is None or cand[:2] < best_candidate[:2]:
                        best_candidate = cand
            for nxt in self.room_neighbors.get(curr, ()):
                if nxt not in seen and nxt in self.visited_rooms:
                    seen.add(nxt)
                    queue.append((nxt, nxt if first_step is None else first_step, dist + 1))

        if best_candidate is None:
            return None, None, None
        return best_candidate[2], best_candidate[1], best_candidate[0]

    def _get_frontier_door(self, state: dict):
        px, py = state["pos"]
        open_doors = [d for d in state["doors"] if d[2] == 1 and d[4] >= 0]
        if not open_doors:
            self.committed_door_target = None
            return None

        unvisited = [d for d in open_doors if d[4] not in self.visited_rooms and d[3] not in (10, 13)]
        if unvisited:
            special = [d for d in unvisited if d[3] in (4, 5)]
            if special:
                best_spec = min(
                    special,
                    key=lambda d: (self.ROOM_PRIORITY.get(d[3], 4), math.hypot(d[0] - px, d[1] - py)),
                )
                self.committed_door_target = best_spec[4]
                return best_spec

            if self.committed_door_target is not None:
                for d in unvisited:
                    if d[4] == self.committed_door_target:
                        return d

            chosen = min(
                unvisited,
                key=lambda d: (self.ROOM_PRIORITY.get(d[3], 4), math.hypot(d[0] - px, d[1] - py)),
            )
            self.committed_door_target = chosen[4]
            return chosen

        first_step, _, _ = self._bfs_frontier_step(state["room_idx"])
        if first_step is not None:
            matching = [d for d in open_doors if d[4] == first_step]
            if matching:
                self.committed_door_target = matching[0][4]
                return matching[0]

        fallback = min(open_doors, key=lambda d: math.hypot(d[0] - px, d[1] - py))
        self.committed_door_target = fallback[4]
        return fallback

    def _encode_room_type(self, room_type: int) -> list:
        vec = [0.0] * 8
        bucket = self.ROOM_TYPE_BUCKETS.get(room_type, 7)
        vec[bucket] = 1.0
        return vec

    def _compute_nav_target(self, state: dict):
        px, py = state["pos"]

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
            return wp, "sweep"

        if state["pickups"]:
            collectibles = [p for p in state["pickups"] if p[2] == 100]
            if collectibles and self.pickup_chase_steps < 160:
                best_c = min(collectibles, key=lambda p: math.hypot(p[0] - px, p[1] - py))
                return (best_c[0], best_c[1]), "collectible"
            elif not collectibles and self.pickup_chase_steps < 60:
                best_p = min(state["pickups"], key=lambda p: math.hypot(p[0] - px, p[1] - py))
                return (best_p[0], best_p[1]), "pickup"

        if not self.is_boss_env and state["room_type"] == 5 and state["is_clear"] and state["has_trapdoor"]:
            return state["trapdoor_pos"], "trapdoor"

        frontier_door = self._get_frontier_door(state)
        if frontier_door is not None:
            return (frontier_door[0], frontier_door[1]), "door"
        return None, "none"

    def _projectile_dodge_shaping(self, px: float, py: float, vx: float, vy: float, projectiles: list) -> float:
        if not projectiles:
            return 0.0

        shaping = 0.0
        for bx, by, bvx, bvy in projectiles:
            rx, ry = px - bx, py - by
            dist = math.hypot(rx, ry)
            if dist >= 135.0:
                continue

            v2 = bvx * bvx + bvy * bvy
            if v2 < 0.25:
                if dist < 48.0:
                    shaping -= 0.03 * (1.0 - dist / 48.0)
                continue

            v = math.sqrt(v2)
            t_cpa = (rx * bvx + ry * bvy) / v2
            if t_cpa > 0.0:
                cpa_x = bx + bvx * t_cpa
                cpa_y = by + bvy * t_cpa
                miss_dist = math.hypot(px - cpa_x, py - cpa_y)

                if miss_dist < 34.0:
                    urgency = (1.0 - dist / 135.0) * (1.0 - miss_dist / 34.0)
                    shaping -= 0.11 * urgency

                perp_x, perp_y = -bvy / v, bvx / v
                side = 1.0 if (rx * perp_x + ry * perp_y) >= 0.0 else -1.0
                lat_evade = (vx * perp_x + vy * perp_y) * side
                if lat_evade > 1.1 and miss_dist < 62.0:
                    shaping += 0.035 * min(lat_evade / 5.0, 1.3)
            elif dist < 46.0:
                shaping -= 0.02 * (1.0 - dist / 46.0)

        return float(np.clip(shaping, -0.22, 0.08))

    def _build_obs(self, state: dict) -> np.ndarray:
        px, py = state["pos"]
        vx, vy = state["vel"]
        tl_x, tl_y, br_x, br_y = state["bounds"]

        room_w = max(br_x - tl_x, 1.0)
        room_h = max(br_y - tl_y, 1.0)
        cx, cy = (tl_x + br_x) * 0.5, (tl_y + br_y) * 0.5

        obs = [
            (px - cx) / (room_w * 0.5),
            (py - cy) / (room_h * 0.5),
            vx / 10.0,
            vy / 10.0,
            state["hp"] / state["max_hp"],
            1.0 if state["is_clear"] else 0.0,
        ]

        nav_target, _ = self._compute_nav_target(state)
        if nav_target is not None:
            obs.extend([(nav_target[0] - px) / room_w, (nav_target[1] - py) / room_h])
        else:
            obs.extend([0.0, 0.0])

        walls = state["wall_sensors"][:16]
        if len(walls) < 16:
            walls.extend([0.0] * (16 - len(walls)))
        obs.extend(walls)

        obs.extend(self._encode_room_type(state["room_type"]))

        sorted_enemies = sorted(
            state["enemies"],
            key=lambda e: (0 if e[5] else 1, math.hypot(e[0] - px, e[1] - py)),
        )[: self.MAX_ENEMIES]
        for ex, ey, evx, evy, ehp, _ in sorted_enemies:
            obs.extend([
                (ex - px) / room_w,
                (ey - py) / room_h,
                evx / 10.0,
                evy / 10.0,
                min(ehp / 100.0, 4.0),
            ])
        obs.extend([0.0] * (5 * (self.MAX_ENEMIES - len(sorted_enemies))))

        sorted_projs = sorted(
            state["projectiles"], key=lambda b: math.hypot(b[0] - px, b[1] - py)
        )[: self.MAX_PROJECTILES]
        for bx, by, bvx, bvy in sorted_projs:
            dx = (bx - px) / room_w
            dy = (by - py) / room_h
            obs.extend([dx, dy, bvx / 15.0, bvy / 15.0, math.hypot(dx, dy)])
        obs.extend([0.0] * (5 * (self.MAX_PROJECTILES - len(sorted_projs))))

        sorted_doors = sorted(
            state["doors"],
            key=lambda d: (
                1 if d[4] in self.visited_rooms else 0,
                self.ROOM_PRIORITY.get(d[3], 4),
                math.hypot(d[0] - px, d[1] - py),
            ),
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

        sorted_pickups = sorted(
            state["pickups"], key=lambda p: (0 if p[2] == 100 else 1, math.hypot(p[0] - px, p[1] - py))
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

        has_enemies = len(state["enemies"]) > 0
        any_los = 1.0 if (has_enemies and state["any_los"]) else 0.0
        blocked_los = 1.0 if (has_enemies and not state["any_los"]) else 0.0
        has_poop = 1.0 if state["has_poop"] else 0.0
        poop_dx = ((state["poop_pos"][0] - px) / room_w) if state["has_poop"] else 0.0
        poop_dy = ((state["poop_pos"][1] - py) / room_h) if state["has_poop"] else 0.0

        special_types = set(self.known_special_rooms.values())
        known_treasure = 1.0 if 4 in special_types else 0.0
        known_boss = 1.0 if 5 in special_types else 0.0
        has_trapdoor = 1.0 if state["has_trapdoor"] else 0.0
        trap_dx = ((state["trapdoor_pos"][0] - px) / room_w) if state["has_trapdoor"] else 0.0
        trap_dy = ((state["trapdoor_pos"][1] - py) / room_h) if state["has_trapdoor"] else 0.0

        _, hops, _ = self._bfs_frontier_step(state["room_idx"])
        has_frontier = 1.0 if (hops is not None or state["has_trapdoor"]) else 0.0

        obs.extend([
            any_los,
            blocked_los,
            has_poop,
            poop_dx,
            poop_dy,
            known_treasure,
            known_boss,
            has_trapdoor,
            trap_dx,
            trap_dy,
            has_frontier,
            min(state["stage"] / 6.0, 1.0),
        ])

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
                        if state["tick"] <= 16 and state["hp"] > 0:
                            break
                        self._send_command("0.0,0.0,0.0,0.0")
                break
            except (ConnectionError, OSError) as e:
                print(f"[IsaacEnv:{self.port}] Connection lost during reset ({e}); waiting for reconnect...")
                self._drop_client()

        self.step_count = 0
        self.no_progress_steps = 0.0
        self.room1_steps = 0
        self.camp_ticks = 0
        self.clear_room_steps = 0
        self.pickup_chase_steps = 0
        self.button_sweep_idx = 0
        self.dmg_since_progress_reset = 0.0
        self.boss_kills = 0
        self.floors_descended = 0
        self.treasure_found = state["room_type"] == 4
        self.boss_found = state["room_type"] == 5
        self.last_pos = state["pos"]
        self.pos_history = deque([state["pos"]], maxlen=25)
        self.stuck_ticks = 0

        self.room_dmg_reward_by_idx = {}
        self.best_target_dist_by_room = {}
        self.best_poop_dist_by_room = {}
        self.room_dmg_taken = 0.0

        self.prev_hp = state["hp"]
        self.prev_total_enemy_hp = sum(e[4] for e in state["enemies"])
        self.prev_enemy_count = len(state["enemies"])
        self.prev_room_idx = state["room_idx"]
        self.prev_stage = state["stage"]
        self._reset_floor_graph(state["room_idx"])
        self._update_floor_graph(state)

        self.boss_initial_hp = (
            self.prev_total_enemy_hp
            if (state["room_type"] in (5, 6) and self.prev_total_enemy_hp > 0)
            else None
        )

        self.prev_item_count = state["item_count"]
        self.prev_pickup_count = len(state["pickups"])
        self.prev_is_clear = state["is_clear"]
        self.prev_has_poop = state["has_poop"]
        self.sweep_target_dist = None

        nav_target, _ = self._compute_nav_target(state)
        if nav_target is not None:
            self.best_target_dist_by_room[state["room_idx"]] = math.hypot(
                nav_target[0] - state["pos"][0], nav_target[1] - state["pos"][1]
            )

        return self._build_obs(state), {
            "rooms_visited": len(self.visited_rooms),
            "boss_killed": False,
            "boss_kills": 0,
            "floors_descended": 0,
            "treasure_found": self.treasure_found,
            "boss_found": self.boss_found,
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

        reward = -0.004
        made_progress = False
        is_boss_room = state["room_type"] in (5, 6)
        item_power_mult = 1.0 + 0.12 * min(max(state["item_count"], 0), 8)

        px, py = state["pos"]
        vx, vy = state["vel"]
        speed = math.hypot(vx, vy)
        tl_x, tl_y, br_x, br_y = state["bounds"]
        cx, cy = (tl_x + br_x) * 0.5, (tl_y + br_y) * 0.5
        half_w = max((br_x - tl_x) * 0.5, 1.0)
        half_h = max((br_y - tl_y) * 0.5, 1.0)

        # Physical stuck & camping window detector
        self.pos_history.append((px, py))
        if self.last_pos is not None and (abs(mx) + abs(my)) > 0.0:
            if math.hypot(px - self.last_pos[0], py - self.last_pos[1]) < 1.5:
                self.stuck_ticks += 1
            else:
                self.stuck_ticks = 0
        else:
            self.stuck_ticks = 0
        self.last_pos = (px, py)

        if self.stuck_ticks > 10:
            reward -= 0.065
            self.no_progress_steps += 2.5

        if len(self.pos_history) >= 20:
            oldest_x, oldest_y = self.pos_history[0]
            net_disp = math.hypot(px - oldest_x, py - oldest_y)
            if net_disp < 28.0:
                self.camp_ticks += 1
                reward -= min(0.085, 0.015 + 0.003 * self.camp_ticks)
            else:
                self.camp_ticks = max(0, self.camp_ticks - 2)

        # 0. Hatch / Floor descent detection
        if not self.is_boss_env and state["stage"] > self.prev_stage:
            self.prev_stage = state["stage"]
            self.floors_descended += 1
            self.room1_steps = 0
            self.camp_ticks = 0
            reward += 24.0
            made_progress = True
            self.room_dmg_reward_by_idx = {}
            self.best_target_dist_by_room = {}
            self.best_poop_dist_by_room = {}
            self._reset_floor_graph(state["room_idx"])
        else:
            self.prev_stage = state["stage"]

        # 1. Room transition, discovery reward & anti-ping-pong backtracking
        curr_room = state["room_idx"]
        if curr_room != self.prev_room_idx:
            _, prev_hops, prev_prio = self._bfs_frontier_step(self.prev_room_idx)
            self.clear_room_steps = 0
            self.pickup_chase_steps = 0
            self.button_sweep_idx = 0
            self.sweep_target_dist = None
            self.committed_door_target = None
            self.camp_ticks = 0
            self.best_target_dist_by_room.pop(curr_room, None)
            self.room_dmg_taken = 0.0
            self.dmg_since_progress_reset = 0.0
            self.stuck_ticks = 0
            self.room_visit_counts[curr_room] = self.room_visit_counts.get(curr_room, 0) + 1
            self.room_history.append(curr_room)
            self.known_special_rooms.pop(curr_room, None)

            if curr_room not in self.visited_rooms:
                self.visited_rooms.add(curr_room)
                reward += self.ROOM_DISCOVERY_REWARD.get(state["room_type"], 3.75)
                if state["room_type"] == 4:
                    self.treasure_found = True
                elif state["room_type"] == 5:
                    self.boss_found = True
                made_progress = True
            else:
                _, curr_hops, curr_prio = self._bfs_frontier_step(curr_room)
                is_ping_pong = (
                    len(self.room_history) >= 3
                    and self.room_history[-1] == self.room_history[-3]
                )
                productive_backtrack = (
                    not is_ping_pong
                    and prev_hops is not None
                    and curr_hops is not None
                    and (
                        curr_hops < prev_hops
                        or (curr_prio is not None and prev_prio is not None and curr_prio < prev_prio)
                    )
                )
                if productive_backtrack:
                    reward += 0.35
                elif is_ping_pong or self.room_visit_counts[curr_room] > 2:
                    reward -= 2.50
                    self.no_progress_steps += 45.0

            self.prev_room_idx = curr_room
            self.prev_total_enemy_hp = sum(e[4] for e in state["enemies"])
            self.prev_enemy_count = len(state["enemies"])
            self.prev_has_poop = state["has_poop"]
            self.boss_initial_hp = (
                self.prev_total_enemy_hp
                if (is_boss_room and self.prev_total_enemy_hp > 0)
                else None
            )

            if not state["is_clear"] and len(state["enemies"]) > 0:
                for _ in range(2):
                    try:
                        self._send_command("0.0,0.0,0.0,0.0")
                        state = self._read_state_packet()
                    except (ConnectionError, OSError):
                        break
                px, py = state["pos"]
                self.last_pos = (px, py)
                if is_boss_room and self.boss_initial_hp is None:
                    init_hp = sum(e[4] for e in state["enemies"])
                    if init_hp > 0:
                        self.boss_initial_hp = init_hp

        self._update_floor_graph(state)

        if len(self.visited_rooms) == 1 and not self.is_boss_env:
            self.room1_steps += 1
            if self.room1_steps > 95:
                reward -= min(0.09, 0.015 + 0.0009 * (self.room1_steps - 95))
        else:
            self.room1_steps = 0

        # 2. Combat damage, item-scaled offense & kill bonus
        curr_enemy_hp = sum(e[4] for e in state["enemies"])
        curr_enemy_count = len(state["enemies"])
        has_enemies = curr_enemy_count > 0
        if is_boss_room and curr_enemy_hp > 0 and self.boss_initial_hp is None:
            self.boss_initial_hp = curr_enemy_hp

        max_room_dmg_reward = 65.0 if is_boss_room else 13.0
        earned_in_room = self.room_dmg_reward_by_idx.get(curr_room, 0.0)

        if curr_enemy_hp < self.prev_total_enemy_hp:
            dmg_dealt = self.prev_total_enemy_hp - curr_enemy_hp
            self.dmg_since_progress_reset += dmg_dealt

            finisher_mult = 1.0
            if is_boss_room and self.boss_initial_hp is not None and self.boss_initial_hp > 0:
                if (curr_enemy_hp / self.boss_initial_hp) <= 0.25:
                    finisher_mult = 1.4

            raw_dmg_rew = min(
                dmg_dealt * 0.17 * finisher_mult * item_power_mult,
                4.5 if finisher_mult > 1.0 else 4.0,
            )
            allowed_rew = max(0.0, max_room_dmg_reward - earned_in_room)
            actual_dmg_rew = min(raw_dmg_rew, allowed_rew)
            if actual_dmg_rew > 0.0:
                reward += actual_dmg_rew
                self.room_dmg_reward_by_idx[curr_room] = earned_in_room + actual_dmg_rew

            if self.dmg_since_progress_reset >= 9.0:
                made_progress = True
                self.dmg_since_progress_reset = 0.0

        if curr_enemy_count < self.prev_enemy_count and earned_in_room < max_room_dmg_reward:
            kills = self.prev_enemy_count - curr_enemy_count
            kill_bonus = (12.0 if is_boss_room else 1.85 * item_power_mult) * kills
            reward += kill_bonus
            self.room_dmg_reward_by_idx[curr_room] = min(
                max_room_dmg_reward, self.room_dmg_reward_by_idx.get(curr_room, 0.0) + kill_bonus
            )
            made_progress = True

        if self.prev_has_poop and not state["has_poop"] and has_enemies:
            reward += 1.50
            made_progress = True
        self.prev_has_poop = state["has_poop"]

        self.prev_total_enemy_hp = curr_enemy_hp
        self.prev_enemy_count = curr_enemy_count

        # 3. Damage avoidance penalty & healing bonus
        if state["hp"] < self.prev_hp:
            hp_lost = self.prev_hp - state["hp"]
            self.room_dmg_taken += hp_lost
            reward -= hp_lost * 2.50
        elif state["hp"] > self.prev_hp:
            reward += (state["hp"] - self.prev_hp) * 1.35
        self.prev_hp = state["hp"]

        # 4. Room clear + Flawless clear bonus + Boss Kill tracking
        boss_killed_now = False
        if state["is_clear"] and not self.prev_is_clear:
            clear_bonus = 24.0 if is_boss_room else 4.5 * item_power_mult
            flawless_bonus = 3.5 if self.room_dmg_taken == 0 else 0.0
            reward += clear_bonus + flawless_bonus
            made_progress = True
            if state["room_type"] == 5:
                self.boss_kills += 1
                boss_killed_now = True
                self.boss_initial_hp = None
        self.prev_is_clear = state["is_clear"]

        # 5. Collectible / Treasure item & pickup acquisition
        if state["item_count"] > self.prev_item_count:
            item_rew = 8.5 if state["room_type"] == 4 else 6.5
            reward += item_rew * (state["item_count"] - self.prev_item_count)
            self.pickup_chase_steps = 0
            self.best_target_dist_by_room.pop(curr_room, None)
            made_progress = True
        elif state["is_clear"] and len(state["pickups"]) < self.prev_pickup_count:
            reward += 1.25
            self.pickup_chase_steps = 0
            self.best_target_dist_by_room.pop(curr_room, None)
            made_progress = True
        self.prev_item_count = state["item_count"]
        self.prev_pickup_count = len(state["pickups"])

        # 6. Trajectory dodging, anti-corner-camping & LoS-aware combat
        is_shooting = (abs(sx) + abs(sy)) > 0.0
        reward += self._projectile_dodge_shaping(px, py, vx, vy, state["projectiles"])

        if has_enemies:
            norm_x = abs(px - cx) / half_w
            norm_y = abs(py - cy) / half_h
            max_norm = max(norm_x, norm_y)
            if norm_x > 0.66 and norm_y > 0.66:
                reward -= 0.18 if is_boss_room else 0.12
            elif max_norm > 0.78:
                reward -= 0.08 if is_boss_room else 0.05

            inner_walls = state["wall_sensors"][0:16:2]
            inner_wall_hits = sum(1 for w in inner_walls if w > 0.5)
            if inner_wall_hits >= 2:
                reward -= 0.025 * (inner_wall_hits - 1)
            if speed < 1.2:
                reward -= 0.025

            vis_enemies = [e for e in state["enemies"] if e[5]]
            target_pool = vis_enemies if vis_enemies else state["enemies"]
            nearest_e = min(target_pool, key=lambda e: math.hypot(e[0] - px, e[1] - py))
            edx, edy = nearest_e[0] - px, nearest_e[1] - py
            edist = math.hypot(edx, edy)
            ux, uy = edx / max(edist, 1e-5), edy / max(edist, 1e-5)

            if nearest_e[5]:
                if edist < 72.0:
                    reward -= 0.045 * (1.0 - edist / 72.0)
                elif edist > 290.0 and (vx * ux + vy * uy) > 1.0:
                    reward += 0.015
                elif is_shooting and speed >= 1.2 and 85.0 <= edist <= 290.0:
                    aim_align = (sx * ux) + (sy * uy)
                    if aim_align > 0.6:
                        tangential_speed = abs((vx * -uy) + (vy * ux))
                        strafe_bonus = 0.012 if tangential_speed > 1.2 else 0.0
                        reward += 0.010 + strafe_bonus
            else:
                if is_shooting and not state["has_poop"]:
                    reward -= 0.012
                if state["has_poop"]:
                    pdx, pdy = state["poop_pos"][0] - px, state["poop_pos"][1] - py
                    pdist = math.hypot(pdx, pdy)
                    best_pdist = self.best_poop_dist_by_room.get(curr_room)
                    if best_pdist is None or pdist < best_pdist:
                        if best_pdist is not None:
                            reward += float(np.clip((best_pdist - pdist) * 0.014, 0.0, 0.05))
                        self.best_poop_dist_by_room[curr_room] = pdist
                    if is_shooting and pdist < 220.0:
                        p_align = (sx * (pdx / max(pdist, 1e-5))) + (sy * (pdy / max(pdist, 1e-5)))
                        if p_align > 0.6:
                            reward += 0.010
        else:
            if is_shooting:
                reward -= 0.005

        # 7. Floor-persistent priority frontier, Treasure/Boss item & Hatch navigation
        if not state["is_clear"] and not has_enemies:
            nav_target, _ = self._compute_nav_target(state)
            if nav_target is not None:
                dist = math.hypot(nav_target[0] - px, nav_target[1] - py)
                if self.sweep_target_dist is not None and dist < self.sweep_target_dist:
                    reward += float(np.clip((self.sweep_target_dist - dist) * 0.008, 0.0, 0.035))
                self.sweep_target_dist = dist
        elif state["is_clear"] and not has_enemies:
            self.clear_room_steps += 1
            if state["pickups"]:
                self.pickup_chase_steps += 1
            else:
                self.pickup_chase_steps = 0

            nav_target, nav_kind = self._compute_nav_target(state)
            chasing_item = (nav_kind == "collectible")

            if not chasing_item and self.clear_room_steps > 18:
                linger_pen = min(0.095, 0.025 + 0.0012 * (self.clear_room_steps - 18))
                reward -= linger_pen

            if nav_target is not None:
                tdx, tdy = nav_target[0] - px, nav_target[1] - py
                dist = math.hypot(tdx, tdy)
                tux, tuy = tdx / max(dist, 1e-5), tdy / max(dist, 1e-5)

                toward_vel = vx * tux + vy * tuy
                if toward_vel > 1.0:
                    reward += 0.022 * min(toward_vel / 5.0, 1.2)

                best_dist = self.best_target_dist_by_room.get(curr_room)
                if best_dist is None:
                    self.best_target_dist_by_room[curr_room] = dist
                elif dist < best_dist:
                    reward += float(np.clip((best_dist - dist) * 0.016, 0.0, 0.07))
                    self.best_target_dist_by_room[curr_room] = dist
        else:
            self.clear_room_steps = 0

        # 8. Reset on death, stagnation, Room-1 camp cap, or episode step cap
        if made_progress:
            self.no_progress_steps = 0.0
        elif has_enemies:
            self.no_progress_steps += 0.85 if is_boss_room else 0.80
        else:
            self.no_progress_steps += 1.0

        terminated = state["hp"] <= 0
        if terminated:
            reward -= 4.5

        room1_camp_out = (not self.is_boss_env) and (self.room1_steps >= self.max_room1_steps)
        stagnated = (
            (self.no_progress_steps >= self.max_no_progress)
            or room1_camp_out
            or (self.step_count >= self.max_episode_steps)
        )
        if stagnated:
            reward -= 5.0

        truncated = stagnated

        info = {
            "rooms_visited": len(self.visited_rooms),
            "boss_killed": boss_killed_now,
            "boss_kills": self.boss_kills,
            "floors_descended": self.floors_descended,
            "treasure_found": self.treasure_found,
            "boss_found": self.boss_found,
        }
        return self._build_obs(state), float(np.clip(reward, -10.0, 10.0)), terminated, truncated, info

    def close(self):
        self._drop_client()
        if self.server_sock:
            try:
                self.server_sock.close()
            except Exception:
                pass