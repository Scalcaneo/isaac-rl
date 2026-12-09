"""Gymnasium environment for the lockstep Repentance bridge."""

from collections import deque
import math
import re
import socket
from typing import NamedTuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np


PROTOCOL = "ISAAC5"
SEED_PATTERN = re.compile(r"[A-Z0-9]{4} [A-Z0-9]{4}")
DAMAGE_SOURCES = ("contact", "projectile", "fire", "spikes", "other")
TREASURE, BOSS = 4, 5
HEART, KEY, COLLECTIBLE = 10, 30, 100
BREAKABLE, HAZARD, BOTH, PLATE, EXIT = range(1, 6)


class Door(NamedTuple):
    x: float
    y: float
    open: bool
    room_type: int
    room: int
    locked: bool


class Target(NamedTuple):
    kind: str
    identity: object
    x: float
    y: float


def decode_packet(line):
    if not line:
        raise ConnectionError("Isaac closed the connection")
    parts = line.rstrip("\r\n").split("|")
    if parts[0] != PROTOCOL or len(parts) != 12:
        raise ValueError(f"Expected {PROTOCOL}. Install the matching mod/main.lua in Isaac.")

    def rows(index):
        return [tuple(map(float, row.split(","))) for row in parts[index].split(";") if row]

    run, tick, seed, arena, repeat, outcome, floor, stage, stage_type, room, room_type, clear = parts[1].split(",")
    x, y, vx, vy, hp, max_hp, size, keys, golden_key, flying, damage, delay, shot_speed, tear_range = map(
        float, parts[2].split(",")
    )
    return {
        "run": int(run), "tick": int(tick), "seed": seed, "arena": arena == "1",
        "repeat": int(repeat), "outcome": int(outcome), "floor": int(floor),
        "stage": int(stage), "stage_type": int(stage_type), "room": int(room),
        "room_type": int(room_type), "clear": clear == "1", "boss_id": int(parts[11]),
        "pos": (x, y), "vel": (vx, vy), "hp": hp, "max_hp": max_hp, "size": size,
        "keys": int(keys), "golden_key": bool(golden_key), "flying": bool(flying),
        "weapon": (damage / 10, delay / 20, shot_speed / 2, tear_range / 400),
        "bounds": tuple(map(float, parts[3].split(","))),
        "walls": list(map(float, parts[4].split(","))),
        "enemies": rows(5), "projectiles": rows(6),
        "doors": [Door(x, y, bool(open_), int(kind), int(room), bool(locked))
                  for x, y, open_, kind, room, locked in rows(7)],
        "pickups": rows(8), "objects": rows(9),
        "events": tuple(map(float, parts[10].split(","))),
    }


class IsaacCombatEnv(gym.Env):
    metadata = {"render_modes": ["human"]}
    MOVE_MAP = [(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0),
                (-0.707, -0.707), (0.707, -0.707), (-0.707, 0.707), (0.707, 0.707)]
    SHOOT_MAP = MOVE_MAP[:5]
    ROOM_BUCKETS = {1: 0, 4: 1, 12: 1, 24: 1, 5: 2, 6: 2, 2: 3, 9: 3,
                    20: 3, 21: 3, 7: 4, 8: 4, 14: 5, 15: 5, 13: 6}
    ROOM_PRIORITY = {TREASURE: 0, BOSS: 2, 1: 3, 12: 4, 24: 4}
    TARGET_KINDS = ("door", "exit", "item", "key", "heart", "plate", "breakable")
    CLEAR_ROOM_GRACE_TICKS = 180
    V2_OBS_DIM = 114
    # Preserve the v2 columns and append combat, inventory and target features.
    OBS_DIM = V2_OBS_DIM + 5 * 3 + 5 + 3 * 5 + 11 + len(TARGET_KINDS)

    def __init__(self, host="127.0.0.1", port=5555, is_boss_env=False,
                 stall_ticks=0, max_run_ticks=0, frame_repeat=None):
        super().__init__()
        self.host, self.port, self.is_boss_env = host, port, is_boss_env
        self.stall_ticks = stall_ticks
        self.max_run_ticks = max_run_ticks or (2700 if is_boss_env else 0)
        self.frame_repeat = frame_repeat
        self.action_space = spaces.MultiDiscrete([len(self.MOVE_MAP), len(self.SHOOT_MAP)])
        self.observation_space = spaces.Box(-10, 10, (self.OBS_DIM,), dtype=np.float32)
        self.listener = self.conn = self.stream = None
        self.reason = "reset"

    def listen(self):
        if self.listener is not None:
            return
        listener = socket.socket()
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((self.host, self.port))
            listener.listen(1)
            listener.settimeout(300)
        except OSError as exc:
            listener.close()
            raise OSError(f"Cannot listen on {self.host}:{self.port}: {exc}") from exc
        self.listener = listener

    def _connect(self):
        self.listen()
        print(f"[IsaacEnv:{self.port}] Waiting for Isaac", flush=True)
        self.conn, _ = self.listener.accept()
        self.conn.settimeout(60)
        self.conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.stream = self.conn.makefile("r", encoding="ascii")
        return self._read_packet()

    def _drop_client(self):
        for resource in (self.stream, self.conn):
            if resource is not None:
                resource.close()
        self.stream = self.conn = None

    def _send(self, command):
        self.conn.sendall((command + "\n").encode("ascii"))

    def _read_packet(self):
        packet = decode_packet(self.stream.readline())
        if packet["arena"] != self.is_boss_env:
            raise ValueError(f"Port {self.port} has the wrong Isaac role. Check ISAAC_RL_BOSS.")
        if self.frame_repeat is not None and packet["repeat"] != self.frame_repeat:
            raise ValueError(f"Port {self.port} uses frame repeat {packet['repeat']}, expected {self.frame_repeat}")
        return packet

    def _usable(self, door, has_key):
        return door.room >= 0 and door.room_type in self.ROOM_PRIORITY and (
            door.open or (door.locked and door.room_type == TREASURE and has_key)
        )

    def _route(self, state):
        room = state["room"]
        has_key = state["keys"] > 0 or state["golden_key"]
        need_key = not has_key and any(
            door.locked and door.room_type == TREASURE and door.room not in self.floor_visited
            for doors in self.graph.values() for door in doors
        )
        queue, seen = deque([(room, None, 0)]), {room}
        goals = []
        while queue:
            node, first, depth = queue.popleft()
            if node in self.exits and not self.is_boss_env:
                goal = first or Target("exit", node, *self.exits[node])
                goals.append((1, depth, goal))
            for door in self.graph.get(node, ()):
                if not self._usable(door, has_key):
                    continue
                goal = first or Target("door", door.room, door.x, door.y)
                if door.room not in self.floor_visited:
                    priority = 5 if need_key and door.room_type == BOSS else self.ROOM_PRIORITY[door.room_type]
                    goals.append((priority, depth + 1, goal))
                elif door.room not in seen:
                    seen.add(door.room)
                    queue.append((door.room, goal, depth + 1))
        if not goals:
            return None
        # Favor direct progress on ties and keep the chosen door stable as Isaac moves.
        return min(goals, key=lambda goal: (goal[0], goal[1], goal[2].identity))[2]

    def _target(self, state):
        pos = state["pos"]
        if not state["clear"]:
            if not any(e[5] and e[7] for e in state["enemies"]):
                objects = [o for o in state["objects"] if o[3] in (PLATE, BREAKABLE, BOTH)]
                if objects:
                    x, y, _, kind = min(objects, key=lambda o: (o[3] != PLATE, math.dist(pos, o[:2])))
                    return Target("plate" if kind == PLATE else "breakable", (x, y), x, y)
            return None

        def priority(pickup):
            variant = pickup[2]
            if variant == COLLECTIBLE and state["room"] not in self.item_rooms:
                return 0
            if variant == HEART:
                return 1
            if variant == KEY and not state["golden_key"] and state["keys"] < 2:
                return 2
            return None

        useful = [(priority(p), p) for p in state["pickups"] if p[4] not in self.skipped_pickups]
        useful = [(rank, p) for rank, p in useful if rank is not None]
        if useful:
            rank, (x, y, _, _, identity) = min(useful, key=lambda entry: (entry[0], math.dist(pos, entry[1][:2])))
            return Target(("item", "heart", "key")[rank], identity, x, y)
        return self._route(state)

    def _observe(self, state, target):
        px, py = state["pos"]
        vx, vy = state["vel"]
        x0, y0, x1, y1 = state["bounds"]
        width, height = max(1, x1 - x0), max(1, y1 - y0)

        def relative(x, y):
            return (x - px) / width, (y - py) / height

        def distance(row):
            return math.dist(state["pos"], row[:2])

        def slots(rows, count, size):
            for row in rows:
                obs.extend(row)
            obs.extend([0.0] * ((count - len(rows)) * size))

        # The first 114 columns use the v2 scales and slot order.
        obs = [(px - (x0 + x1) / 2) * 2 / width, (py - (y0 + y1) / 2) * 2 / height,
               vx / 10, vy / 10, state["hp"] / state["max_hp"], float(state["clear"])]
        obs.extend(relative(target.x, target.y) if target else (0, 0))
        obs.extend(state["walls"])
        bucket = self.ROOM_BUCKETS.get(state["room_type"], 7)
        obs.extend(float(i == bucket) for i in range(8))

        enemies = sorted(state["enemies"], key=distance)[:5]
        projectiles = sorted(state["projectiles"], key=distance)[:5]
        doors = sorted(state["doors"], key=lambda d: (d.room in self.floor_visited, distance(d)))[:4]
        pickups = sorted(state["pickups"], key=distance)[:3]
        slots([(*relative(x, y), ex / 10, ey / 10, min(max(hp, 0) / 50, 2))
               for x, y, ex, ey, hp, _, _, _ in enemies], 5, 5)
        slots([(*relative(x, y), bx / 15, by / 15, math.hypot(*relative(x, y)))
               for x, y, bx, by, _ in projectiles], 5, 5)
        slots([(*relative(d.x, d.y), d.open, self.ROOM_BUCKETS.get(d.room_type, 7) / 7,
                d.room not in self.floor_visited) for d in doors], 4, 5)
        slots([(*relative(x, y), variant == COLLECTIBLE, min(variant / 100, 2))
               for x, y, variant, _, _ in pickups], 3, 4)

        # Extra geometry distinguishes contact threats, invulnerable targets and
        # scenery that needs a shot from scenery that needs a dodge.
        slots([(size / 40, los, vulnerable) for _, _, _, _, _, los, size, vulnerable in enemies], 5, 3)
        slots([(size / 20,) for _, _, _, _, size in projectiles], 5, 1)
        objects = sorted((o for o in state["objects"] if o[3] != EXIT), key=distance)[:3]
        slots([(*relative(x, y), radius / 40, kind in (HAZARD, BOTH), kind in (BREAKABLE, BOTH))
               for x, y, radius, kind in objects], 3, 5)
        obs.extend([state["size"] / 40, min(state["keys"], 6) / 6, state["golden_key"],
                    state["flying"], min(state["stage"], 13) / 13, state["arena"],
                    *state["weapon"], max(0, state["hp"]) / 12])
        obs.extend(float(target is not None and target.kind == kind) for kind in self.TARGET_KINDS)
        return np.clip(np.asarray(obs, dtype=np.float32), -10, 10)

    def _new_floor(self):
        self.graph, self.exits = {}, {}
        self.floor_visited, self.item_rooms = set(), set()
        self.damage_credit = {}

    def _update_room(self, state):
        room = state["room"]
        self.floor_visited.add(room)
        if state["clear"]:
            self.graph[room] = state["doors"]
            exits = [o for o in state["objects"] if o[3] == EXIT]
            if exits:
                self.exits[room] = exits[0][:2]

    def _info(self):
        return {
            "seed": self.state["seed"], "rooms": self.rooms, "steps": self.steps,
            "boss_id": self.first_boss_id, "boss_entries": self.boss_entries, "boss_kills": self.boss_kills,
            "first_boss_entered": bool(self.first_floor_entries),
            "first_boss_killed": self.first_floor_killed, "descents": self.descents,
            "items": self.items, "treasure_items": self.treasure_items, "keys_picked_up": self.keys_picked_up,
            "reason": self.reason, "valid": self.reason != "bridge",
            **dict(zip(DAMAGE_SOURCES, self.damage)),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        game_seed = (options or {}).get("game_seed")
        if game_seed is not None and not SEED_PATTERN.fullmatch(game_seed):
            raise ValueError("Isaac seed must look like ABCD EFGH")

        for attempt in range(3):
            try:
                previous = self._connect() if self.conn is None else self.state
                self._send("RESET" if game_seed is None else f"RESET {game_seed}")
                state = self._read_packet()
                if state["run"] == previous["run"] or state["outcome"] != 0:
                    raise ValueError("Isaac did not start a new run after RESET")
                if game_seed is not None and state["seed"] != game_seed:
                    raise ValueError(f"Requested seed {game_seed}, Isaac started {state['seed']}")
                if self.is_boss_env and (state["room_type"] != BOSS or state["clear"]):
                    raise ValueError("Arena reset did not start an uncleared first-floor boss room")
                break
            except OSError:
                had_client = self.conn is not None
                self._drop_client()
                if not had_client or attempt == 2:
                    raise

        self._new_floor()
        self.state = state
        self._update_room(state)
        self.reason, self.steps, self.rooms = "running", 0, 1
        self.boss_entries = self.first_floor_entries = int(state["room_type"] == BOSS)
        self.first_boss_id = state["boss_id"] if self.boss_entries else 0
        self.first_floor_killed = False
        self.boss_kills = self.descents = self.items = self.treasure_items = self.keys_picked_up = 0
        self.damage = np.zeros(len(DAMAGE_SOURCES))
        self.start_tick = self.progress_tick = self.target_tick = state["tick"]
        self.skipped_pickups = set()
        self.target = self._target(state)
        self.observation = self._observe(state, self.target)
        return self.observation, self._info()

    def step(self, action):
        old, old_target = self.state, self.target
        keys = (*self.MOVE_MAP[int(action[0])], *self.SHOOT_MAP[int(action[1])])
        try:
            self._send(",".join(map(str, keys)))
            state = self._read_packet()
            if state["run"] != old["run"] or state["tick"] < old["tick"]:
                raise ConnectionError("Isaac run changed during an action")
        except OSError as exc:
            print(f"[IsaacEnv:{self.port}] Lost transition: {exc}", flush=True)
            self._drop_client()
            self.reason = "bridge"
            return self.observation, 0.0, False, True, self._info()

        self.state = state
        self.steps += 1
        ticks = state["tick"] - old["tick"]
        advance = max(0, state["floor"] - old["floor"])
        new_room = advance > 0 or state["room"] != old["room"]
        if advance:
            self.descents += advance
            self._new_floor()
        first_visit = state["room"] not in self.floor_visited
        if first_visit:
            self.rooms += 1
            if state["room_type"] == BOSS:
                self.boss_entries += 1
                if self.descents == 0:
                    self.first_floor_entries += 1
                    if not self.first_boss_id:
                        self.first_boss_id = state["boss_id"]
        self._update_room(state)

        dealt, *lost, clears, bosses, items, treasure, picked_keys = state["events"]
        self.damage += lost
        self.boss_kills += int(bosses)
        if bosses and self.descents == advance:
            self.first_floor_killed = True
        self.items += int(items)
        self.treasure_items += int(treasure)
        self.keys_picked_up += int(picked_keys)
        # The modest damage budget limits the value of farming summons or
        # attacking at the expense of taking a hit. Progress rewards dominate.
        credit = self.damage_credit.get(old["room"], 0.0) if not advance else 0.0
        allowed = 3.0 if old["room_type"] == BOSS else 1.5
        damage_reward = min(dealt * 0.012, max(0.0, allowed - credit))
        if not advance:
            self.damage_credit[old["room"]] = credit + damage_reward
        reward = damage_reward - 1.5 * sum(lost) - 0.001 * ticks
        reward += 0.75 * max(0, clears - bosses) + 5 * bosses + 8 * advance
        if first_visit and not advance:
            reward += 0.75
        if items and state["room"] not in self.item_rooms:
            reward += 1.0
            self.item_rooms.add(state["room"])
        reward += 0.2 * picked_keys

        if new_room:
            self.skipped_pickups.clear()
        if old_target and not new_room and state["tick"] - self.target_tick >= 240:
            if old_target.kind in ("item", "heart", "key"):
                self.skipped_pickups.add(old_target.identity)
        self.target = self._target(state)
        solved_obstacle = old_target and old_target.kind in ("plate", "breakable") and not new_room and not any(
            obj[:2] == old_target.identity and obj[3] in (PLATE, BREAKABLE, BOTH) for obj in state["objects"]
        )
        if solved_obstacle:
            reward += 0.2
        if self.target != old_target or new_room:
            self.target_tick = state["tick"]
        elif self.target and state["clear"]:
            point = self.target.x, self.target.y
            reward += 0.002 * (math.dist(old["pos"], point) - math.dist(state["pos"], point))

        if first_visit or clears or bosses or items or picked_keys or dealt or solved_obstacle:
            self.progress_tick = state["tick"]
        if state["clear"] and self.target and not (state["enemies"] or state["projectiles"]):
            # Let Isaac reposition freely during combat. Once a room is safe,
            # lingering and looping back through old rooms spend time without progress.
            waiting_ticks = max(0, state["tick"] - self.progress_tick - self.CLEAR_ROOM_GRACE_TICKS)
            reward -= 0.008 * min(ticks, waiting_ticks)
        terminated = True
        if state["outcome"] == 2:
            self.reason, reward = "win", reward + 10.0
        elif state["outcome"] == 1:
            self.reason, reward = "death", reward - 3.0
        elif self.is_boss_env and bosses:
            self.reason = "arena_clear"
        else:
            terminated = False
            if self.max_run_ticks and state["tick"] - self.start_tick >= self.max_run_ticks:
                self.reason = "time_limit"
            elif self.stall_ticks and state["tick"] - self.progress_tick >= self.stall_ticks:
                self.reason = "stall"
                reward -= 4.0
        truncated = self.reason in ("stall", "time_limit")
        self.observation = self._observe(state, self.target)
        return self.observation, float(reward), terminated, truncated, self._info()

    def close(self):
        self._drop_client()
        if self.listener is not None:
            self.listener.close()
            self.listener = None
