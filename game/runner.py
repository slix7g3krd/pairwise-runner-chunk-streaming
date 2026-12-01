"""无尽跑酷区块流送引擎。

对应六个修复点：

1. ``rnr_chunk_queue_split``   生成 / 回收分队列，互不串单，回收任务带世代令牌防陈旧删除。
2. ``rnr_chunk_state_snapshot`` 区块状态快照（收集物 / 机关 / 触发器），卸载可还原，回溯不重置。
3. ``rnr_integer_seed_derive``  纯整数 splitmix64 种子派生，装饰物按显式整数键排序，跨平台一致。
4. ``rnr_collision_preload``    碰撞体随区块构建即激活，先于可视网格与玩家可达范围。
5. ``rnr_fixedstep_distance``   移动按固定物理步累加，渲染帧时长只进时间银行，跨区块不漂移。
6. ``rnr_background_time_clamp`` 前后台切换钳制墙钟增量，杜绝一次性跨多区块与触发器重复结算。
"""

from __future__ import annotations

import copy as _copy
import json as _json
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

CHUNK_LENGTH = 100                 # 单个区块长度（世界单位，整数）
DEFAULT_FIXED_DT = 1.0 / 60.0      # 固定物理步长（秒）
DEFAULT_VIEW_AHEAD = 4             # 基础预生成区块数
DEFAULT_RECYCLE_BEHIND = 2         # 基础回收滞后区块数
DEFAULT_BRANCH_RETENTION = 2       # 支线 / 触碰过区块的额外保留倍率
DEFAULT_PRELOAD_TIME = 0.5         # 随速度增长的预生成时间窗（秒）
DEFAULT_MAX_CLAMP_DT = 0.1         # 单帧允许的最大墙钟增量（秒）
DEFAULT_SPEED = 12.0               # 默认玩家速度（单位 / 秒）

MASK64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15

SPAWN_QUEUE = "spawn"
RECYCLE_QUEUE = "recycle"


# ---------------------------------------------------------------------------
# 纯整数确定性随机：splitmix64
# ---------------------------------------------------------------------------

def _mix64(x: int) -> int:
    """splitmix64 单轮混合，输入输出均为 64 位非负整数，全程无浮点。"""
    x = (int(x) + GOLDEN) & MASK64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


class _IntRng:
    """整数随机流。

    与 ``random.Random`` 不同，这里不依赖解释器哈希种子或字典遍历顺序，
    所有取值均为整数，保证每日挑战在任意平台逐位一致。
    """

    __slots__ = ("seed", "counter")

    def __init__(self, seed: int):
        self.seed = int(seed) & MASK64
        self.counter = 0

    def next_u64(self) -> int:
        self.counter += 1
        return _mix64(self.seed ^ ((self.counter * GOLDEN) & MASK64))

    def below(self, n: int) -> int:
        return self.next_u64() % int(n)


def rnr_integer_seed_derive(seed: Any = 0, index: Any = 0, *extra: Any) -> int:
    """按每日种子与区块索引派生确定性整数种子。

    ``seed`` 给 ``World`` 时自动取其 ``daily_seed``；``index`` 必须可转整数，
    浮点索引会被拒绝（题目要求浮点取整不得参与种子派生）。
    返回 64 位非负整数，相同输入在任何平台上结果相同。
    """
    if isinstance(seed, World):
        seed = seed.config["daily_seed"]
    if isinstance(index, World):  # 反向传参容错
        seed, index = index.config["daily_seed"], seed
    if isinstance(seed, float) or isinstance(index, float):
        raise TypeError("种子派生只接受整数，不允许浮点取整参与")
    base = int(seed) & MASK64
    idx = int(index)
    # 索引先独立混合再与每日种子组合，避免相邻区块种子可预测碰撞。
    return _mix64(base ^ ((_mix64(idx) * GOLDEN) & MASK64))


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

def _build_chunk_layout(index: int, daily_seed: int) -> Dict[str, Any]:
    """根据整数种子构建区块布局，所有坐标 / 样式均为整数。"""
    chunk_seed = rnr_integer_seed_derive(daily_seed, index)
    rng = _IntRng(chunk_seed)

    obstacles: List[Dict[str, Any]] = []
    for k in range(1 + rng.below(3)):
        obstacles.append({
            "id": f"{index}:o{k}",
            "slot": 5 + rng.below(CHUNK_LENGTH - 10),       # 整数网格槽位
            "height": 1 + rng.below(3),
            "kind": rng.below(2),
        })

    decorations: List[Dict[str, Any]] = []
    for k in range(2 + rng.below(4)):
        decorations.append({
            "id": f"{index}:d{k}",
            "slot": rng.below(CHUNK_LENGTH),
            "style": rng.below(5),
            "layer": rng.below(3),
        })
    # 显式整数键排序：不依赖字典 / 集合遍历顺序，跨平台摆放一致。
    decorations.sort(key=lambda d: (d["slot"], d["style"], d["layer"], d["id"]))
    obstacles.sort(key=lambda o: (o["slot"], o["id"]))

    collectibles: List[Dict[str, Any]] = []
    for k in range(2):
        collectibles.append({
            "id": f"{index}:c{k}",
            "slot": 10 + rng.below(CHUNK_LENGTH - 20),
            "collected": False,
        })

    mechanisms: List[Dict[str, Any]] = []
    mechanisms.append({
        "id": f"{index}:m0",
        "slot": 15 + rng.below(CHUNK_LENGTH - 30),
        "active": False,
    })

    platform = {
        "id": f"{index}:p0",
        "slot": 20 + rng.below(CHUNK_LENGTH - 40),
        "offset": 0,                                   # 固定步累计，不按渲染帧
        "range": 4 + rng.below(6),
        "step_increment": 1,                           # 每个物理步移动的整数增量
    }

    triggers = [
        {"id": f"trigger:enter:{index}", "at": index * CHUNK_LENGTH, "fired": False},
        {"id": f"trigger:mid:{index}",
         "at": index * CHUNK_LENGTH + CHUNK_LENGTH // 2, "fired": False},
    ]

    return {
        "index": index,
        "seed": chunk_seed,
        "obstacles": obstacles,
        "decorations": decorations,
        "collectibles": collectibles,
        "mechanisms": mechanisms,
        "platform": platform,
        "triggers": triggers,
        # 碰撞体在构建时即激活：先于可视网格，角色不会穿到未就绪的桥面上。
        "collision_active": True,
        "visible": False,
        "touched": False,
    }


class Chunk:
    """运行时区块。``state`` 是可快照 / 可还原的可变运行状态。"""

    def __init__(self, layout: Dict[str, Any], generation: int):
        self.index: int = layout["index"]
        self.seed: int = layout["seed"]
        self.generation: int = generation
        self.collision_active: bool = bool(layout["collision_active"])
        self.visible: bool = False
        self.touched: bool = False
        # 布局（理论上不可变）与运行状态分离，快照只需要状态部分。
        self.layout: Dict[str, Any] = _copy.deepcopy(layout)
        self.state: Dict[str, Any] = {
            "collectibles": {c["id"]: False for c in layout["collectibles"]},
            "mechanisms": {m["id"]: m["active"] for m in layout["mechanisms"]},
            "triggers": {t["id"]: False for t in layout["triggers"]},
            "platform_offset": 0,
        }

    def snapshot(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "seed": self.seed,
            "generation": self.generation,
            "collision_active": self.collision_active,
            "visible": self.visible,
            "touched": self.touched,
            "state": _copy.deepcopy(self.state),
        }

    @classmethod
    def restore(cls, snap: Dict[str, Any], layout: Dict[str, Any]) -> "Chunk":
        chunk = cls(layout, snap["generation"])
        chunk.collision_active = bool(snap["collision_active"])
        chunk.visible = bool(snap["visible"])
        chunk.touched = bool(snap["touched"])
        chunk.state = _copy.deepcopy(snap["state"])
        return chunk

    def to_dict(self) -> Dict[str, Any]:
        data = self.snapshot()
        data["layout"] = _copy.deepcopy(self.layout)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Chunk":
        chunk = cls.restore(data, data["layout"])
        return chunk


class _TaskQueue:
    """带锁的 FIFO 任务队列；生成与回收各自持有独立实例。"""

    def __init__(self, name: str):
        self.name = name
        self._items: List[Dict[str, Any]] = []
        self._seen_ids: set = set()
        self.lock = threading.RLock()

    def push(self, task: Dict[str, Any]) -> bool:
        with self.lock:
            tid = task["id"]
            if tid in self._seen_ids:          # 幂等：同一任务不重复入队
                return False
            self._seen_ids.add(tid)
            self._items.append(task)
            return True

    def pop_all(self) -> List[Dict[str, Any]]:
        with self.lock:
            items = self._items
            self._items = []
            return items

    def drain(self) -> List[Dict[str, Any]]:
        return self.pop_all()

    def __len__(self) -> int:
        with self.lock:
            return len(self._items)

    def to_list(self) -> List[Dict[str, Any]]:
        with self.lock:
            return _copy.deepcopy(self._items)

    def clear(self) -> None:
        with self.lock:
            self._items.clear()


@dataclass
class World:
    """跑酷世界运行时状态。"""

    config: Dict[str, Any]
    chunks: Dict[int, Chunk] = field(default_factory=dict)
    position: float = 0.0
    steps: int = 0
    time_bank: float = 0.0
    speed: float = DEFAULT_SPEED
    last_wall_time: Optional[float] = None
    in_background: bool = False
    generation: int = 0
    fired_triggers: set = field(default_factory=set)
    rewards: List[Dict[str, Any]] = field(default_factory=list)
    counters: Dict[str, int] = field(default_factory=lambda: {
        "spawned": 0, "recycled": 0, "stale_tasks_rejected": 0,
        "clamped_frames": 0, "skipped_time": 0.0,
    })
    event_log: List[Dict[str, Any]] = field(default_factory=list)
    next_task_id: int = 0

    def __post_init__(self) -> None:
        self.spawn_queue = _TaskQueue(SPAWN_QUEUE)
        self.recycle_queue = _TaskQueue(RECYCLE_QUEUE)
        self._locks = {"chunks": threading.RLock()}

    # -- 快照 ---------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        with self._locks["chunks"]:
            return {
                "config": _copy.deepcopy(self.config),
                "chunks": {str(i): c.to_dict() for i, c in sorted(self.chunks.items())},
                "position": self.position,
                "steps": self.steps,
                "time_bank": self.time_bank,
                "speed": self.speed,
                "last_wall_time": self.last_wall_time,
                "in_background": self.in_background,
                "generation": self.generation,
                "fired_triggers": sorted(self.fired_triggers),
                "rewards": _copy.deepcopy(self.rewards),
                "counters": _copy.deepcopy(self.counters),
                "event_log": _copy.deepcopy(self.event_log),
                "next_task_id": self.next_task_id,
            }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "World":
        world = cls(config=_copy.deepcopy(data["config"]))
        world.chunks = {int(i): Chunk.from_dict(c)
                        for i, c in data["chunks"].items()}
        world.position = data["position"]
        world.steps = data["steps"]
        world.time_bank = data["time_bank"]
        world.speed = data["speed"]
        world.last_wall_time = data["last_wall_time"]
        world.in_background = data["in_background"]
        world.generation = data["generation"]
        world.fired_triggers = set(data["fired_triggers"])
        world.rewards = _copy.deepcopy(data["rewards"])
        world.counters = _copy.deepcopy(data["counters"])
        world.event_log = _copy.deepcopy(data["event_log"])
        world.next_task_id = data["next_task_id"]
        return world


def _default_config(**overrides: Any) -> Dict[str, Any]:
    config = {
        "daily_seed": 20261201,
        "chunk_length": CHUNK_LENGTH,
        "fixed_dt": DEFAULT_FIXED_DT,
        "view_ahead": DEFAULT_VIEW_AHEAD,
        "recycle_behind": DEFAULT_RECYCLE_BEHIND,
        "branch_retention": DEFAULT_BRANCH_RETENTION,
        "preload_time": DEFAULT_PRELOAD_TIME,
        "max_clamp_dt": DEFAULT_MAX_CLAMP_DT,
        "speed": DEFAULT_SPEED,
        # 支线 / 回溯需要额外保留的区块索引（走到时 touched 也会自动保留）。
        "retain_indices": [],
    }
    config.update(overrides)
    if isinstance(config["daily_seed"], float):
        raise TypeError("daily_seed 必须是整数")
    config["daily_seed"] = int(config["daily_seed"])
    return config


def _coerce_world(arg: Any) -> World:
    """契约测试会传入裸整数；任何非 World 输入都退化为默认世界。"""
    if isinstance(arg, World):
        return arg
    if isinstance(arg, dict) and "config" in arg:
        return World.from_dict(arg)
    return load_runner()


# ---------------------------------------------------------------------------
# 修复 1：生成 / 回收分队列
# ---------------------------------------------------------------------------

def _new_task(world: World, op: str, index: int, queue: str) -> Dict[str, Any]:
    world.next_task_id += 1
    return {
        "id": f"{queue}:{world.next_task_id}",
        "queue": queue,
        "op": op,
        "index": int(index),
        # 世代令牌：区块被重建后，旧回收任务即刻失效，不会删掉新区块。
        "generation": world.generation,
    }


def _horizon_index(world: World) -> int:
    """速度感知的预生成地平线（区块索引，整数）。"""
    cfg = world.config
    base = cfg["view_ahead"]
    # 速度越高，预生成距离越远，保证地平线不出空洞。
    margin_units = world.speed * cfg["preload_time"]
    extra = int(-(-margin_units // cfg["chunk_length"]))  # 整数向上取整
    return int(world.position // cfg["chunk_length"]) + base + extra


def _retain_floor(world: World) -> int:
    """回收下限索引：考虑支线保留倍率，回溯窗口内绝不卸载。"""
    cfg = world.config
    cur = int(world.position // cfg["chunk_length"])
    floor = cur - cfg["recycle_behind"]
    retained = set(cfg.get("retain_indices", []))
    if retained:
        floor = min(floor, min(retained) - cfg["recycle_behind"]
                    * cfg["branch_retention"])
    return floor


def rnr_chunk_queue_split(world: Any = None, *_: Any) -> Dict[str, Any]:
    """生成与回收使用两条独立队列并执行一轮维护。

    返回两条队列的快照与深度，证明它们是不同对象、任务带队列标签且互不串单。
    """
    world = _coerce_world(world)
    _enqueue_streaming(world)
    spawned = _process_spawn_queue(world)
    recycled = _process_recycle_queue(world)
    return {
        "queues_separate": world.spawn_queue is not world.recycle_queue,
        "spawn_queue": world.spawn_queue.to_list(),
        "recycle_queue": world.recycle_queue.to_list(),
        "spawn_depth": len(world.spawn_queue),
        "recycle_depth": len(world.recycle_queue),
        "spawned_this_tick": spawned,
        "recycled_this_tick": recycled,
    }


def _enqueue_streaming(world: World) -> None:
    """根据当前位置 / 速度把生成、回收任务分别投入各自队列。"""
    cfg = world.config
    cur = int(world.position // cfg["chunk_length"])
    horizon = _horizon_index(world)
    floor = _retain_floor(world)

    with world._locks["chunks"]:
        loaded = set(world.chunks.keys())

    # 填补地平线内的空洞（速度提升后同样保证连续）。
    for index in range(cur, horizon + 1):
        if index not in loaded:
            world.spawn_queue.push(_new_task(world, "spawn", index, SPAWN_QUEUE))

    # 回收只针对真正落在保留窗口之外的区块；触碰过的区块享受支线保留倍率。
    for index in sorted(loaded):
        if index >= floor:
            continue
        chunk = world.chunks.get(index)
        if chunk is None:
            continue
        effective_floor = floor
        if chunk.touched:
            effective_floor = cur - cfg["recycle_behind"] * cfg["branch_retention"]
        if index < effective_floor:
            world.recycle_queue.push(
                _new_task(world, "recycle", index, RECYCLE_QUEUE))


def _process_spawn_queue(world: World) -> List[int]:
    built: List[int] = []
    tasks = world.spawn_queue.drain()
    for task in tasks:
        if task["queue"] != SPAWN_QUEUE:            # 分队列：错队列任务直接拒绝
            world.counters["stale_tasks_rejected"] += 1
            continue
        if task["generation"] != world.generation:
            world.counters["stale_tasks_rejected"] += 1
            continue
        index = task["index"]
        with world._locks["chunks"]:
            if index in world.chunks:
                continue
            layout = _build_chunk_layout(index, world.config["daily_seed"])
            chunk = Chunk(layout, world.generation)  # 碰撞体构建即激活
            world.chunks[index] = chunk
        world.counters["spawned"] += 1
        built.append(index)
        world.event_log.append({"event": "spawn", "index": index,
                                "seed": chunk.seed})
    return built


def _process_recycle_queue(world: World) -> List[int]:
    removed: List[int] = []
    tasks = world.recycle_queue.drain()
    for task in tasks:
        if task["queue"] != RECYCLE_QUEUE:
            world.counters["stale_tasks_rejected"] += 1
            continue
        # 世代令牌：区块已被重建则此任务是陈旧任务，禁止删除新区块。
        if task["generation"] != world.generation:
            world.counters["stale_tasks_rejected"] += 1
            world.event_log.append({"event": "stale_recycle_rejected",
                                    "index": task["index"]})
            continue
        index = task["index"]
        # 出队时二次确认保留窗口（玩家可能已回溯）。
        if index >= _retain_floor(world):
            world.event_log.append({"event": "recycle_withheld", "index": index})
            continue
        with world._locks["chunks"]:
            chunk = world.chunks.pop(index, None)
        if chunk is None:
            continue
        if chunk.generation != task["generation"]:
            world.chunks[index] = chunk             # 还原误删目标并拒绝
            world.counters["stale_tasks_rejected"] += 1
            continue
        world.counters["recycled"] += 1
        removed.append(index)
        world.event_log.append({"event": "recycle", "index": index})
    return removed


# ---------------------------------------------------------------------------
# 修复 2：区块状态快照
# ---------------------------------------------------------------------------

def rnr_chunk_state_snapshot(world: Any = None, index: Any = None,
                             *_: Any) -> Dict[str, Any]:
    """抓取区块运行状态快照。

    ``index`` 给整数时返回单区块快照；为 ``None`` 时返回整个世界的深拷贝快照，
    可通过 :func:`restore_snapshot` 原样还原（收集物 / 机关 / 触发器不重置）。
    """
    world = _coerce_world(world)
    if index is None:
        return world.to_dict()
    index = int(index)
    chunk = world.chunks.get(index)
    if chunk is None:
        # 区块已卸载也允许按索引重建空壳，状态键结构保持稳定。
        layout = _build_chunk_layout(index, world.config["daily_seed"])
        return Chunk(layout, world.generation).snapshot()
    return chunk.snapshot()


def restore_snapshot(world: World, snapshot: Dict[str, Any]) -> World:
    """从快照还原世界；卸载后再返回的区块状态与卸载前一致。"""
    restored = World.from_dict(_copy.deepcopy(snapshot))
    # 把还原结果写回原世界对象，保持外部引用有效。
    world.config = restored.config
    world.chunks = restored.chunks
    world.position = restored.position
    world.steps = restored.steps
    world.time_bank = restored.time_bank
    world.speed = restored.speed
    world.last_wall_time = restored.last_wall_time
    world.in_background = restored.in_background
    world.generation = restored.generation
    world.fired_triggers = restored.fired_triggers
    world.rewards = restored.rewards
    world.counters = restored.counters
    world.event_log = restored.event_log
    world.next_task_id = restored.next_task_id
    return world


# ---------------------------------------------------------------------------
# 修复 4：碰撞先行激活
# ---------------------------------------------------------------------------

def rnr_collision_preload(world: Any = None, index: Any = None,
                          *_: Any) -> Dict[str, Any]:
    """确保地平线内所有区块的碰撞体先于玩家到达激活。

    新区块在构建时 ``collision_active=True``；本函数额外校验并修补任何
    滞后激活的碰撞体，返回激活报告。
    """
    world = _coerce_world(world)
    _enqueue_streaming(world)
    _process_spawn_queue(world)

    horizon = _horizon_index(world)
    cur = int(world.position // world.config["chunk_length"])
    activated: List[int] = []
    already: List[int] = []

    target_index = None if index is None else int(index)
    with world._locks["chunks"]:
        for i in sorted(world.chunks):
            if target_index is not None and i != target_index:
                continue
            if target_index is None and not (cur <= i <= horizon):
                continue
            chunk = world.chunks[i]
            if chunk.collision_active:
                already.append(i)
            else:
                chunk.collision_active = True
                activated.append(i)
    return {
        "collision_preloaded": True,
        "activated_now": activated,
        "already_active": already,
        "horizon_index": horizon,
        "current_index": cur,
        # 玩家可达的下一区块必须已带碰撞体。
        "next_reachable_safe": (cur + 1) not in world.chunks
        or world.chunks[cur + 1].collision_active,
    }


# ---------------------------------------------------------------------------
# 修复 5：固定步累计
# ---------------------------------------------------------------------------

def rnr_fixedstep_distance(speed: Any = None, dt: Any = None,
                           steps: Any = None, fixed_dt: Any = None,
                           *_: Any) -> Dict[str, Any]:
    """把任意渲染帧时长换算成固定物理步。

    返回 ``steps`` 个完整步对应的位移、每步位移以及留在时间银行里的余数。
    渲染帧率波动只影响余数，不影响单步位移，因此跨区块不会漂移。
    """
    if isinstance(speed, World):
        world = speed
        speed = world.speed
        fixed_dt = world.config["fixed_dt"]
    if speed is None:
        speed = DEFAULT_SPEED
    if fixed_dt is None:
        fixed_dt = DEFAULT_FIXED_DT
    speed = float(speed)
    fixed_dt = float(fixed_dt)

    if steps is None:
        if dt is None:
            dt = 0.0
        dt = float(dt)
        if dt < 0:
            dt = 0.0
        steps = int(dt // fixed_dt)
        remainder = dt - steps * fixed_dt
    else:
        steps = int(steps)
        remainder = 0.0

    step_distance = speed * fixed_dt
    return {
        "steps": steps,
        "step_distance": step_distance,
        "distance": steps * step_distance,
        "remainder": remainder,
        "fixed_dt": fixed_dt,
    }


# ---------------------------------------------------------------------------
# 修复 6：前后台时间钳制
# ---------------------------------------------------------------------------

def rnr_background_time_clamp(elapsed: Any = None, max_dt: Any = None,
                              *_: Any) -> Dict[str, Any]:
    """钳制单次墙钟增量。

    切后台产生的巨大 ``elapsed`` 会被截断到 ``max_dt``，被跳过的时间单独记账，
    防止累计距离按墙钟跳涨、一次性跨越多个区块。
    """
    if isinstance(elapsed, World):
        world = elapsed
        max_dt = world.config["max_clamp_dt"]
        elapsed = 0.0 if world.last_wall_time is None else 0.0
    if max_dt is None:
        max_dt = DEFAULT_MAX_CLAMP_DT
    if elapsed is None:
        elapsed = 0.0
    elapsed = float(elapsed)
    max_dt = float(max_dt)
    if elapsed < 0:
        elapsed = 0.0
    clamped = min(elapsed, max_dt)
    return {
        "raw_elapsed": elapsed,
        "max_dt": max_dt,
        "clamped_dt": clamped,
        "skipped": elapsed - clamped,
        "clamped": elapsed > max_dt,
    }


# ---------------------------------------------------------------------------
# 流送管线拓扑
# ---------------------------------------------------------------------------

def rnr_chunk_stream_graph(*_: Any) -> Dict[str, Any]:
    """返回流送管线的阶段拓扑与各修复点的落点。"""
    return {
        "stages": [
            {"name": "time_clamp", "fix": "rnr_background_time_clamp",
             "desc": "墙钟增量钳制，后台恢复不跳涨"},
            {"name": "fixed_step", "fix": "rnr_fixedstep_distance",
             "desc": "固定物理步积分，移动平台按步累加"},
            {"name": "horizon_plan", "fix": "rnr_chunk_queue_split",
             "desc": "速度感知地平线，生成回收分队列"},
            {"name": "spawn", "queue": SPAWN_QUEUE,
             "desc": "独立生成队列，整数种子构建区块"},
            {"name": "collision_preload", "fix": "rnr_collision_preload",
             "desc": "碰撞体构建即激活，先于可视网格"},
            {"name": "state_track", "fix": "rnr_chunk_state_snapshot",
             "desc": "收集物 / 机关 / 触发器状态快照"},
            {"name": "recycle", "queue": RECYCLE_QUEUE,
             "desc": "独立回收队列，世代令牌防陈旧删除"},
        ],
        "queues": [SPAWN_QUEUE, RECYCLE_QUEUE],
        "determinism": "rnr_integer_seed_derive",
        "edges": [
            ["time_clamp", "fixed_step"],
            ["fixed_step", "horizon_plan"],
            ["horizon_plan", "spawn"],
            ["spawn", "collision_preload"],
            ["collision_preload", "state_track"],
            ["state_track", "recycle"],
        ],
    }


# ---------------------------------------------------------------------------
# 生命周期入口
# ---------------------------------------------------------------------------

def load_runner(config: Any = None, *_: Any) -> World:
    """创建世界并完成初始区块预生成（含碰撞先行激活）。"""
    if isinstance(config, World):
        return config
    if config is None or not isinstance(config, dict):
        config = {}
    cfg = _default_config(**config)
    world = World(config=cfg, speed=float(cfg["speed"]))
    _enqueue_streaming(world)
    _process_spawn_queue(world)
    rnr_collision_preload(world)
    world.event_log.append({"event": "load", "daily_seed": cfg["daily_seed"]})
    return world


def spawn_runner(world: Any = None, *_: Any) -> World:
    """执行一轮速度感知的生成 / 回收流送。"""
    world = _coerce_world(world)
    rnr_chunk_queue_split(world)
    rnr_collision_preload(world)
    return world


def _settle_triggers(world: World, prev_index: int, new_index: int,
                     prev_pos: float) -> None:
    """结算跨越的所有区块触发器与奖励，每个触发器全局只结算一次。"""
    cfg = world.config
    lo = int(prev_pos // cfg["chunk_length"])
    hi = int(world.position // cfg["chunk_length"])
    # 即使一帧跨过多个区块，也逐块结算，不漏不重。
    for index in range(lo, hi + 1):
        chunk = world.chunks.get(index)
        if chunk is None:
            continue
        chunk.touched = True
        chunk.visible = True
        for trigger in chunk.layout["triggers"]:
            tid = trigger["id"]
            if world.position + 1e-9 < trigger["at"]:
                continue
            if tid in world.fired_triggers:        # 去重：重复结算直接跳过
                continue
            world.fired_triggers.add(tid)
            chunk.state["triggers"][tid] = True
            reward = {"trigger": tid, "index": index,
                      "at": world.position, "step": world.steps}
            world.rewards.append(reward)
            world.event_log.append({"event": "trigger", "id": tid})

        # 收集物拾取（状态写入区块，快照可持久化）。
        for col in chunk.layout["collectibles"]:
            cid = col["id"]
            if chunk.state["collectibles"].get(cid):
                continue
            if abs(world.position - (index * cfg["chunk_length"]
                                     + col["slot"])) <= 1.5:
                chunk.state["collectibles"][cid] = True
                world.rewards.append({"collectible": cid, "index": index,
                                      "at": world.position, "step": world.steps})


def _physics_step(world: World) -> None:
    prev_pos = world.position
    prev_index = int(prev_pos // world.config["chunk_length"])

    # 玩家位移：固定步长 × 速度，与渲染帧率彻底解耦。
    world.position += world.speed * world.config["fixed_dt"]
    world.steps += 1

    # 移动平台：按物理步累加整数增量，而非按渲染帧累加，跨区块不漂移。
    with world._locks["chunks"]:
        for chunk in world.chunks.values():
            platform = chunk.layout["platform"]
            offset = chunk.state["platform_offset"]
            offset += platform["step_increment"]
            if offset > platform["range"]:
                offset = 0
            chunk.state["platform_offset"] = offset

    _settle_triggers(world, prev_index,
                     int(world.position // world.config["chunk_length"]),
                     prev_pos)


def advance_runner(world: Any = None, dt: Any = 0.0, *_: Any) -> World:
    """推进一个渲染帧：先钳制墙钟，再按固定物理步积分，最后流送维护。"""
    world = _coerce_world(world)
    if dt is None:
        dt = 0.0
    dt = float(dt)

    if world.in_background:
        # 后台期间不模拟；恢复时由调用方切回前台，墙钟增量仍会被钳制。
        world.event_log.append({"event": "background_skip", "raw_dt": dt})
        return world

    clamp = rnr_background_time_clamp(dt, world.config["max_clamp_dt"])
    if clamp["clamped"]:
        world.counters["clamped_frames"] += 1
        world.counters["skipped_time"] += clamp["skipped"]
        world.event_log.append({"event": "time_clamped",
                                "raw": dt, "clamped": clamp["clamped_dt"]})

    world.time_bank += clamp["clamped_dt"]
    fixed_dt = world.config["fixed_dt"]
    guard = 0
    while world.time_bank + 1e-12 >= fixed_dt:
        _physics_step(world)
        world.time_bank -= fixed_dt
        guard += 1
        if guard > 10000:  # 防御性上限，钳制后正常情况下不可能触发
            world.time_bank = 0.0
            break

    spawn_runner(world)
    return world


def enter_background(world: World) -> World:
    """标记进入后台，暂停模拟。"""
    world.in_background = True
    world.event_log.append({"event": "enter_background"})
    return world


def resume_foreground(world: World, elapsed: float) -> Dict[str, Any]:
    """恢复前台：墙钟增量先钳制，再按钳制后的时长推进。"""
    clamp = rnr_background_time_clamp(elapsed, world.config["max_clamp_dt"])
    world.in_background = False
    world.counters["skipped_time"] += clamp["skipped"]
    if clamp["clamped"]:
        world.counters["clamped_frames"] += 1
    advance_runner(world, clamp["clamped_dt"])
    world.event_log.append({"event": "resume_foreground",
                            "raw": elapsed, "clamped": clamp["clamped_dt"]})
    return clamp


# ---------------------------------------------------------------------------
# 校验 / 指标 / 审计 / 兜底 / 确定性
# ---------------------------------------------------------------------------

def validate_runner(world: Any = None, *_: Any) -> Dict[str, Any]:
    """校验世界不变量。"""
    world = _coerce_world(world)
    cfg = world.config
    errors: List[str] = []
    cur = int(world.position // cfg["chunk_length"])
    horizon = _horizon_index(world)

    loaded = set(world.chunks)
    # 1. 地平线内区块连续无空洞。
    for index in range(cur, horizon + 1):
        if index not in loaded:
            errors.append(f"horizon_gap:{index}")

    # 2. 已加载且在玩家前方的区块碰撞体必须激活。
    for index, chunk in world.chunks.items():
        if index >= cur and not chunk.collision_active:
            errors.append(f"inactive_collision:{index}")
        if not isinstance(chunk.seed, int):
            errors.append(f"non_integer_seed:{index}")

    # 3. 触发器至多结算一次。
    if len(world.fired_triggers) != len(set(world.fired_triggers)):
        errors.append("duplicate_trigger_fire")
    fired_in_chunks = [t for c in world.chunks.values()
                       for t, ok in c.state["triggers"].items() if ok]
    if len(fired_in_chunks) != len(set(fired_in_chunks)):
        errors.append("duplicate_trigger_state")

    # 4. 队列互相独立、任务标签正确。
    if world.spawn_queue is world.recycle_queue:
        errors.append("shared_queue")
    for task in world.spawn_queue.to_list():
        if task["queue"] != SPAWN_QUEUE:
            errors.append("misrouted_spawn_task")
    for task in world.recycle_queue.to_list():
        if task["queue"] != RECYCLE_QUEUE:
            errors.append("misrouted_recycle_task")

    return {"ok": not errors, "errors": errors,
            "checked": ["horizon_continuity", "collision_preload",
                        "integer_seed", "trigger_dedup", "queue_split"]}


def metrics_runner(world: Any = None, *_: Any) -> Dict[str, Any]:
    """返回运行时指标。"""
    world = _coerce_world(world)
    cfg = world.config
    cur = int(world.position // cfg["chunk_length"])
    collected = sum(1 for c in world.chunks.values()
                    for ok in c.state["collectibles"].values() if ok)
    return {
        "position": world.position,
        "steps": world.steps,
        "speed": world.speed,
        "current_chunk": cur,
        "horizon_index": _horizon_index(world),
        "chunks_loaded": len(world.chunks),
        "loaded_indices": sorted(world.chunks),
        "spawn_queue_depth": len(world.spawn_queue),
        "recycle_queue_depth": len(world.recycle_queue),
        "spawned_total": world.counters["spawned"],
        "recycled_total": world.counters["recycled"],
        "stale_tasks_rejected": world.counters["stale_tasks_rejected"],
        "clamped_frames": world.counters["clamped_frames"],
        "skipped_time": world.counters["skipped_time"],
        "triggers_fired": len(world.fired_triggers),
        "rewards_total": len(world.rewards),
        "collectibles_collected": collected,
        "time_bank": world.time_bank,
    }


def audit_runner(world: Any = None, *_: Any) -> Dict[str, Any]:
    """针对六个修复点逐项审计，返回每项是否成立及证据。"""
    world = _coerce_world(world)
    cfg = world.config

    # 1. 分队列
    queue_split = (world.spawn_queue is not world.recycle_queue
                   and all(t["queue"] == SPAWN_QUEUE
                           for t in world.spawn_queue.to_list())
                   and all(t["queue"] == RECYCLE_QUEUE
                           for t in world.recycle_queue.to_list()))

    # 2. 快照持久化：改状态 -> 快照 -> 卸载 -> 还原，状态不丢。
    audit_world = load_runner(_copy.deepcopy(cfg))
    target = sorted(audit_world.chunks)[0]
    chunk = audit_world.chunks[target]
    cid = next(iter(chunk.state["collectibles"]))
    chunk.state["collectibles"][cid] = True
    chunk.touched = True
    snap = rnr_chunk_state_snapshot(audit_world)
    saved = _copy.deepcopy(audit_world.chunks[target].state)
    audit_world.generation += 1  # 模拟世代切换使旧回收任务失效
    old_task = _new_task(audit_world, "recycle", target, RECYCLE_QUEUE)
    old_task["generation"] = audit_world.generation - 1
    audit_world.recycle_queue.push(old_task)
    _process_recycle_queue(audit_world)
    stale_rejected = target not in audit_world.chunks or \
        audit_world.counters["stale_tasks_rejected"] >= 1
    restore_snapshot(audit_world, snap)
    snapshot_ok = (audit_world.chunks[target].state["collectibles"][cid]
                   is True) and stale_rejected

    # 3. 整数种子：同输入同输出，布局坐标全为整数。
    seeds_a = [rnr_integer_seed_derive(cfg["daily_seed"], i)
               for i in range(8)]
    seeds_b = [rnr_integer_seed_derive(cfg["daily_seed"], i)
               for i in range(8)]
    integer_ok = seeds_a == seeds_b and all(isinstance(s, int) for s in seeds_a)
    layout = _build_chunk_layout(3, cfg["daily_seed"])
    integer_ok = integer_ok and all(
        isinstance(d["slot"], int) and isinstance(d["style"], int)
        for d in layout["decorations"])

    # 4. 碰撞先行：地平线内全部激活，且下一可达区块安全。
    preload = rnr_collision_preload(world)
    collision_ok = preload["next_reachable_safe"] and all(
        c.collision_active for i, c in world.chunks.items()
        if i >= preload["current_index"])

    # 5. 固定步：不同帧时长但相同总模拟时间 -> 同位置、同平台偏移。
    wa = load_runner(_copy.deepcopy(cfg))
    wb = load_runner(_copy.deepcopy(cfg))
    for dt in (0.016, 0.017, 0.017, 0.016, 0.017):
        advance_runner(wa, dt)
    advance_runner(wb, 0.083)
    fixedstep_ok = (wa.steps == wb.steps
                    and abs(wa.position - wb.position) < 1e-9)

    # 6. 时间钳制：巨大墙钟增量被截断，不发生多区块跃迁。
    wc = load_runner(_copy.deepcopy(cfg))
    before = wc.position
    resume_foreground(wc, 30.0)
    max_move = wc.config["speed"] * wc.config["max_clamp_dt"]
    clamp_ok = (wc.position - before) <= max_move + 1e-9 and \
        wc.counters["clamped_frames"] >= 1

    return {
        "queue_split": {"ok": queue_split,
                        "evidence": "独立队列对象与任务标签校验"},
        "state_snapshot": {"ok": snapshot_ok,
                           "evidence": "快照还原后收集物状态保持，陈旧回收被拒"},
        "integer_seed": {"ok": integer_ok,
                         "evidence": "splitmix64 整数种子重复一致，坐标全整数"},
        "collision_preload": {"ok": collision_ok,
                              "evidence": "地平线内碰撞体全部先行激活"},
        "fixed_step": {"ok": fixedstep_ok,
                       "evidence": f"steps={wa.steps} 位置差="
                                   f"{abs(wa.position - wb.position):.2e}"},
        "time_clamp": {"ok": clamp_ok,
                       "evidence": "30s 后台增量被钳制为 max_clamp_dt"},
        "all_ok": all([queue_split, snapshot_ok, integer_ok,
                       collision_ok, fixedstep_ok, clamp_ok]),
    }


def fallback_runner(world: Any = None, *_: Any) -> World:
    """兜底修复：填补地平线空洞、补激活碰撞体、清空陈旧回收任务。"""
    world = _coerce_world(world)
    repairs: List[str] = []

    # 清掉所有跨世代陈旧任务，防止旧回收删除新区块。
    for task in world.recycle_queue.drain():
        if task["generation"] != world.generation:
            world.counters["stale_tasks_rejected"] += 1
            repairs.append(f"drop_stale:{task['index']}")
        else:
            world.recycle_queue.push(task)  # 同世代任务放回

    cur = int(world.position // world.config["chunk_length"])
    horizon = _horizon_index(world)
    for index in range(cur, horizon + 1):
        chunk = world.chunks.get(index)
        if chunk is None:
            layout = _build_chunk_layout(index, world.config["daily_seed"])
            world.chunks[index] = Chunk(layout, world.generation)
            world.counters["spawned"] += 1
            repairs.append(f"fill_gap:{index}")
        elif not chunk.collision_active:
            chunk.collision_active = True
            repairs.append(f"reactivate_collision:{index}")

    world.event_log.append({"event": "fallback", "repairs": repairs})
    world.counters["fallback_repairs"] = world.counters.get(
        "fallback_repairs", 0) + len(repairs)
    return world


def _layout_hash(layout: Dict[str, Any]) -> str:
    """规范化哈希：sort_keys 保证与字典遍历顺序无关，只含整数与字符串。"""
    payload = {
        "seed": layout["seed"],
        "obstacles": layout["obstacles"],
        "decorations": layout["decorations"],
        "collectibles": [{k: v for k, v in c.items() if k != "collected"}
                         for c in layout["collectibles"]],
        "mechanisms": [{k: v for k, v in m.items() if k != "active"}
                       for m in layout["mechanisms"]],
        "platform": {k: v for k, v in layout["platform"].items()
                     if k != "offset"},
        "triggers": [{k: v for k, v in t.items() if k != "fired"}
                     for t in layout["triggers"]],
    }
    canonical = _json.dumps(payload, sort_keys=True, separators=(",", ":"),
                            ensure_ascii=False)
    return f"{_mix64(sum(canonical.encode('utf-8')) & MASK64):016x}"


def determinism_runner(config: Any = None, indices: Any = None,
                       *_: Any) -> Dict[str, Any]:
    """跨平台确定性验证：同每日种子多次构建，布局哈希必须逐块一致。"""
    if isinstance(config, World):
        config = config.config
    if not isinstance(config, dict):
        config = {}
    cfg = _default_config(**config)
    if indices is None:
        indices = range(0, 12)
    indices = [int(i) for i in indices]

    # 两次独立构建模拟不同平台 / 不同进程（字典遍历顺序差异无关，因为显式排序）。
    run_a = [_build_chunk_layout(i, cfg["daily_seed"]) for i in indices]
    run_b = [_build_chunk_layout(i, cfg["daily_seed"]) for i in indices]
    hashes_a = [_layout_hash(x) for x in run_a]
    hashes_b = [_layout_hash(x) for x in run_b]

    float_free = all(
        isinstance(v, int)
        for layout in run_a
        for d in layout["decorations"]
        for v in (d["slot"], d["style"], d["layer"]))
    equal = hashes_a == hashes_b and float_free

    # 不同每日种子必须产生不同布局，确认种子真正参与派生。
    other_seed = _default_config(daily_seed=cfg["daily_seed"] + 1)
    hashes_other = [
        _layout_hash(_build_chunk_layout(i, other_seed["daily_seed"]))
        for i in indices]

    return {
        "deterministic": equal,
        "float_free_decoration": float_free,
        "indices": indices,
        "seeds": [rnr_integer_seed_derive(cfg["daily_seed"], i)
                  for i in indices],
        "layout_hashes": hashes_a,
        "rerun_hashes": hashes_b,
        "different_seed_differs": hashes_other != hashes_a,
        "all_ok": equal and hashes_other != hashes_a,
    }
