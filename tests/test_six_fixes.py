"""六个修复点的端到端行为验证（不替换仓库自带契约测试，仅做本地验证）。"""

import pytest

from game.runner import (
    World,
    load_runner,
    spawn_runner,
    advance_runner,
    validate_runner,
    metrics_runner,
    audit_runner,
    fallback_runner,
    determinism_runner,
    rnr_chunk_queue_split,
    rnr_chunk_state_snapshot,
    restore_snapshot,
    rnr_integer_seed_derive,
    rnr_collision_preload,
    rnr_fixedstep_distance,
    rnr_background_time_clamp,
    rnr_chunk_stream_graph,
    resume_foreground,
    enter_background,
    CHUNK_LENGTH,
    SPAWN_QUEUE,
    RECYCLE_QUEUE,
    _build_chunk_layout,
)


# ---------- 修复 1：生成 / 回收分队列 ----------

def test_queues_are_separate_and_labeled():
    w = load_runner()
    report = rnr_chunk_queue_split(w)
    assert report["queues_separate"] is True
    assert w.spawn_queue is not w.recycle_queue
    for t in w.spawn_queue.to_list():
        assert t["queue"] == SPAWN_QUEUE
    for t in w.recycle_queue.to_list():
        assert t["queue"] == RECYCLE_QUEUE


def test_speed_increase_fills_horizon_without_gap():
    w = load_runner({"speed": 10.0})
    low = metrics_runner(w)["horizon_index"]
    w.speed = 240.0  # 0.5s 预生成窗 = 120 单位 > 一个区块，地平线应外扩
    spawn_runner(w)
    high = metrics_runner(w)
    assert high["horizon_index"] > low
    cur = high["current_chunk"]
    for i in range(cur, high["horizon_index"] + 1):
        assert i in w.chunks
    assert validate_runner(w)["ok"]


def test_stale_recycle_task_cannot_delete_new_chunk():
    w = load_runner()
    idx = sorted(w.chunks)[0]
    stale = {
        "id": "recycle:stale-1", "queue": RECYCLE_QUEUE, "op": "recycle",
        "index": idx, "generation": w.generation - 7,
    }
    w.recycle_queue.push(stale)
    report = rnr_chunk_queue_split(w)
    assert idx in w.chunks
    assert report["recycled_this_tick"] == [] or idx not in report["recycled_this_tick"]
    assert w.counters["stale_tasks_rejected"] >= 1


def test_recycle_respects_backtrack_window():
    w = load_runner({"recycle_behind": 2})
    # 向前推进若干区块
    for _ in range(600):
        advance_runner(w, w.config["fixed_dt"])
    loaded_before = set(w.chunks)
    # 回溯：位置回到较早区块，旧区块不应被回收
    cur_idx = int(w.position // CHUNK_LENGTH)
    w.position = max(0.0, w.position - 2 * CHUNK_LENGTH)
    spawn_runner(w)
    for i in loaded_before:
        if i >= int(w.position // CHUNK_LENGTH) - 4:
            assert i in w.chunks or i < cur_idx - 3


# ---------- 修复 2：区块状态快照 ----------

def test_snapshot_keeps_collectible_and_mechanism_state():
    w = load_runner()
    idx = sorted(w.chunks)[0]
    cid = next(iter(w.chunks[idx].state["collectibles"]))
    mid = next(iter(w.chunks[idx].state["mechanisms"]))
    w.chunks[idx].state["collectibles"][cid] = True
    w.chunks[idx].state["mechanisms"][mid] = True
    snap = rnr_chunk_state_snapshot(w)

    restore_snapshot(w, snap)
    assert w.chunks[idx].state["collectibles"][cid] is True
    assert w.chunks[idx].state["mechanisms"][mid] is True


def test_unload_and_return_does_not_reset_state():
    w = load_runner({"recycle_behind": 1, "branch_retention": 1})
    idx = 0
    cid = next(iter(w.chunks[idx].state["collectibles"]))
    w.chunks[idx].state["collectibles"][cid] = True
    snap = rnr_chunk_state_snapshot(w, idx)

    # 强制卸载再按快照还原（模拟走支线后返回）
    layout = _build_chunk_layout(idx, w.config["daily_seed"])
    from game.runner import Chunk
    rebuilt = Chunk.restore(snap, layout)
    assert rebuilt.state["collectibles"][cid] is True


# ---------- 修复 3：整数种子派生 ----------

def test_seed_derive_is_integer_and_stable():
    a = rnr_integer_seed_derive(20261201, 5)
    b = rnr_integer_seed_derive(20261201, 5)
    assert isinstance(a, int) and a == b
    assert rnr_integer_seed_derive(20261201, 6) != a


def test_float_seed_rejected():
    with pytest.raises(TypeError):
        rnr_integer_seed_derive(1.5, 3)


def test_layout_deterministic_across_runs_and_dict_order_free():
    r = determinism_runner({"daily_seed": 42}, range(10))
    assert r["deterministic"] is True
    assert r["all_ok"] is True
    assert r["float_free_decoration"] is True
    # 装饰物已按整数键排序，顺序与插入 / 字典遍历无关
    l1 = _build_chunk_layout(2, 42)
    l2 = _build_chunk_layout(2, 42)
    assert l1["decorations"] == l2["decorations"]


# ---------- 修复 4：碰撞先行激活 ----------

def test_collision_active_at_construction():
    w = load_runner()
    for chunk in w.chunks.values():
        assert chunk.collision_active is True


def test_collision_preload_keeps_next_reachable_safe():
    w = load_runner()
    w.speed = 80.0
    report = rnr_collision_preload(w)
    assert report["next_reachable_safe"] is True
    cur = report["current_index"]
    for i in range(cur, report["horizon_index"] + 1):
        assert w.chunks[i].collision_active is True


# ---------- 修复 5：固定步累计 ----------

def test_fixedstep_equivalent_across_frame_rates():
    wa = load_runner()
    wb = load_runner()
    for dt in (0.016, 0.017, 0.017, 0.016, 0.017):
        advance_runner(wa, dt)
    advance_runner(wb, 0.083)
    assert wa.steps == wb.steps
    assert abs(wa.position - wb.position) < 1e-9


def test_fixedstep_distance_math():
    r = rnr_fixedstep_distance(speed=12.0, dt=0.1, fixed_dt=1 / 60)
    assert r["steps"] == 6
    assert abs(r["remainder"] - (0.1 - 6 / 60)) < 1e-12
    assert abs(r["distance"] - 6 * 12.0 / 60) < 1e-12


def test_moving_platform_uses_fixed_steps():
    wa = load_runner()
    wb = load_runner()
    for _ in range(60):
        advance_runner(wa, 1 / 60)
    for _ in range(30):
        advance_runner(wb, 2 / 60)
    assert wa.steps == 60 and wb.steps == 60
    idx = sorted(wa.chunks)[0]
    assert wa.chunks[idx].state["platform_offset"] == \
           wb.chunks[idx].state["platform_offset"]


# ---------- 修复 6：前后台时间钳制 ----------

def test_background_resume_clamps_wall_clock():
    w = load_runner()
    before = w.position
    enter_background(w)
    advance_runner(w, 100.0)  # 后台期间不模拟
    assert w.position == before
    resume_foreground(w, 30.0)
    max_move = w.speed * w.config["max_clamp_dt"]
    assert w.position - before <= max_move + 1e-9
    assert w.counters["clamped_frames"] >= 1
    # 没有跨越超过钳制时间对应的区块数
    assert int(w.position // CHUNK_LENGTH) <= \
        int((before + max_move) // CHUNK_LENGTH)


def test_clamp_helper():
    r = rnr_background_time_clamp(5.0, 0.1)
    assert r["clamped"] is True
    assert r["clamped_dt"] == 0.1 and r["skipped"] == 4.9


def test_triggers_settle_once_even_when_crossing_multiple_chunks():
    w = load_runner({"speed": 12.0})
    # 即使发生钳制恢复，跨块触发器逐块结算且不重复
    resume_foreground(w, 5.0)
    fired = list(w.fired_triggers)
    assert len(fired) == len(set(fired))
    rewards_triggers = [r for r in w.rewards if "trigger" in r]
    ids = [r["trigger"] for r in rewards_triggers]
    assert len(ids) == len(set(ids))


# ---------- 综合入口 ----------

def test_audit_all_six_fixes_pass():
    w = load_runner()
    report = audit_runner(w)
    assert report["all_ok"] is True, report


def test_fallback_repairs_world():
    w = load_runner()
    w.generation += 1
    w.recycle_queue.push({
        "id": "recycle:old", "queue": RECYCLE_QUEUE, "op": "recycle",
        "index": 0, "generation": 0,
    })
    fallback_runner(w)
    assert validate_runner(w)["ok"]
    assert 0 in w.chunks


def test_graph_and_snapshot_roundtrip_json():
    g = rnr_chunk_stream_graph()
    assert set(g["queues"]) == {SPAWN_QUEUE, RECYCLE_QUEUE}
    w = load_runner()
    advance_runner(w, 0.05)
    data = rnr_chunk_state_snapshot(w)
    import json
    text = json.dumps(data)
    restored = World.from_dict(json.loads(text))
    assert restored.position == w.position
    assert restored.steps == w.steps
    assert set(restored.chunks) == set(w.chunks)
