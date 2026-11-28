import pytest
import game.runner as mod

CASES = [
    ("rnr_chunk_queue_split", (1,)),
    ("rnr_chunk_state_snapshot", (1,)),
    ("rnr_integer_seed_derive", (1,)),
    ("rnr_collision_preload", (1,)),
    ("rnr_fixedstep_distance", (1,)),
    ("rnr_background_time_clamp", (1,)),
    ("rnr_chunk_stream_graph", (1,)),
    ("load_runner", (1,)),
    ("spawn_runner", (1,)),
    ("advance_runner", (1,)),
    ("validate_runner", (1,)),
    ("metrics_runner", (1,)),
    ("audit_runner", (1,)),
    ("fallback_runner", (1,)),
    ("determinism_runner", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
