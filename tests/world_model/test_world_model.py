"""The world model (evo.world_model.server through evo.world_model.client) on push_object's
outline-letter fixture world: identical starts and independent candidates, failures that are never
predictions, budgets, the dynamics lock, replays from a past state, the corrected adaptation
ablations, what crosses from the target to the world model, and the isolation of shadow runs."""

import ast
import json
import math
import subprocess
import threading
from pathlib import Path

import numpy as np
import pytest

from evo import config
from evo.sim2sim.x5 import spec as S
from evo.world_model import ablation, core_python
from evo.world_model.client import Disabled, History, WMClient
from evo.world_model.oracle.client import OracleClient

pytestmark = pytest.mark.gpu  # (the world runs in its bubblewrap sandbox)

LETTERS = (
    config.ROOT / "evo" / "sim2sim" / "push_object" / "fixtures" / "letters_world.py"
).read_text()
# a model(estimate, scene, rng) that builds the scene with the estimate's physics and thickness
MODEL = """

def model(estimate, scene, rng):
    sc = scene_base(scene, rng)
    f = estimate.get("friction")
    if f is not None:
        new = 'friction="%g 0.005 0.0001"' % f
        sc["mjcf"] = sc["mjcf"].replace('friction="0.5 0.005 0.0001"', new)
    t = estimate.get("table_friction")
    if t is not None:
        sc["table"]["friction"] = t
    d = estimate.get("density")
    if d is not None:
        sc["mjcf"] = sc["mjcf"].replace('density="700"', 'density="%g"' % d)
    th = estimate.get("thick")
    if th is not None:
        sc["mjcf"] = sc["mjcf"].replace('thick="0.025"', 'thick="%g"' % th)
    return sc

scene_base = scene
"""


def home(steps=0):
    """Both arms at their start poses, grippers open."""
    q = [0.0] * 16
    for i in (6, 7, 14, 15):
        q[i] = float(S.GRIP_OPEN)
    return dict(
        q=q,
        q_cmd={"left": [0.0] * 6, "right": [0.0] * 6},
        g_cmd={"left": 1.0, "right": 1.0},
        steps=steps,
    )


def push(x, y):
    """The right gripper closed, pointing down, pushed through (x, y) mm along +y, low over the
    table."""
    return [
        ["set_gripper", "right", 0],
        ["move", "right", [x, y - 60, 60], [0, 0, -1], [1, 0, 0]],
        ["move", "right", [x, y - 60, 12], [0, 0, -1], [1, 0, 0]],
        ["move", "right", [x, y + 30, 12], [0, 0, -1], [1, 0, 0]],
    ]


@pytest.fixture()
def world(tmp_path):
    w = tmp_path / "letters_model.py"
    w.write_text(LETTERS + MODEL)
    return w


@pytest.fixture()
def wm(world, tmp_path):
    c = WMClient(
        world, home, log_path=tmp_path / "wm_log.jsonl", budget=dict(threads=4), task="push_object"
    )
    yield c
    c.close()


def test_outline_letters_and_push_object_horizons(wm):
    st = wm.wm_reset()
    assert {"w_A", "w_O", "w_U", "w_C"} <= set(st["things"])
    r = wm.wm_simulate([[["wait", 1.0]]], horizon_s=60.0)[0]
    assert r["ok"] and r["sim_s"] == pytest.approx(1.0, abs=0.05)
    r = wm.wm_simulate([[["wait", 10.0]] * 6], horizon_s=60.0)[
        0
    ]  # (push_object's episodes are 100 s, not 40)
    assert r["ok"] and r["sim_s"] > 41.0


def test_candidates_start_from_the_same_state_and_are_independent(wm):
    st = wm.wm_reset(settle_s=0.1)
    u0 = st["bodies"]["w_U"]["pos"]
    r = wm.wm_simulate([[["wait", 0.0]]], horizon_s=0.1)[0]
    assert r["ok"] and all(abs(a - b) < 0.5 for a, b in zip(r["bodies"]["w_U"]["pos"], u0))
    a = wm.wm_simulate([push(u0[0], u0[1]), push(u0[0], u0[1]), [["wait", 2.0]]], horizon_s=8.0)
    alone = wm.wm_simulate([[["wait", 2.0]]], horizon_s=8.0)[0]
    assert a[0]["bodies"] == a[1]["bodies"] and a[0]["arms"] == a[1]["arms"]
    assert a[0]["bodies"]["w_U"]["pos"][1] > u0[1] + 10, "the push moved the letter"
    assert a[2]["bodies"] == alone["bodies"], "a candidate is not affected by the others"
    assert wm.wm_state()["bodies"]["w_U"]["pos"] == u0, "simulating does not change the reset state"


def test_failures_are_never_successful_predictions(wm):
    st = wm.wm_reset(
        objects={"w_U": {"pos": [0.0, -30.0, 13.0]}}
    )  # (on top of the C: not a physical state)
    assert st["physical"] is False
    r = wm.wm_simulate([[["wait", 0.5]]], horizon_s=1.0)[0]
    assert r["ok"] is False and r["world_success"] is None and "not physical" in r["error"]
    wm.wm_reset()
    r = wm.wm_simulate([[["set_gripper", "middle", 3]], [["home"]]], horizon_s=1.0)
    assert r[0]["ok"] is False and r[0]["ended"] == "error" and r[0]["error"]
    assert r[1]["ok"] is False and r[1]["ended"] == "error"
    r = wm.wm_simulate([[["move", "right", [300, 480, 20], [0, 0, -1], [1, 0, 0]]]], horizon_s=2.0)[
        0
    ]
    assert (
        r["refused"] == 1 and r["results"][0]["moved"] is False
    )  # (unreachable: refused, as by the real robot)


def test_requests_that_cannot_be_simulated_are_refused(wm):
    wm.wm_reset()
    for bad in (["wm_simulate", []], ["wm_reset"], ["look"], ["segment"], ["teleport", "right"]):
        with pytest.raises(RuntimeError, match="cannot be simulated"):
            wm.wm_simulate([[bad]], horizon_s=1.0)
    with pytest.raises(RuntimeError, match="has no body"):
        wm.wm_reset(objects={"w_Z": {"pos": [0, 0, 0]}})


def test_no_state_before_reset(world):
    c = WMClient(world, home, task="push_object")
    try:
        with pytest.raises(RuntimeError, match="wm_reset first"):
            c.wm_simulate([[["wait", 0.1]]])
    finally:
        c.close()


@pytest.mark.parametrize(
    "budget,expect",
    [
        (dict(rollouts=7), "rollouts for this episode are spent"),
        (dict(sim_s=5.0), "simulated time for this episode is spent"),
        (dict(per_call=2), "at most 2 candidates a call"),
        (dict(wall_s=0.05), "computing time for this episode is spent"),
        (dict(horizon_s=1.0), "horizon_s must be in"),
    ],
)
def test_budgets_are_enforced(world, budget, expect):
    c = WMClient(world, home, budget=budget, task="push_object")
    try:
        c.wm_reset()
        with pytest.raises(RuntimeError, match=expect):
            for _ in range(4):
                c.wm_simulate([[["wait", 1.0]]] * 3, horizon_s=2.0)
        s = c.wm_stats()
        assert (
            s["rollouts"] <= s["budget"]["rollouts"] and s["sim_s"] <= s["budget"]["sim_s"] + 1e-6
        )
    finally:
        c.close()


def test_dynamics_fixed_within_an_episode(world):
    """EVO-MPC's lock: a later build may move things, not reshape them or change their physics."""
    c = WMClient(world, home, task="push_object", budget=dict(lock_dynamics=True))
    try:
        assert c.wm_available() == dict(simulation=True, dynamics_adaptation=False)
        c.wm_reset(
            estimate={"thick": 0.03}
        )  # (the episode's first build: the shape estimated, the material kept)
        c.wm_reset(estimate={"thick": 0.03})
        c.wm_reset(objects={"w_A": {"pos": [100.0, 0.0, 1.0]}})  # (a thing moved: state, allowed)
        with pytest.raises(RuntimeError, match="not reshaped"):
            c.wm_reset(estimate={"thick": 0.05})
        for change in ({"friction": 0.1}, {"density": 2000}, {"table_friction": 0.05}):
            with pytest.raises(RuntimeError, match="dynamics are fixed"):
                c.wm_reset(estimate=dict(change, thick=0.03))
        s = c.wm_stats()
        assert s["dynamics_changes"] == 1 and s["refused_dynamics"] == 4
    finally:
        c.close()


def test_dynamics_free_when_not_locked(world):
    c = WMClient(world, home, task="push_object", budget=dict(lock_dynamics=False))
    try:
        c.wm_reset(estimate={})
        c.wm_reset(estimate={"friction": 0.1})
        c.wm_reset(estimate={"friction": 0.1, "thick": 0.03})
        c.wm_reset(estimate={"density": 2000})
        s = c.wm_stats()
        assert s["dynamics_changes"] == 3 and any(
            "friction" in w for ch in s["changes"] for w in ch["what"]
        )
    finally:
        c.close()


def test_replay_from_a_past_state(world):
    """Ada-EVO-MPC's identification: a reset to an earlier moment of the episode, taken from the
    robot's own record, and a replay of the actions it executed since, under other physics."""
    n = 25
    action = [0.0] * 6 + [1.0] + [0.3, 0.0, 0.0, 0.0, 0.0, 0.0] + [1.0]  # (right arm's first joint)
    measured = list(home()["q"])
    measured[8] = 0.3
    record = History(q0=home()["q"], actions=[action] * n, q=[measured] * n)
    c = WMClient(
        world,
        lambda: home(steps=n),
        history=record,
        task="push_object",
        budget=dict(lock_dynamics=False),
    )
    try:
        c.wm_reset(at_s=0.0, estimate={})
        executed = c.wm_actions(0.0, n * 0.04)
        assert executed["until_s"] == pytest.approx(n * 0.04) and len(executed["actions"]) == n
        replay = [["actions", executed["actions"]]]
        r = c.wm_simulate([replay], horizon_s=2.0)[0]
        assert r["ok"] and r["sim_s"] == pytest.approx(n * 0.04, abs=0.05)
        right, left = r["arms"]["right"]["approach_dir"], r["arms"]["left"]["approach_dir"]
        assert right[:2] == pytest.approx([-math.sin(0.3), math.cos(0.3)], abs=0.01)
        assert left[:2] == pytest.approx([0.0, 1.0], abs=0.01)
        c.wm_reset(at_s=0.0, estimate={"friction": 0.1})  # (the same past state, other physics)
        assert c.wm_simulate([replay], horizon_s=2.0)[0]["ok"]
        s = c.wm_stats()
        assert s["replays"] == 2 and s["dynamics_changes"] == 1
        with pytest.raises(RuntimeError, match="record goes from 0 to 1.00 s"):
            c.wm_reset(at_s=5.0)
    finally:
        c.close()


def test_nominal_fixed_hides_adaptation_and_pins_physics(world):
    """The standard protocol's ablation: adaptation reported unavailable, later physics reset to the
    first build's."""
    c = ablation.NominalFixedClient(world, home, task="push_object")
    try:
        assert c.wm_available()["dynamics_adaptation"] is False
        c.wm_reset(estimate={"objects": [{"mu": 0.5, "mass": 0.3}], "table_mu": 0.4})
        c.wm_reset(estimate={"objects": [{"mu": 0.1, "mass": 1.5}], "table_mu": 0.2})
        out = c.close()
    finally:
        c.close()
    rec = out["nominal_fixed"]
    assert rec["estimate_builds"] == 2 and rec["physics_pinned_back"] == 1
    assert rec["first_physics"] == {"table_mu": 0.4, "objects": [{"mu": 0.5, "mass": 0.3}]}


def test_nominal_pinned_pins_physics_and_passes_shape(world):
    """The high-precision protocol's ablation: the program is told nothing; physics pinned, shape
    passes through."""
    c = ablation.NominalPinnedClient(world, home, task="push_object")
    try:
        assert c.wm_available()["dynamics_adaptation"] is True
        c.wm_reset(estimate={"friction": 0.5, "thick": 0.025})
        c.wm_reset(estimate={"friction": 0.1, "thick": 0.03})
        s = c.wm_stats()
        out = c.close()
    finally:
        c.close()
    assert out["nominal_fixed"]["builds_pinned_back"] == 1 and out["nominal_fixed"][
        "pinned_keys"
    ] == {"friction": 1}
    assert any(
        "collision shape" in w for ch in s["changes"] for w in ch["what"]
    )  # (the new thickness was built)
    assert not any("friction" in w for ch in s["changes"][1:] for w in ch["what"])


def test_disabled_world_model_raises():
    d = Disabled()
    assert d.wm_available() == dict(simulation=False, dynamics_adaptation=False)
    with pytest.raises(RuntimeError, match="disabled"):
        d.wm_reset()


def test_what_crosses_to_the_world_model(world, tmp_path):
    """Every request's keys are the API's; the robot's state is joint values, targets and time."""
    seen = []
    c = WMClient(world, home, log_path=tmp_path / "log.jsonl", task="push_object")
    orig = c.ch.send
    c.ch.send = lambda m: (seen.append(m), orig(m))[1]
    try:
        u = c.wm_reset()["bodies"]["w_U"]["pos"]
        c.wm_simulate([push(u[0], u[1])], horizon_s=4.0)
        c.wm_stats()
    finally:
        c.ch.send = orig
        c.close()
    allowed = {
        "reset": {"op", "robot", "objects", "estimate", "absent", "settle_s"},
        "simulate": {
            "op",
            "candidates",
            "horizon_s",
            "settle_s",
            "record",
            "frames",
            "world_check",
        },
        "stats": {"op"},
        "state": {"op"},
    }
    for m in seen:
        assert set(m) <= allowed[m["op"]], m.keys()
        if m["op"] == "reset":
            assert set(m["robot"]) == {"q", "q_cmd", "g_cmd", "steps"}
            assert len(m["robot"]["q"]) == 16 and all(
                isinstance(v, float) and math.isfinite(v) for v in m["robot"]["q"]
            )


TARGET_MODULES = (
    "evo.sim2sim.sweep_blocks.env",
    "evo.sim2sim.target_run",
    "evo.sim2sim.target",
    "evo.sim2sim.push_object.env",
    "evo.sim2sim.push_object.judge",
    "evo.world_model.oracle",
    "mani_skill",
    "sapien",
)


def _imports(f):
    out = set()
    for n in ast.walk(ast.parse(Path(f).read_text())):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            out |= {n.module} | {n.module + "." + a.name for a in n.names}
    return out


@pytest.mark.parametrize("module", ["server.py", "client.py", "world_box.py", "child.py"])
def test_the_world_model_side_imports_nothing_of_the_target(module):
    bad = {
        m
        for m in _imports(config.ROOT / "evo" / "world_model" / module)
        for x in TARGET_MODULES
        if m == x or m.startswith(x + ".")
    }
    assert not bad, f"{module} imports {bad}"


def test_the_world_model_process_cannot_load_the_target():
    """It runs in the core environment, which has no ManiSkill at all."""
    r = subprocess.run(
        [str(core_python()), "-I", "-c", "import mani_skill"], capture_output=True, text=True
    )
    assert r.returncode != 0 and "No module named" in r.stderr


def test_the_log_records_every_request_and_outcome(world, tmp_path):
    log = tmp_path / "wm_log.jsonl"
    c = WMClient(world, home, log_path=log, task="push_object")
    try:
        c.wm_reset()
        c.wm_simulate([[["wait", 0.5]], [["wait", 1.0]]], horizon_s=2.0)
    finally:
        c.close()
    ops = [json.loads(line)["op"] for line in log.read_text().splitlines()]
    assert ops[:2] == ["reset", "simulate"]


def test_shadow_runs_return_only_the_programs_own_predictions(world, tmp_path):
    """Shadow mode (the ranking diagnostic): the program gets its own world model's answers,
    unchanged and charged as usual; the oracle's predictions of the same candidates go to a private
    log only, and an oracle failure changes nothing for the program. The ManiSkill oracle is
    replaced by a stand-in that predicts an impossible pose (999 mm)."""
    oracle_pose = dict(ok=True, sim_s=1.0, coverage=0.5, violation=None)
    oracle_pose["end"] = dict(p_mm=[999.0, 999.0, 999.0], R=np.eye(3).tolist())

    def shadow_client(oracle):
        oc = object.__new__(OracleClient)
        oc.shadow, oc.log_path, oc.servers = True, tmp_path / "wm_log.jsonl", [None]
        oc._acc = threading.Lock()
        oc.extra = dict(oracle_rollouts=0, oracle_sim_s=0.0, oracle_wall_s=0.0, shadow_decisions=0)
        oc.mj = WMClient(world, home, task="push_object")
        oc._oracle = oracle
        return oc

    plain = WMClient(world, home, task="push_object")
    oc = shadow_client(lambda *a, **k: dict(oracle_pose))
    try:
        u = plain.wm_reset()["bodies"]["w_U"]["pos"]
        oc.mj.wm_reset()
        oc.R = dict(k=0, body="w_U", O=np.eye(4), T0=np.eye(4), snap=None)
        cands = [push(u[0], u[1]), [["wait", 1.0]]]
        mine = oc.wm_simulate(cands, horizon_s=4.0)
        ref = plain.wm_simulate(cands, horizon_s=4.0)
        assert [m["bodies"] for m in mine] == [r["bodies"] for r in ref]
        assert all(999.0 not in b["pos"] for m in mine for b in m["bodies"].values())
        assert oc.wm_stats()["rollouts"] == plain.wm_stats()["rollouts"] == 2
        logged = [json.loads(x) for x in (tmp_path / "shadow_log.jsonl").read_text().splitlines()]
        assert len(logged) == 1 and logged[0]["candidates"][0]["oracle_end"]["p_mm"][0] == 999.0
    finally:
        plain.close()
        oc.mj.close()

    def failing(*a, **k):
        raise RuntimeError("oracle failure: stand-in")

    oc = shadow_client(failing)
    try:
        oc.mj.wm_reset()
        oc.R = dict(k=0, body="w_U", O=np.eye(4), T0=np.eye(4), snap=None)
        assert oc.wm_simulate([[["wait", 1.0]]], horizon_s=2.0)[0]["ok"]
        last = (tmp_path / "shadow_log.jsonl").read_text().splitlines()[-1]
        assert "oracle failure" in json.loads(last)["error"]
    finally:
        oc.mj.close()
