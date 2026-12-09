"""The report's frozen scene sets (experiments/sim2sim/sweep_blocks/scenes) and how scene sets are
made. No simulator."""

import json

import pytest

from evo.sim2sim import launch, scenes, settings
from evo.sim2sim.sweep_blocks import panel

CFG = settings.load()


def test_the_shipped_sets_match_their_manifests_and_sizes():
    for name, n in dict(CFG["splits"], dev=CFG["target_panel"], example=1).items():
        files, _ = scenes.checked_panel(launch.SHIPPED / name)
        assert len(files) == n, name


def test_development_and_held_out_scenes_do_not_overlap():
    def rigid(name):
        return {
            json.dumps(json.loads(f.read_text())["Rigid"], sort_keys=True)
            for f in scenes.panel_files(launch.SHIPPED / name)
        }

    dev = rigid("dev") | rigid("example")
    for split in CFG["splits"]:
        assert not dev & rigid(split), split


def test_the_ood_splits_carry_their_change():
    for name, key in (("ood_dimensions", "cube_scale"), ("ood_physics", "cube_mass_scale")):
        assert all(
            key in json.loads(f.read_text())["Variant"]
            for f in scenes.panel_files(launch.SHIPPED / name)
        )
    assert all(
        json.loads(f.read_text()).get("Mirrored")
        for f in scenes.panel_files(launch.SHIPPED / "ood_mirrored")
    )


def test_mirroring_moves_and_turns_every_object():
    L = json.loads(scenes.panel_files(launch.SHIPPED / "test_id")[0].read_text())
    M = panel.mirror(L)
    for k, objs in L["Rigid"].items():
        for o, m in zip(objs, M["Rigid"][k]):
            assert (
                m["default_pos"][0] == -o["default_pos"][0]
                and m["default_pos"][1:] == o["default_pos"][1:]
            )
            w, x, y, z = o["default_ori"]
            assert m["default_ori"] == [w, x, -y, -z]
    assert panel.mirror(M)["Rigid"] == L["Rigid"]


def test_a_variant_refuses_a_change_it_does_not_make(tmp_path):
    with pytest.raises(ValueError):
        scenes.variant([], tmp_path, dict(mirror=True))


def test_a_frozen_set_is_checked_before_use(tmp_path):
    copy = scenes.copy_frozen(launch.SHIPPED / "example", tmp_path / "example")
    assert len(copy) == 1
    copy[0].chmod(0o644)
    copy[0].write_text("{}")
    with pytest.raises(RuntimeError):
        scenes.checked_panel(tmp_path / "example")
