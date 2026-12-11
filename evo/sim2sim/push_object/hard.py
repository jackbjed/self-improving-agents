"""push_object with DISTRACTORS (other movable letters) and OBSTACLES (fixed blocks), for the stress-test set only
(make_hard.py). Everything else is env.py's, subclassed and not changed: the robot, the table, the object, the marked
area, the cameras, the judge (which looks at the object alone: a distractor is not the object, and touching or moving a
distractor or an obstacle breaks no rule).

Layout keys added (absent: the plain push_object scene):
  "Distractors": [{label, shape (letters.make), density, friction, rgb, default_pos (m), default_ori (wxyz)}]
  "Obstacles":   [{xy_mm, yaw_deg, size_mm [length, width, height], rgb}]   static boxes on the table"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import sapien
from mani_skill.utils.registration import register_env  # noqa: E402

from evo.sim2sim.push_object import env as PE  # noqa: E402
from evo.sim2sim.push_object import meshes  # noqa: E402
from evo.sim2sim.sweep_blocks.looks import linear  # noqa: E402

OBSTACLE_FRICTION = 0.5
LAST = {}  # (the last finished episode's extras; read by evo.world_model.target_episode)


@register_env("M2M-PushObjectHard-v1", max_episode_steps=10**9)
class PushSceneHard(PE.PushScene):
    def _load_scene(self, options):
        super()._load_scene(options)
        L = self.layout
        self.distractors, self.obstacles = {}, {}
        for k, d in enumerate(L.get("Distractors") or []):
            mat = sapien.physx.PhysxMaterial(float(d["friction"]), float(d["friction"]), 0.0)
            col = [float(v) for v in linear(d["rgb"])] + [1.0]
            b = self.scene.create_actor_builder()
            for f in meshes.object_files(d["shape"]):
                b.add_convex_collision_from_file(
                    filename=str(f), material=mat, density=float(d["density"])
                )
                b.add_visual_from_file(
                    filename=str(f),
                    material=sapien.render.RenderMaterial(
                        base_color=col, roughness=0.5, specular=0.4
                    ),
                )
            b.initial_pose = sapien.Pose(p=d["default_pos"], q=d["default_ori"])
            n = f"distractor_{k}"
            a = b.build(name=n)
            body = a._objs[0].find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
            body.set_sleep_threshold(0.0)
            body.set_linear_damping(0.0)
            body.set_angular_damping(PE.OBJECT_ANGULAR_DAMPING)
            self.distractors[n] = a
        for k, o in enumerate(L.get("Obstacles") or []):
            hs = [float(v) / 2000.0 for v in o["size_mm"]]
            b = self.scene.create_actor_builder()
            b.add_box_collision(
                half_size=hs,
                material=sapien.physx.PhysxMaterial(OBSTACLE_FRICTION, OBSTACLE_FRICTION, 0.0),
            )
            b.add_box_visual(
                half_size=hs,
                material=sapien.render.RenderMaterial(
                    base_color=[float(v) for v in linear(o["rgb"])] + [1.0],
                    roughness=0.7,
                    specular=0.2,
                ),
            )
            b.initial_pose = sapien.Pose(
                p=[o["xy_mm"][0] / 1000.0, o["xy_mm"][1] / 1000.0, PE.TABLE_Z + hs[2]],
                q=PE._qz(o["yaw_deg"]),
            )
            self.obstacles[f"obstacle_{k}"] = b.build_static(name=f"obstacle_{k}")


class PushObjectHard(PE.PushObject):
    """PushObject on a hard layout (the same members; only the scene's registration differs)."""

    def __init__(self, layout, cameras=("head", "left_wrist", "right_wrist"), time_limit_s=None):
        import gymnasium as gym

        self.k, self.cameras = layout, tuple(cameras)
        self.layout = layout if isinstance(layout, dict) else json.loads(Path(layout).read_text())
        self.step_limit = int(
            round(float(time_limit_s or PE.TIME_LIMIT_S) / PE.E1.ACTION_STEPS / PE.S.DT)
        )
        self.env = gym.make(
            "M2M-PushObjectHard-v1",
            layout=self.layout,
            obs_mode="none",
            control_mode="pd_joint_pos",
            sim_backend="cpu",
            render_backend="gpu",
        )
        self.has_object = bool(self.layout.get("Object"))
        self.labels = [PE.NAME] if self.has_object else []
        self.cubes = self.labels
        if self.has_object:
            self.shape = dict(self.layout["Object"]["shape"])
            self.local = np.vstack(PE.meshes.prism_vertices(self.shape))
            self.parts_local = PE.letters.parts(self.shape)
            g = self.layout["Target"]
            self.area_parts = PE.letters.placed(g["shape"], g["xy_mm"], g["yaw_deg"])
        self.reset()

    def extra_pose(self, name):
        T = self.U.distractors[name].pose.to_transformation_matrix()[0].cpu().numpy().astype(float)
        return T[:3, 3].copy(), T[:3, :3].copy()

    def extras_record(self):
        """the distractors' displacement from where they were placed (mm, deg) and tilt; the obstacles (fixed)"""
        out = {}
        for k, d in enumerate(self.layout.get("Distractors") or []):
            n = f"distractor_{k}"
            p, R = self.extra_pose(n)
            p0 = np.asarray(d["default_pos"], float)
            yaw = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
            w, z = d["default_ori"][0], d["default_ori"][3]
            yaw0 = float(np.degrees(2 * np.arctan2(z, w)))
            out[n] = dict(
                moved_mm=round(float(np.linalg.norm((p - p0)[:2]) * 1000), 1),
                turned_deg=round(abs((yaw - yaw0 + 180) % 360 - 180), 1),
                tilt_deg=round(float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))), 1),
                letter=d["shape"]["letter"],
            )
        return dict(distractors=out, obstacles=len(self.layout.get("Obstacles") or []))

    def finish(self):
        info = super().finish()
        LAST.clear()
        LAST.update(self.extras_record())
        return info


_PLAIN = PE.PushObject


def make_env(layout, **kw):
    """PushObjectHard for a layout with extras, push_object's own PushObject otherwise."""
    L = layout if isinstance(layout, dict) else json.loads(Path(layout).read_text())
    return (PushObjectHard if (L.get("Distractors") or L.get("Obstacles")) else _PLAIN)(
        layout, **kw
    )
