"""push_object in ManiSkill. The robot, its control, the table's shape and picture, the cameras, the stepping and the
lighting are sweep_blocks' own (evo.sim2sim.sweep_blocks.env, imported and not changed); what is new is the scene
(one letter-shaped object and a marked area of the same letter: scene_gen.py's layout) and the success test
(judge.py).

    from evo.sim2sim.push_object.env import PushObject
    env = PushObject(layout="scene.json"); obs = env.reset(); obs, done, info = env.step(action14); ...; info = env.finish()

The marked area is only SEEN: a flat sheet with no collision shape, AREA_Z_M above the table's surface (so that it is
drawn over the table's own picture); the object lies on the table itself, over the sheet.

Friction: the object's material and the table's material each carry the scene's coefficient (static = dynamic). PhysX
combines the two surfaces of a contact by their MEAN (its default), so the object slides on the table with
(object + table) / 2; the robot's links have 0.5, so a finger on the object has (object + 0.5) / 2.

Time: the robot may act for TIME_LIMIT_S; when the program is done or the time is up, finish() lets the scene run on
with the robot standing still for CLOSING_S, so that a final state can be held for the judge's second."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import sapien
import torch  # noqa: F401  (imported here, as in the evaluated version, before ManiSkill)
from mani_skill.utils.registration import register_env  # noqa: E402

from evo.sim2sim.push_object import JUDGE_VERSION, judge, letters, meshes  # noqa: E402
from evo.sim2sim.push_object.env_constants import TIME_LIMIT_S  # noqa: E402
from evo.sim2sim.sweep_blocks import env as E1  # noqa: E402
from evo.sim2sim.sweep_blocks.looks import linear  # noqa: E402
from evo.sim2sim.x5 import spec as S  # noqa: E402

CLOSING_S = judge.HOLD_S + 1.0
TABLE_Z = 0.765
AREA_Z_M = 0.0003
OBJECT_ANGULAR_DAMPING = 0.0  # (1/s; no damping but friction's)
A = E1.A
NAME = "object"


@register_env("M2M-PushObject-v1", max_episode_steps=10**9)
class PushScene(E1.SweepScene):
    def _load_scene(self, options):
        L = self.layout
        if L is None or L.get("Benchmark") != "push_object":
            raise ValueError("layout: a push_object scene (push_object/scene_gen.py to_layout)")
        b = self.scene.create_actor_builder()
        t = E1.TABLE
        tf = float(L["Table"]["friction"])
        b.add_box_collision(
            pose=sapien.Pose(p=t["pos"]),
            half_size=[v / 2 for v in t["size"]],
            material=sapien.physx.PhysxMaterial(tf, tf, 0.0),
        )
        wood = sapien.render.RenderMaterial(base_color=[1, 1, 1, 1], roughness=0.6, specular=0.3)
        wood.base_color_texture = sapien.render.RenderTexture2D(
            filename=str(A / "table_wood.png")
        )  # (the table looks the same in every scene)
        b.add_box_visual(
            pose=sapien.Pose(p=t["pos"]), half_size=[v / 2 for v in t["size"]], material=wood
        )
        b.add_box_collision(
            pose=sapien.Pose(p=[0, 0, -0.05]),
            half_size=[5, 5, 0.05],
            material=sapien.physx.PhysxMaterial(1.0, 1.0, 0.0),
        )
        b.add_box_visual(
            pose=sapien.Pose(p=[0, 0, -0.05]),
            half_size=[5, 5, 0.05],
            material=sapien.render.RenderMaterial(
                base_color=[0.55, 0.55, 0.53, 1], roughness=0.9, specular=0.05
            ),
        )
        b.initial_pose = sapien.Pose()
        self.world = b.build_static(name="world")
        st = L["Geometry"]["camera_stand"][0]
        self.stand = self._mesh_actor(
            "camera_stand", sapien.Pose(p=st["default_pos"], q=st["default_ori"]), static=True
        )
        self.objects, self.start, self.area = {}, {}, None
        o, g = L.get("Object"), L.get("Target")
        if g:  # the marked area: a picture only (no collision shape)
            b = self.scene.create_actor_builder()
            b.add_visual_from_file(filename=str(meshes.area_file(g["shape"], g["look"])))
            b.initial_pose = sapien.Pose(
                p=[g["xy_mm"][0] / 1000.0, g["xy_mm"][1] / 1000.0, TABLE_Z + AREA_Z_M],
                q=_qz(g["yaw_deg"]),
            )
            self.area = b.build_static(name="marked_area")
        if o:
            mat = sapien.physx.PhysxMaterial(float(o["friction"]), float(o["friction"]), 0.0)
            col = [float(v) for v in linear(o["rgb"])] + [1.0]
            b = self.scene.create_actor_builder()
            for f in meshes.object_files(o["shape"]):
                b.add_convex_collision_from_file(
                    filename=str(f), material=mat, density=float(o["density"])
                )
                b.add_visual_from_file(
                    filename=str(f),
                    material=sapien.render.RenderMaterial(
                        base_color=col, roughness=0.5, specular=0.4
                    ),
                )
            pose = sapien.Pose(p=o["default_pos"], q=o["default_ori"])
            b.initial_pose = pose
            self.objects[NAME] = b.build(name=NAME)
            self.start[NAME] = pose
            # (PhysX puts a slowly moving body to sleep: with its default threshold an object sliding at 5 cm/s would stop
            #  dead after 0.4 s however little friction there is. The object never sleeps here: it stops by friction alone.)
            body = (
                self.objects[NAME]
                ._objs[0]
                .find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
            )
            body.set_sleep_threshold(0.0)
            body.set_linear_damping(0.0)
            body.set_angular_damping(OBJECT_ANGULAR_DAMPING)
        # (Never in a program's episode: a layout with "IdealPads" gets two flat kinematic pads, moved by the harness
        #  itself, to test what the scene's physics allows apart from what the arms can do. No released scene has them.)
        self.pads = {}
        ip = L.get("IdealPads")
        if ip:
            for n in ("pad_a", "pad_b"):
                b = self.scene.create_actor_builder()
                hs = [ip["thick_mm"] / 2000.0, ip["width_mm"] / 2000.0, ip["height_mm"] / 2000.0]
                b.add_box_collision(
                    half_size=hs,
                    material=sapien.physx.PhysxMaterial(E1.ROBOT_FRICTION, E1.ROBOT_FRICTION, 0.0),
                )
                b.add_box_visual(
                    half_size=hs,
                    material=sapien.render.RenderMaterial(
                        base_color=[0.9, 0.9, 0.2, 1.0] if n == "pad_a" else [0.2, 0.9, 0.9, 1.0]
                    ),
                )
                b.initial_pose = sapien.Pose(
                    p=[PAD_PARK[0] + (0.2 if n == "pad_b" else 0.0), PAD_PARK[1], TABLE_Z + 0.5]
                )
                self.pads[n] = b.build_kinematic(name=n)


def _qz(deg):
    a = math.radians(float(deg)) / 2
    return [math.cos(a), 0.0, 0.0, math.sin(a)]


PAD_PARK = (0.0, 2.0)  # where an ideal pad waits (m; off the table)


class PushObject(E1.SweepBlocks):
    """The task as a program's robot meets it (the same members as sweep_blocks' SweepBlocks, which the robot interface uses)."""

    instruction = "Push the object onto the marked area of its shape."

    def __init__(self, layout, cameras=("head", "left_wrist", "right_wrist"), time_limit_s=None):
        import gymnasium as gym

        self.k, self.cameras = layout, tuple(cameras)
        self.layout = layout if isinstance(layout, dict) else json.loads(Path(layout).read_text())
        self.step_limit = int(round(float(time_limit_s or TIME_LIMIT_S) / E1.ACTION_STEPS / S.DT))
        self.env = gym.make(
            "M2M-PushObject-v1",
            layout=self.layout,
            obs_mode="none",
            control_mode="pd_joint_pos",
            sim_backend="cpu",
            render_backend="gpu",
        )
        self.has_object = bool(self.layout.get("Object"))
        self.labels = [NAME] if self.has_object else []
        self.cubes = self.labels
        if self.has_object:
            self.shape = dict(self.layout["Object"]["shape"])
            self.local = np.vstack(meshes.prism_vertices(self.shape))  # (n, 3) m, the body's frame
            self.parts_local = letters.parts(self.shape)  # mm, the body's frame
            g = self.layout["Target"]
            self.area_parts = letters.placed(
                g["shape"], g["xy_mm"], g["yaw_deg"]
            )  # mm, the table's frame
        self.reset()

    # ------------------------------------------------------------------ stepping
    def reset(self):
        self.env.reset(seed=0)
        self.U = self.env.unwrapped
        self.robot = self.U.agent.robot
        act = [j.name for j in self.robot.get_active_joints()]
        self.perm = np.array([act.index(n) for n in E1.NAMES])
        self.target = np.zeros(16)
        self.target[[6, 7, 14, 15]] = S.GRIP_OPEN
        self._who = None
        self._acc = {}
        for _ in range(E1.SETTLE_STEPS):
            self._sim(self.target)
        self.pre = {n: self.pose(n) for n in self.U.objects}
        self.origin = {s: self.endpose(s) for s in S.SIDES}
        self.steps, self.closing_steps, self.done, self.success = 0, 0, False, False
        self.hold = judge.Hold()
        self.grip, self.lift, self.press = (
            judge.Run(judge.GRIP_ACTIONS),
            judge.Run(judge.LIFT_ACTIONS),
            judge.Run(judge.PRESS_ACTIONS),
        )
        self._top = False
        self.kinds = dict(
            finger=judge.Run(judge.PUSH_ACTIONS),
            other_link=judge.Run(judge.PUSH_ACTIONS),
            top_contact=judge.Run(judge.PUSH_ACTIONS),
            both_arms=judge.Run(judge.PUSH_ACTIONS),
        )
        # (sweep_blocks' member: {label: the action at which it counted as gripped})
        self.gripped = {}
        self.max_robot_n, self.links_seen = 0.0, {}
        self._prev = self.pose(NAME) if self.has_object else None
        self._last = None
        self.settle_speed = self._speeds_now()
        self._acc = {}
        if self.has_object:
            self._measure(count=False)
        return self.observe()

    def _speeds_now(self):
        """(used once, after the settling at reset) how fast each thing still moves, mm/s, over one more action."""
        p0 = {n: self.pose(n)[0] for n in self.U.objects}
        for _ in range(E1.ACTION_STEPS):
            self._sim(self.target)
        return {
            n: float(np.linalg.norm(self.pose(n)[0] - p0[n]) / (E1.ACTION_STEPS * S.DT) * 1000)
            for n in self.U.objects
        }

    def _names(self):
        if self._who is None:
            who = {a._objs[0].name: ("object", n) for n, a in self.U.objects.items()}
            for l in self.robot.get_links():
                if l.name[:2] in ("L_", "R_"):
                    who[l._objs[0].entity.name] = ("robot", l.name)
            self._who = who
        return self._who

    def _gather(self):
        """After EVERY physics step: the simulator's contacts between the robot's links and the object, added up over the
        action (a pushed object is touched in short taps: one look per action would miss them)."""
        who = self._names()
        acc = self._acc
        for c in self.U.scene.px.get_contacts():
            a, b = (who.get(x.entity.name) for x in c.bodies)
            if a is None or b is None or {a[0], b[0]} != {"robot", "object"} or not len(c.points):
                continue
            imp = np.asarray(
                np.sum([p.impulse for p in c.points], axis=0), float
            )  # (N s, on the first body of the pair)
            if a[0] == "robot":
                a, b, imp = b, a, -imp  # (b: the robot's link; imp: on the object)
            acc[b[1]] = acc.get(b[1], np.zeros(3)) + imp
            if (
                not self._top and float(np.linalg.norm(imp)) > 0.0
            ):  # does a contact point lie ON the object's top face? (judge.on_top)
                p, R = self.pose(NAME)
                for q in c.points:
                    loc = (np.asarray(q.position, float) - p) @ R * 1000.0
                    if judge.on_top(loc, self.parts_local, float(self.shape["thick"])):
                        self._top = True
                        break

    def _contacts(self):
        """The action's contacts, and a fresh count -> {link: the MEAN force (N) of that robot link on the object over the action}."""
        T_ = E1.ACTION_STEPS * S.DT
        on = {l: v / T_ for l, v in self._acc.items() if float(np.linalg.norm(v)) > 0.0}
        top = bool(self._top)
        self._acc = {}
        self._top = False
        return on, top

    def object_state(self):
        """The object now: its footprint's parts on the table (mm), its tilt, its lowest point above the table (mm), its yaw."""
        p, R = self.pose(NAME)
        yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        xy = (p[:2]) * 1000.0
        low = float((self.local @ R.T + p)[:, 2].min() - TABLE_Z) * 1000.0
        tilt = math.degrees(math.acos(float(np.clip(R[2, 2], -1, 1))))
        return dict(
            xy_mm=xy,
            yaw_deg=yaw,
            parts=letters.placed(self.shape, xy, yaw),
            tilt_deg=tilt,
            low_mm=low,
            p=p,
            R=R,
        )

    def _measure(self, count=True):
        on, top_contact = self._contacts()
        st = self.object_state()
        p0, R0 = self._prev
        ang = float(np.degrees(np.arccos(np.clip((np.trace(R0.T @ st["R"]) - 1) / 2, -1, 1))))
        st["speed_mm_s"] = float(np.linalg.norm(st["p"] - p0)) / judge.ACTION_S * 1000.0
        st["turn_deg_s"] = ang / judge.ACTION_S
        self._prev = (st["p"], st["R"])
        top = max([float(np.linalg.norm(v)) for v in on.values()] or [0.0])
        if count:
            k = self.steps + self.closing_steps
            ff = {
                s: (on.get(f"{s}_link7", np.zeros(3)), on.get(f"{s}_link8", np.zeros(3)))
                for s in S.SIDES
            }
            if self.grip.add(judge.gripped_now(ff), k) is not None and NAME not in self.gripped:
                self.gripped[NAME] = self.grip.first
            self.lift.add(judge.lifted_now(st["low_mm"]), k)
            fingers = [l for l in on if l[2:] in ("link7", "link8")]
            others = [l for l in on if l[2:] not in ("link7", "link8")]
            self.kinds["finger"].add(bool(fingers), k)
            self.kinds["other_link"].add(bool(others), k)
            self.kinds["top_contact"].add(top_contact, k)
            self.kinds["both_arms"].add(len({l[0] for l in on}) == 2, k)
            self.press.add(judge.pressed_now(on, top_contact), k)
            self.max_robot_n = max(self.max_robot_n, top)
            for l in on:
                self.links_seen[l] = self.links_seen.get(l, 0) + 1
        q = self.q()
        s = dict(
            object=st,
            area_parts=self.area_parts,
            grippers_mm={sd: (2 * q[6 if sd == "L" else 14] + 0.0008) * 1000.0 for sd in S.SIDES},
            robot_contact_n=top,
            hands={
                sd: dict(
                    p=self.endpose(sd)[0],
                    R=self.endpose(sd)[1],
                    p0=self.origin[sd][0],
                    R0=self.origin[sd][1],
                )
                for sd in S.SIDES
            },
            gripped=self.grip.first,
            lifted=self.lift.first,
            pressed=self.press.first,
        )
        self._last = judge.conditions(s)
        if count:
            self.success = self.hold.add(self._last["all_now"], self.steps + self.closing_steps)
        return self._last

    def _advance(self, goal16=None):
        """One action's worth of physics (10 steps): towards goal16 as sweep_blocks does it, or standing still."""
        if goal16 is None:
            for _ in range(E1.ACTION_STEPS):
                self._sim(self.target)
                self._gather()
            return
        q0 = self.q()
        q0[[6, 7, 14, 15]] = np.clip(q0[[6, 7, 14, 15]], *E1.GRIP_SCALE)
        for i in range(E1.ACTION_STEPS):
            self.target = q0 + (goal16 - q0) * min((i + 1) / E1.INTERP_STEPS, 1.0)
            self._sim(self.target)
            self._gather()

    def step(self, action):
        a = np.asarray(action, float).reshape(14)
        if self.done:
            return self.observe(), True, self.info()
        goal = np.zeros(16)
        for i, off in enumerate((0, 7)):
            g = (
                float(np.clip(a[off + 6], 0, 1)) * (E1.GRIP_SCALE[1] - E1.GRIP_SCALE[0])
                + E1.GRIP_SCALE[0]
            )
            goal[8 * i : 8 * i + 6] = a[off : off + 6]
            goal[8 * i + 6] = goal[8 * i + 7] = g
        self._advance(goal)
        self.steps += 1
        if self.has_object:
            self._measure()
        self.done = self.success or self.steps >= self.step_limit
        return self.observe(), self.done, self.info()

    def finish(self):
        """The closing interval: the robot stands still (its last targets), the scene is watched for CLOSING_S or until
        the success. Called once, by the episode's runner, when the program has returned or the time is up."""
        n = int(round(CLOSING_S / judge.ACTION_S))
        while self.has_object and not self.success and self.closing_steps < n:
            self._advance(None)
            self.closing_steps += 1
            self._measure()
        self.done = True
        return self.info()

    # ------------------------------------------------------------------ the judge's report
    def info(self):
        if not self.has_object:
            return dict(
                success=False, step=self.steps, step_limit=self.step_limit, judge=JUDGE_VERSION
            )
        c = dict(self._last)
        K = self.kinds
        m = judge.metrics(self.success, K["other_link"].longest)
        return dict(
            c,
            success=bool(self.success),
            success_at_action=self.hold.success_at,
            held_actions=self.hold.run,
            hold_actions=judge.HOLD_ACTIONS,
            blocks_never_gripped=c["never_gripped"],
            gripped_at_action=dict(self.gripped),
            lifted_at_action=self.lift.first,
            pressed_at_action=self.press.first,
            robot_contact=dict(
                actions={k: v.total for k, v in K.items()},
                longest_run_actions={k: v.longest for k, v in K.items()},
                max_force_n=round(self.max_robot_n, 2),
                links=dict(self.links_seen),
            ),
            contact_metrics=m,
            step=self.steps,
            closing_steps=self.closing_steps,
            step_limit=self.step_limit,
            judge=JUDGE_VERSION,
        )


def robot_for(env, **kw):
    """sweep_blocks' program robot (the same commands, kinematics and timing), with this task's time limit."""
    from evo.sim2sim.api import TimeUp
    from evo.sim2sim.sweep_blocks.program_api import X5Robot

    class _Robot(X5Robot):
        def env_limit(self):
            return self.env.step_limit

        def _time(self):
            if self.env.done or self.env.steps >= self.env.step_limit:
                raise TimeUp(
                    f"the episode's robot time ({self.env.step_limit * judge.ACTION_S:.0f} s) is spent"
                    if not self.env.success
                    else "the episode is over"
                )

    return _Robot(env, **kw)
