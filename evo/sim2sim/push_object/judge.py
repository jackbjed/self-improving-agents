"""The success test of push_object ("push_object-judge-2"), as plain functions of measured state: no simulator here, so
every clause can be tested on made-up states. The environment (env.py) measures the state after every action and
calls conditions(), Hold and Run.

An episode SUCCEEDS at the first action at which ALL of the following have held at every action of the last HOLD_S
seconds (so nothing counts that is only passing through):
  covered     seen from above, the object covers at least COVER_MIN of the marked area (the share of the area's surface
              that lies under the object; COVER_MIN is 0.90 in the standard protocol, 0.95 in the high-precision one).
              The object and the area have the same shape and size, so this asks for the area's position AND
              orientation
  flat        the object lies flat on the table: tilted by less than FLAT_DEG, its lowest point within REST_MM of the table
  still       it moves slower than STILL_MM_S and turns slower than STILL_DEG_S
  released    both grippers open (more than OPEN_MM between the fingers) and no part of the robot touching the object
              (a contact force above TOUCH_N)
  home        each hand within HOME_MM of its start position along every axis and turned by less than HOME_DEG from it
and the object has, at NO time so far in the episode, been
  gripped     held between the two fingers of ONE gripper: each of that gripper's fingers pressing on it with more than
              GRIP_N, from opposite sides (the two forces point against each other), for GRIP_ACTIONS actions running.
              Two DIFFERENT grippers touching opposite sides of the object (one pushes, the other stops it) is not a
              grip: the rule looks at the two fingers of one gripper only.
  lifted      off the table: its lowest point more than LIFT_MM above the table for LIFT_ACTIONS actions running (a
              tilted object with an edge still on the table is not lifted).
  pressed     from above (to drag it, or to pin it): for PRESS_ACTIONS actions running, in each of them EITHER a part of
              the robot touched the object's TOP FACE (a contact point within TOP_BAND_MM of the top's height and more
              than TOP_INSIDE_MM inside the letter's outline: on the top, not on its rim), with whatever force, OR some
              link's force on the object pointed more down than sideways and was above PRESS_N downwards (each link
              by itself: two grippers on opposite sides cancel each other's sideways force in the sum). A push
              from the side is neither: a finger pushing a side face, or the top's rim, puts no contact inside the
              outline, and its force is mostly sideways (the fingers' slanted faces give it a downward share of
              about 0.4 of the push).
Each of the three makes the episode a failure from that action on, whatever happens afterwards.

Every other contact of the robot with the object is allowed: pushing with the fingers, with a closed gripper, with the
gripper's body or an arm, with one arm or with both. What kind of contact there was is measured in every episode, for
every condition alike, and reported beside the verdict (never part of it):
  fingers_only     a success in which no link other than a finger touched the object for PUSH_ACTIONS actions running
  both_arms        the number of actions in which both arms touched the object

Forces are means over an action (the contact impulses of its ten physics steps, added up)."""

from __future__ import annotations

import math

import numpy as np

from evo.sim2sim.push_object import COVER_MIN as _PROTOCOL_COVER_MIN
from evo.sim2sim.push_object import JUDGE_VERSION, letters, protocol

ACTION_S = 0.04
HOLD_S = 1.0
COVER_MIN = _PROTOCOL_COVER_MIN[protocol()]
FLAT_DEG, REST_MM = 3.0, 2.0
STILL_MM_S, STILL_DEG_S = 10.0, 20.0
OPEN_MM, TOUCH_N = 70.0, 0.2
HOME_MM, HOME_DEG = 150.0, 20.0
GRIP_N, GRIP_ACTIONS = 1.0, 3
LIFT_MM, LIFT_ACTIONS = 5.0, 3
PRESS_N, PRESS_ACTIONS, TOP_BAND_MM, TOP_INSIDE_MM = 1.0, 3, 1.5, 3.0
PUSH_ACTIONS = 3
HOLD_ACTIONS = int(round(HOLD_S / ACTION_S))


def covered(object_parts: list, area_parts: list) -> float:
    """The share of the marked area that lies under the object (both: lists of convex polygons, mm, table frame)."""
    return letters.coverage(object_parts, area_parts)


def conditions(s: dict) -> dict:
    """One action's measured state -> every clause, with its measurements.
    s: dict(object=dict(parts (polygons mm), tilt_deg, low_mm, speed_mm_s, turn_deg_s), area_parts (polygons mm),
            grippers_mm={side: opening}, robot_contact_n (the largest force of a robot link on the object),
            hands={side: dict(p, R, p0, R0)}, gripped (the action at which it counted, or None), lifted, pressed (likewise))"""
    o = s["object"]
    cov = covered(o["parts"], s["area_parts"])
    flat = bool(o["tilt_deg"] < FLAT_DEG and abs(o["low_mm"]) <= REST_MM)
    still = bool(o["speed_mm_s"] < STILL_MM_S and o["turn_deg_s"] < STILL_DEG_S)
    home = {}
    for side, h in s["hands"].items():
        ang = math.degrees(
            math.acos(
                float(
                    np.clip((np.trace(np.asarray(h["R0"]).T @ np.asarray(h["R"])) - 1) / 2, -1, 1)
                )
            )
        )
        home[side] = bool(
            np.all(np.abs(np.asarray(h["p"]) - np.asarray(h["p0"])) * 1000.0 <= HOME_MM)
            and ang <= HOME_DEG
        )
    opened = {side: bool(w > OPEN_MM) for side, w in s["grippers_mm"].items()}
    out = dict(
        judge=JUDGE_VERSION,
        area_covered=bool(cov >= COVER_MIN),
        object_flat=flat,
        object_still=still,
        grippers_open=opened,
        released=bool(all(opened.values()) and float(s["robot_contact_n"]) <= TOUCH_N),
        arms_home=home,
        never_gripped=bool(s["gripped"] is None),
        never_lifted=bool(s["lifted"] is None),
        never_pressed=bool(s.get("pressed") is None),
        measured=dict(
            coverage=round(cov, 4),
            tilt_deg=round(float(o["tilt_deg"]), 2),
            low_mm=round(float(o["low_mm"]), 2),
            speed_mm_s=round(float(o["speed_mm_s"]), 1),
            turn_deg_s=round(float(o["turn_deg_s"]), 1),
            robot_contact_n=round(float(s["robot_contact_n"]), 2),
            gripped_at_action=s["gripped"],
            lifted_at_action=s["lifted"],
            pressed_at_action=s.get("pressed"),
        ),
    )
    out["all_now"] = bool(
        out["area_covered"]
        and flat
        and still
        and out["released"]
        and all(home.values())
        and out["never_gripped"]
        and out["never_lifted"]
        and out["never_pressed"]
    )
    return out


class Hold:
    """Success = conditions()["all_now"] at every action of the last HOLD_S."""

    def __init__(self):
        self.run, self.success_at = 0, None

    def add(self, all_now: bool, action: int) -> bool:
        self.run = self.run + 1 if all_now else 0
        if self.success_at is None and self.run >= HOLD_ACTIONS:
            self.success_at = int(action)
        return self.success_at is not None


class Run:
    """The longest run of actions in a row in which something held, and the action at which a run first reached `need`."""

    def __init__(self, need: int) -> None:
        self.now, self.longest, self.first, self.need, self.total = 0, 0, None, need, 0

    def add(self, flag: bool, action: int) -> int | None:
        self.now = self.now + 1 if flag else 0
        self.total += bool(flag)
        self.longest = max(self.longest, self.now)
        if self.now >= self.need and self.first is None:
            self.first = int(action)
        return self.first


def gripped_now(finger_forces: dict) -> bool:
    """finger_forces: {side: (force vector of that gripper's finger 1 on the object, of its finger 2)} -> is the object
    squeezed between the two fingers of ONE gripper? (Fingers of two different grippers are never paired.)"""
    for fa, fb in finger_forces.values():
        fa, fb = np.asarray(fa, float), np.asarray(fb, float)
        if min(np.linalg.norm(fa), np.linalg.norm(fb)) > GRIP_N and float(fa @ fb) < 0:
            return True
    return False


def lifted_now(low_mm: float) -> bool:
    return bool(float(low_mm) > LIFT_MM)


def on_top(local_xyz_mm, parts_local: list, thick_mm: float) -> bool:
    """A contact point in the object's own frame (mm; z = 0 at mid-thickness): is it ON the top face (not on its rim)?"""
    return bool(
        local_xyz_mm[2] >= thick_mm / 2.0 - TOP_BAND_MM
        and letters.inside_by(parts_local, local_xyz_mm[:2], TOP_INSIDE_MM)
    )


def pressed_now(link_forces: dict, top_contact: bool = False) -> bool:
    """link_forces: {link: force vector of that robot link on the object (N, z up)}; top_contact: did a part of the robot
    touch the object's top face in this action -> is the object pressed from above now?"""

    def down(v):  # one link's force: more down than sideways, and above PRESS_N downwards
        v = np.asarray(v, float)
        return -v[2] > PRESS_N and -v[2] > float(np.linalg.norm(v[:2]))

    # (link by link, not their sum: when one gripper pushes and another stops the object, their sideways forces cancel
    #  in the sum and only the small downward shares of two honest side pushes would be left)
    return bool(top_contact or any(down(v) for v in link_forces.values()))


def metrics(success: bool, other_link_longest: int) -> dict:
    """The separately named contact metric of a finished episode."""
    return dict(fingers_only=bool(success and other_link_longest < PUSH_ACTIONS))


TEXT = f"""The object may only be PUSHED over the table, from its sides. It must never be picked up, and it must never be pressed down on: an episode is a failure from the moment at which the object is
- gripped (held between the two fingers of one gripper, each finger pressing on it from an opposite side), or
- lifted off the table (its lowest point more than {LIFT_MM:.0f} mm above the table), or
- pressed from above (a part of the robot rests or pushes on the object's top face, with whatever force, or pushes on the object more downwards than sideways with more than {PRESS_N:.0f} N: this is how one would drag it along or pin it down),
whatever happens afterwards. Pushing it from the side with the fingers, with a closed gripper or with any other part of an arm is allowed, with one arm or with both; a finger that pushes on a side face or on the top's rim is a push from the side. Two different grippers touching opposite sides of the object at once (for example one pushing while the other stops it) is not a grip, as long as neither gripper closes its own two fingers on it.

The episode succeeds at the first moment at which all of the following have held continuously for {HOLD_S:.0f} second:
- seen from above, the object covers at least {COVER_MIN * 100:.0f} percent of the marked area (the object and the area have the same shape and size, so it must lie on the area in the area's position and orientation);
- the object lies flat on the table (tilted by less than {FLAT_DEG:.0f} degrees) and is at rest (moving slower than {STILL_MM_S:.0f} mm/s and turning slower than {STILL_DEG_S:.0f} degrees/s);
- the object is released: both grippers are open (more than {OPEN_MM:.0f} mm between the fingers) and no part of the robot touches the object;
- both arms are back at their start poses (each hand within {HOME_MM:.0f} mm of where it started along every axis, and turned by less than {HOME_DEG:.0f} degrees from how it started);
- the object has not been gripped, has not been lifted off the table and has not been pressed from above at any time so far in the episode.
When the program returns, or when the time is up, the robot stays as it is and the scene is watched for a further {HOLD_S + 1.0:.0f} seconds, so that a state reached at the very end can still be held for the required second."""
