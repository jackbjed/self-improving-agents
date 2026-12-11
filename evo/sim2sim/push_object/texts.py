"""What an agent is told about push_object: the task's text (the same for every condition, and what the judge tests), and
the changes to the shared documents that sweep_blocks' texts need for this task (they say that the things are the same
in every episode, that an episode is 40 s, and that success is instantaneous: none of that holds here).

Nothing here states a range, a held-out configuration, or what the out-of-distribution suites change: the variation is
described in words only. sweep_blocks' own texts are not changed: the functions below are applied only to a
push_object task's texts (evo.world_model.adapter, evo.world_model.prepare). INHERITED lists phrases of sweep_blocks'
texts that must not be left in push_object's."""

from __future__ import annotations

from evo.sim2sim.push_object import judge
from evo.sim2sim.push_object.env_constants import TIME_LIMIT_S  # (env.py reads the same number)

VARIES = (
    "Across episodes, the object's letter, size, thickness, colour, weight and surface, its start pose, and the marked area's pose, colour and "
    "pattern may vary. The table looks the same in every episode, but how slippery it is may differ. Your program should use observations and "
    "execution feedback to handle these variations rather than assume fixed positions or properties. Every episode contains one object and "
    "one marked area of the same letter and size."
)
QUALITATIVE = (
    "What to expect: the object is a rigid, flat letter, about a hand's width across and a few centimetres thick; it may be light or heavy. "
    "The object's underside and the table may each be anything from grippy to very slippery: on a slippery surface the object can keep "
    "sliding and turning after a push instead of stopping where the pusher stops. The marked area can lie near the object or further away "
    "and is usually turned differently from it; it is of one colour or patterned (for example striped, checked, dotted or outlined), and "
    "its colour differs from the object's. The object's start, the marked area and the way between them are within reach of the robot: of "
    "one arm, or of the two arms in turn; both arms may be used."
)

TASK = f"""Push the letter-shaped object onto the marked area of the same letter.

On the table lie one flat object in the shape of a letter and, marked on the table, an area of the same letter and the same size. The marked area is only a flat coloured mark: it has no thickness, and nothing can touch or move it. Push the object over the table, from its sides, until it lies on the marked area in the area's position and orientation, covering it. Then move the robot clear of the object, fully open both grippers and return both arms to their initial poses.

Scoring:
- 0: The object does not cover the marked area, or it was gripped, lifted off the table or pressed from above at some moment.
- 100: The object lies flat and at rest on the marked area and covers it, it was pushed there from its sides without ever being gripped, lifted or pressed from above, it is released, and the robot returns to origin.

{judge.TEXT}

Touching or pushing the object's sides with any part of an arm is not by itself a failure; what kind of contact there was (fingers or other parts, one arm or both) is recorded in every episode and reported separately from success.

The robot may act for {TIME_LIMIT_S:.0f} s in an episode.

{VARIES}

{QUALITATIVE}"""


def _swap(text, pairs, strict):
    for old, new in pairs:
        if old not in text:
            if strict:
                raise AssertionError(
                    "push_object/texts.py: this passage of the shared text was expected and is not there: "
                    + old[:90]
                )
            continue
        text = text.replace(old, new)
    return text


def interface(text, limit_s=TIME_LIMIT_S):
    """sweep_blocks' interface document, for push_object (the robot and its commands are the same; the episode's length and how it ends are not)."""
    return _swap(
        text,
        [
            ("An episode has 40 s of robot time", f"An episode has {limit_s:.0f} s of robot time"),
            (
                "The task is judged on the state of the world at every moment of the episode: the episode ends, a success, as\n"
                "soon as everything the task asks for holds at once, and is a failure if that never happens within the 40 s.",
                "The task is judged on the state of the world at every moment of the episode: the episode ends, a success, as\n"
                "soon as everything the task asks for has held for as long as the task states, and is a failure if that never happens.\n"
                f"When the program returns, or when the {limit_s:.0f} s are spent, the robot stays as it is and the scene is watched a little\n"
                "longer, as the task describes.",
            ),
        ],
        strict=True,
    )


def robot_doc(text, limit_s=TIME_LIMIT_S):
    return _swap(
        text,
        [
            (
                "episode is 1000 actions: 40 s of robot time.",
                f"episode is {int(round(limit_s / 0.04))} actions: {limit_s:.0f} s of robot time.",
            )
        ],
        strict=True,
    )


OUTLINES_DOC = """Flat things of any outline. Besides the geoms above, a world's XML may hold two geom types that the harness turns into
plain geoms for you (lengths in metres; an outline is a list of points "x y x y ..." in the frame of the body the geom
is in, any simple polygon: slanted strokes as they are, curves as many short edges; `holes` are further such polygons
inside it, separated by ";"):

    <geom type="outline" outline="x y x y ..." holes="x y ...; x y ..." thick="0.025" z0="0" rgba="..." density="..." friction="..."/>
        a rigid flat piece of that outline, from z0 (0 if you leave it out) up to z0 + thick. Put it in a body with a
        <freejoint/> for a loose object. Its collision follows the outline: the polygon is cut into triangles and
        every triangle is one convex piece, so the pieces cover the polygon exactly and a hole is a hole (a finger fits
        into it); a curve is as fine as the edges you give it. mass or density, friction, rgba, material, condim,
        solref, solimp and margin go to every piece (a mass is shared out by area). It has no pos, quat or size of its
        own: move and turn the body.
    <geom type="mark" outline="x y x y ..." holes="..." rgba="r g b a" pattern="stripes" rgba2="r g b a" period="0.016" angle="30"/>
        a mark of that outline that is only seen: a film 0.2 mm above the surface it lies on (z = 0 of its frame), which
        touches nothing. Put it in a body WITHOUT a joint (name it, so that your success() can ask where it is) or
        directly in <worldbody>. pattern (optional): "stripes", "checks" or "dots" in the second colour rgba2, `period`
        apart, turned by `angle` degrees.

The table's friction is yours to set as well (scene["table"]["friction"], from 0.001), and every piece's friction and
mass or density. Mind how MuJoCo combines them: where the object lies on the table it takes the LARGER of the two
frictions, so a slippery scene needs BOTH low (the target simulator takes their mean instead).

Up to 400 points an outline; a world with very many points or a very fine pattern is refused (too many pieces). What
this cannot do: a truly curved face (a curve is its edges), or anything that is not flat (one outline, one thickness).
Whether an object lies on a mark is for your success() to work out from the two bodies' poses and your own outline."""


def worlds_doc(text, limit_s=TIME_LIMIT_S):
    return (
        _swap(
            text,
            [
                ("the episode's 40 s", f"the episode's {limit_s:.0f} s"),
                (
                    "It is evaluated after every robot action and, as in the target, the\n"
                    "                                   episode ends, a success, as soon as it holds. It is a self-check of the practice world:\n",
                    "It is evaluated after every robot action, and the practice\n"
                    "                                   episode ends, a success, as soon as it holds (the target's own judge asks that its conditions\n"
                    "                                   have held for a time: see the task). It is a self-check of the practice world:\n",
                ),
            ],
            strict=True,
        )
        + "\n\n"
        + OUTLINES_DOC
    )


SAME_THINGS = (
    "the things have the same shapes and sizes from episode to episode, but they lie elsewhere,\n"
    "are turned differently and have other colours, on a table of another colour or pattern."
)
NOT_SAME = (
    "the things are NOT the same from episode to episode: the object's letter, size, colour, weight\n"
    "and surface, where it lies and how it is turned, and the marked area's place, colour and pattern all vary, and so does how\n"
    "slippery the table is. The table looks the same in every episode."
)


def system(text, limit_s=TIME_LIMIT_S):
    """A session's whole instruction text, for push_object (its interface part is adapted by interface() already): the
    sentence that says the things are the same in every episode, and the practice-world document's episode length."""
    text = _swap(text, [(SAME_THINGS, NOT_SAME)], strict=True)
    return _swap(
        text, [("the episode's 40 s", f"the episode's {limit_s:.0f} s")], strict=False
    )  # (only conditions that are given the practice-world document)
