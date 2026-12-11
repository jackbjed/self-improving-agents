"""The variation of push_object, as numbers: the DEVELOPMENT distribution (the development panel, the held-out
in-distribution set and the initial observation are drawn from it) and the out-of-distribution suites, each of which
leaves that distribution in ONE named way per scene.

Lengths in mm, angles in degrees, densities in kg/m3. Frictions are the simulator's coefficients (static = dynamic) of
the object's and of the table's surface; how the two combine is the simulator's business (PhysX, the target: their MEAN;
MuJoCo, the practice simulator: the LARGER of the two; see env.py).

None of these numbers is given to an agent: the agent-facing texts (texts.py) describe the variation in words only."""

from __future__ import annotations

# ---------------------------------------------------------------- the development distribution
LETTERS = ("T", "L", "U", "H", "A", "E")
OBJECT = dict(
    height=(
        100.0,
        140.0,
    ),  # the letter's height; its width and stroke follow (letters.ASPECT, letters.STROKE)
    aspect_jitter=(0.92, 1.08),
    stroke_jitter=(0.90, 1.10),
    thick=(20.0, 30.0),
    density=(300.0, 1300.0),
)  # drawn log-uniformly; the mass is area x thickness x density
# two friction classes; a scene is of ONE class (object and table alike)
FRICTION = dict(
    grippy=dict(object=(0.30, 1.00), table=(0.30, 1.00)),  # the object stops where the pusher stops
    slippery=dict(
        object=(0.05, 0.12),
        table=(0.05, 0.12),
        # drawn log-uniformly: the object runs on after a FAST push (8 to 36 mm measured), not after a
        # slow one
    ),
)
SLIPPERY_SHARE = (
    1.0 / 3.0
)  # of the scenes of a development-distribution set (make_splits.py assigns the classes in turn)
PLACE = dict(
    x=(-600.0, 600.0), y=(-420.0, 100.0)
)  # where an object's or an area's centre is drawn (the rules decide what stays)
PLACE_SLIPPERY = dict(
    x=(-240.0, 240.0), y=(-420.0, -40.0)
)  # ... below scene_gen.BRAKE_BELOW (0.0: never): where both arms reach
PUSH = dict(
    distance=(80.0, 320.0), turn=(0.0, 100.0)
)  # centre to centre; the smallest turn to a pose that looks like the area's (either sense)
START_COVER_MAX = 0.35  # the share of the area the object covers at the start, at most
LOOK = dict(
    patterns=("solid", "stripes", "checks", "dots", "outline"),
    colours=("red", "green", "blue", "yellow", "purple", "orange"),
    period=(12.0, 24.0),
    angle=(0.0, 180.0),
)
OBJECT_COLOURS = ("grey", "dark", "light", "teal", "maroon", "navy", "olive", "salmon")
COLOUR_APART = (
    0.35  # the object's colour from both of the area's colours (distance in RGB, 0..1 a channel)
)

# the bins that the "combinations" suite is defined on (each bin is familiar from development; some PAIRS are withheld)
BINS = dict(large=130.0, dense=1000.0, long=260.0, big_turn=75.0)
WITHHELD = dict(  # never drawn in development; the combinations suite draws only these
    mixed_friction="a slippery object on a grippy table, or a grippy object on a slippery table (development: both of one class)",
    large_dense="a large letter (height >= 130) of a dense material (density >= 1000)",
    long_big_turn="a long push (>= 260) that also needs a big turn (>= 75 degrees)",
    letter_pattern="a letter with a pattern it never has in development: T with dots, A with checks, U with outline, H with stripes",
)
LETTER_PATTERN = (("T", "dots"), ("A", "checks"), ("U", "outline"), ("H", "stripes"))

# ---------------------------------------------------------------- the out-of-distribution suites each scene is a development draw with ONE factor redrawn from outside the development range (its
# "shift" is recorded
# in the scene); a factor's ranges are pairs: below and above the development range
OOD = dict(
    geometry=dict(
        letter=dict(letters=("F", "C", "V", "S", "O")),  # unseen letters, development sizes
        size=dict(height=((70.0, 88.0), (155.0, 185.0))),  # development letters, smaller or larger
        thickness=dict(thick=((12.0, 16.0), (36.0, 45.0))),  # flatter or taller
    ),
    spatial=dict(
        far=dict(distance=(340.0, 520.0)),  # longer pushes
        turn=dict(
            turn=(130.0, 180.0)
        ),  # larger turns (letters that look the same after half a turn cannot have one: not drawn)
    ),
    dynamics=dict(
        object_density=dict(density=((80.0, 180.0), (2200.0, 4000.0))),
        friction_between=dict(
            object=(0.15, 0.25), table=(0.15, 0.25)
        ),  # the gap between development's two classes
        object_friction_high=dict(object=(1.30, 1.90)),  # on a grippy development table
        table_friction_high=dict(table=(1.30, 1.90)),  # under a grippy development object
    ),
    appearance=dict(
        colour=dict(
            colours=("cyan", "pink", "white", "black", "lime")
        ),  # unseen colours, development patterns
        pattern=dict(
            patterns=("hatch", "rings", "gradient", "zigzag")
        ),  # unseen patterns, development colours
    ),
    combinations={k: {} for k in WITHHELD},
    # RELAY (evaluation only): scenes NO single arm can do. Where the object starts only one arm can work it, where the area
    # is only the other can; the first pushes it to where both can work, the second takes it on to the area. The start and
    # the area are further apart than in any development scene (and up to further than in the spatial suite's "far").
    relay=dict(
        left_to_right=dict(distance=(340.0, 640.0), order=("left", "right")),
        right_to_left=dict(distance=(340.0, 640.0), order=("right", "left")),
    ),
)
SUITES = ("geometry", "spatial", "dynamics", "appearance", "combinations", "relay")
RELAY_SHIFTS = tuple(OOD["relay"])

# ---------------------------------------------------------------- what a scene must meet (scene_gen.check, scene_gen.settles)
RULES = dict(
    edge_mm=30.0,  # the object and the area this far inside the table's edge
    image_margin_px=12,  # ... and inside the head camera's picture by this margin
    # at most this share of the object, and of the area, behind the arms in the head camera's first picture
    hidden_max=0.20,
    # REACH: a closed gripper used as a pad needs this much room around a footprint
    pad_margin_mm=45.0,
    path_samples=9,  # ... at this many poses from the start to the area (see scene_gen.reach_rules)
    settle_mm=2.0,
    settle_tilt_deg=2.0,
    settle_mm_s=3.0,  # after the simulator has let the scene settle
)
SPLITS = dict(
    initial_observation=1,
    dev=10,
    heldout_id=30,
    ood_geometry=20,
    ood_spatial=20,
    ood_dynamics=20,
    ood_appearance=20,
    ood_combinations=20,
    ood_relay=20,
)
# (the sets' seeds are not here: make_splits.py draws them once, at random, into PRIVATE_seeds.json)
