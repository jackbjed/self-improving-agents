"""The task: its text (the same for every condition, and what the evaluator tests), its episode
length, and how the final out-of-distribution test scenes are made from in-distribution ones.

The text is RoboDojo's public text of sweep_blocks (task/RoboDojo/tasks/sweep_blocks.py: its
detailed instruction and its scoring), with "brush" throughout (RoboDojo also says broom); its first
line ("Pick up the broom, hand it over to the right hand, then use the dustpan to sweep the
blocks.") replaced, because it imposes a hand-over that the judge does not test; followed by the
no-gripping rule, the judge's conditions in plain words with their tolerances, and what varies."""

TEXT = """Use the brush and dustpan to sweep all three blocks into the dustpan.

Use the brush and dustpan to sweep all target objects from the tabletop into the dustpan. Avoid pushing objects outside the pan or toward the table edge, and check for objects left in their original positions, scattered nearby, or stopped at the pan entrance. Continue until every target object is completely inside and remains contained. At completion, the dustpan must be more than 10 cm to the left of the brush along the world x-axis, measured between their object origins. Finish with the dustpan level on the table and positioned to the left of the brush, then fully open both grippers and return both arms to their initial poses.

Scoring:
- 0: The blocks are not fully swept into the dustpan.
- 100: The dustpan is positioned left of the brush, stably placed upright on the table, all blocks are inside the dustpan, and the robot returns to origin.

The blocks are to be SWEPT into the dustpan: a block must not be picked up. An episode in which a block is gripped at any time (held between the two fingers of a gripper; a push is not a grip) is a failure.

The episode succeeds as soon as all of this holds at once: every block is inside the dustpan (seen from above, its centre is over the dustpan's floor, behind the front lip); the dustpan is level (tilted by less than 5 degrees) and on the table (not more than 10 mm above where it started); the brush's origin (the middle of its length) is more than 100 mm further along +x than the dustpan's origin (the middle of the dustpan); both arms are back at their start poses (each hand within 150 mm of where it started along every axis, and turned by less than 20 degrees from how it started); both grippers are open (more than 70 mm between the fingers); and no block has been gripped so far in the episode.

What varies between episodes: where the dustpan, the brush and the blocks lie on the table and how they are turned, their colours, and the table's colour or pattern. The things themselves (their shapes, sizes, weights, surfaces) and the number of blocks (3) are the same in every episode."""  # noqa: E501

EPISODE_S = 40.0

# The final out-of-distribution splits, each one kind of change of in-distribution scenes: other
# tables (looks never used in development), cubes 1.3 times larger, cubes 3 times heavier and half
# as rough on a slippery table, and the arrangement mirrored left-right (the brush on the right, the
# dustpan's mouth towards -x).
OOD = dict(
    ood_appearance=dict(looks="ood"),
    ood_dimensions=dict(cube_scale=1.3),
    ood_physics=dict(cube_mass_scale=3.0, cube_friction_scale=0.5, table_friction=0.4),
    ood_mirrored=dict(mirror=True),
)
