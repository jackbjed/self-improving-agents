# Practice world for "push the letter-shaped object onto the marked area of the same letter"

Final world: **w9** (`world.py`, all test flags off: `CALIB`, `TESTCMP`, `TESTALL`, `TESTONMARK`).
w0/w1 are calibration replicas of the given look, w3/w4/w6/w7/w8 are test-only versions: do not practise in them.

## What the given look shows (target) and how it was measured
- Object: a **block T**, salmon/pink (appears about RGB 245,155,135 in the head image), lying flat.
  From the head depth grid its top face is **~21 mm** above the table. Mark: an **orange solid T**
  (no depth relief), same size.
- Size: back-projecting the head image (pinhole, fx 288.1, fy 336.5, pose from the depth file) gives a T of
  about **125 x 125 mm with ~30 mm strokes**. Checked by rendering a replica (w0/w1): with T 125 x 125, stroke 30,
  thick 21, object (bbox centre) at (-64, -130) turned 166 deg and mark at (-233, -238) turned -166 deg
  (the T's top bar towards the robot in both), the practice head render overlays the look within a few pixels.
- So in the look, the object is ~190 mm from the mark, both on the left half, turned ~28 deg apart.
- Table: a wood texture (reddish brown, ~165,80,40 in the image, horizontal grain), plain light-grey background.

## What the world draws (per seed)
- Letter: uniform from **T L E F H I U C Z N Y V X P O A** (block letters; P, O, A have holes, a finger can
  enter O's and P's holes; A's hole is small). The target's letter set and font are unknown: only a T was seen.
- Size: max(width, height) 100-145 mm; width/height per letter (e.g. T 0.85-1.1, L/E/F ~0.62-0.82, A 1.0-1.15);
  stroke 0.18-0.27 x height, clipped to 22-40 mm. Thickness **15-35 mm** (target T: 21).
- Mass: log-uniform **40 g - 1 kg** (not measurable from a look; "light or heavy").
- Friction: each of table and object underside is drawn (35 %: very slippery 0.02-0.12, else 0.25-1.0) and the
  scene uses their **mean** (the target averages frictions; MuJoCo takes the max), so both the table and the
  object are given that mean. About 1 scene in 8 has mu <= 0.12 (object keeps sliding after a push).
- Colours: object and mark from a 14-colour palette (always clearly different), +-0.05 jitter.
  Colours are written x0.72 because the practice renderer lights ~1.4x brighter than the target's: this makes
  them APPEAR like the target's (verified on the replica: salmon object, orange mark look as in the look).
- Mark pattern: solid (1/3), stripes, checks, dots (second colour white / near-black / another colour,
  period 14-24 mm, any angle), outline band 4-7 mm wide (inside bare table, or filled with a third colour).
- Poses: mark centre x in [-420, 420], y in [-260, 60]; object at 0.8 x size .. 400 mm from the mark in any
  direction; relative turn uniform (10 % of scenes within +-14 deg). Every outline vertex must be within
  540 mm of the nearer arm base, y in [-320, 120], |x| <= 560; the object starts covering < 15 % of the mark.
  Some scenes put the object or mark in the table region that the **start-pose grippers hide from the head
  camera** (about |x| 300-550, y -255..-105): move the arms away before looking.

## Body names (true state in the logs)
- `w_obj_<L>_<W10>_<H10>_<S10>_<T10>`: the object (tenths of mm: width, height, stroke, thickness). Origin = area
  centroid of the letter, at mid-thickness (z = T/2 when resting).
- `w_mark_<L>_<W10>_<H10>_<S10>`: the mark (origin = the same centroid); `w_marktop` its pattern layer.
- `w_info_mu<mu x 1000>_g<grams>_<pattern>`: no geometry; tells the hidden friction, mass and pattern.
- Letter axes: +y of the body is the letter's top (T: the bar side).

## The world's success() (self-check, from the true state)
Coverage of the mark by the object, rasterised at 0.5 mm, >= 0.95; tilt < 3 deg; speed < 10 mm/s; no robot
contact; both openings > 70 mm; both hands within 150 mm per axis and 20 deg of start; never gripped
(`state.held`) and never lifted (lowest point > 5 mm). Checked: the object placed 1 mm and 1 deg off its mark
(a thin P) gives coverage 0.967: **the 95 % criterion needs roughly 1-2 mm / 1-2 deg accuracy** for thin letters.
Differences from the target's judge:
- practice success is instantaneous; the target needs everything to hold for **1 s** (the program may end with
  ~1.5 s of robot.wait after homing; the target also watches 2 s after the program returns);
- no check of angular speed (< 20 deg/s) and **no check of "pressed from above"** (any touch on the top face
  fails in the target: practise pushing only on side faces, fingertips below the top face);
- symmetric letters (H, I, O, X, N, Z...) count when covered in any symmetric orientation (pure geometry, as the
  target's "covers 95 % seen from above" also implies).

## Simulator facts learned here (practice harness)
- A world may hold at most **60 bodies and 240 geoms** (counted as written in the XML).
- An object given as ONE non-convex outline geom (e.g. a V) was cut by the harness into long thin triangles and
  **crept by itself at ~3 mm/s**. The object is therefore built from the letter's convex parts sliced into pieces
  <= 40 mm (6-22 outline geoms); all 16 letters settle with no drift (checked all at once in w6).
  Side faces show faint dotted seams at piece joints (cosmetic).
- The harness's own mark patterns once produced a degenerate sliver piece that MuJoCo refused (X with
  stripes). Marks are therefore built from my own convex pieces (base layer + second-colour layer 0.3 mm
  higher), slivers dropped; the pattern is coarsened if the geom budget would be exceeded.
- A visual-only sheet 0.1 mm above the table (to imitate wood grain) gave shadow/z-fighting speckle: dropped.
  The practice table is a **plain brown** (no grain) — the target's is textured wood.

## What I could not tell / assumptions
- Mass, friction (table, object, finger-object), restitution: not visible; ranges above are guesses.
  Finger-object friction in practice is max(0.5, mu) (target: probably the mean of 0.5 and the object's).
- Which letters/fonts, size range, thickness range and colour/pattern set the target uses: only one T seen.
- Whether the target ever places things behind the start-pose grippers (here it happens sometimes).
- Lighting: the practice renderer is brighter and its shadows differ; colours were compensated, shading not.
