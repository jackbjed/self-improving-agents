# Practice world for "push the letter onto the marked letter": notes

The final world is `world.py`, saved as **w17**. It was checked with validate_world on 4 seeds (18 to 21). Earlier
versions of the same design passed on seeds 1 to 17. Every check loaded, settled and answered the interface check.

## What one scene is

- **The table.** It is the harness's tabletop at z = 0, coloured [0.46, 0.225, 0.105]. On top of it lies a fixed
  wood-like grain: about 60 visual film bands along x, 3 to 45 mm wide, each with a slightly different brown tone.
  The grain is the same in every episode and touches nothing. The target's table shows a real wood texture; the bands
  are only a stand-in so that perception is not tried on a flat-coloured table.
- **The object** (body `w_obj_<letter>_<H*10>_<W*10>_<stroke*10>_<thick*10>_m<grams>_f<friction*1000>`). It is one
  loose, rigid, flat letter. Its frame's origin is the centre of the letter's bounding box, and its bottom face is at
  body z = 0.
  - Letters: T (weighted about 23 %, since that is the letter seen in the target look), L, E, F, H, U, Z, N, C, O, P,
    A, Y, X. They are block-style shapes. O, P and A have holes that a finger fits into.
  - Size: the larger of width and height is 100 to 150 mm, with a per-letter aspect ratio. The stroke is 0.20 to
    0.27 of the height (0.18 to 0.23 for E), at least 18 mm. Thickness is 15 to 40 mm.
  - Mass: drawn as a density between 250 and 6000 kg/m3 (log-uniform), which gives 0.03 to 1.5 kg (clipped).
  - Friction: an effective object-to-table friction, log-uniform over 0.03 to 1.0. Both the table and the object get
    this value, because MuJoCo takes the larger of the two while the target takes their mean. About a third of the
    scenes are below 0.1, which is very slippery: a push at 25 cm/s slides on for about 10 cm or more. Contacts are
    condim 3, with no torsional friction.
  - Colour: a random hue, saturation and value, sometimes white, grey or black. It is kept at least 0.22 (RGB
    distance) from the table colour.
- **The mark** (body `w_mark`, a fixed visual film 0.6 mm above the table, i.e. 0.4 mm above the grain). It has the
  same letter and size as the object. Its colour differs from the object's by at least 0.3 (RGB distance). Its style
  is one of:
  - solid (34 %)
  - stripes (18 %), checks (16 %) or dots (14 %), with a period of 12 to 26 mm, any angle, and a second colour that
    is white, black, a lighter shade or another hue
  - outlined (18 %): a band 3.5 to 8 mm wide inside the boundary and around the holes, with the table showing inside
- **Where things lie.** The object's centre and the mark's centre are drawn independently in x from -370 to 370 and
  y from -290 to 70 mm. A pose is kept only if the letter stays within y from -335 to 140 and |x| ≤ 430, and its
  centre is within 440 mm of the nearer arm base. The two must be at most 520 mm apart and must not overlap (even
  with both grown by 8 mm). The object's yaw is uniform. The mark's yaw is the object's plus a turn: in half the
  scenes within ±70°, in the other half anywhere in ±180°. The object and the mark can be on opposite sides of the
  table, which needs the two arms in turn. The object can start under a gripper in the head view (seeds 3 and 21).

## What I measured from the look

I back-projected head-camera pixels onto the table and the object's top face. I then rebuilt the look in the
practice simulator (CALIB switch, w0 and w10): both Ts land within a few pixels of the target's.

- **Object:** a salmon T, about 120 mm wide and 130 mm tall, stroke about 30 mm. Its centre is near (-65, -133) mm.
  The depth at one pixel on it is 618 mm against 643 mm for the table there, which puts its top at about 22 mm. The
  side face seen in the image might suggest 25 to 30 mm.
- **Mark:** an orange T of the same size, centre near (-233, -237) mm, turned about 25° from the object, so the two
  are about 200 mm apart. It has no depth signature, so it is flat.
- **Lighting:** the practice renderer lights surfaces about 1.3 to 1.5 times brighter than the target. An RGB that
  looks wood-brown in the target renders bright orange here, which is why the table colour is darker than the
  target's pixels. Object and mark colours will also look lighter here than an identical RGB would in the target.

## What I found about the simulator and harness (this cost several checks)

1. **Triangulation of outlines.** The harness cuts an outline into triangles by ear clipping. It goes wrong when a
   vertex lies exactly on the line of another edge, which block letters do all the time; the H failed with "pieces
   cover 11614.3 of 10610.7 mm²". `fmt_pts` therefore shifts every vertex by a deterministic 0.03 to 0.05 mm. The
   marks use this, and so do the table bands.
2. **Contacts of a flat object.** With one outline geom, a letter becomes a few long triangles touching the table at
   one point each. A heavy L on friction 0.03 then crept by itself at about 1.5 mm/s, and stiffer contacts did not
   help. Adding vertices along the edges stopped the creep but produced sliver triangles. The object is therefore
   built as a union of convex cells of at most 22 mm (`build_object`): rectangles, parallelograms and ring sectors
   cut into a grid, one outline geom each. In a gallery on friction 0.03, light (30 g) and heavy (1.5 kg) letters
   stayed in place to 0.1 mm.
3. **Size limit.** A world may hold at most 60 bodies and 240 geoms, counted before triangulation. A scene uses at
   most about 64 object cells + about 60 grain bands + 1 or 2 mark geoms.
4. **Speed at rest.** A light object at rest reads 0.1 to 1.4 mm/s. In one scene (seed 11, a 70 g T at
   (65, -179)) it reads 9.8 mm/s without moving. Copies of that T elsewhere, and a grid of 12 of them over the
   reachable table, read about 1 mm/s, so there is no bad region of the table and I left it as is. It is still under
   the task's 10 mm/s at-rest limit.
5. **Friction.** MuJoCo takes the larger of two touching surfaces' frictions; the target takes their mean (see
   above). Finger against object is max(0.5, object friction) here.

## The world's own check, success()

It is a self-check from the true state. The practice episode ends as soon as it holds. It is not the target's judge.

- **What it checks:** at least 90 % of the mark covered (sampled every 2.5 mm, yaw only); tilt under 3°; speed under
  10 mm/s; both grippers open more than 70 mm; the robot not touching the object; each arm within 150 mm and 20° of
  its start; and never gripped (`state.held`), never lifted (lowest point above 5 mm) and never pressed from above,
  at any time so far.
- **Not checked:** angular speed (not available), and the target's requirement that everything has held for 1
  second.
- **"Pressed from above" is a rough guess.** It is flagged only when the robot touches the object while a nearly
  closed gripper (under 20 mm) has its tool point above the top face and over the letter. With an open gripper it
  cannot tell, because one finger may push a side while the tool point hovers. A practice success therefore does not
  prove there was no top contact.
- **Memory between calls.** The never-gripped, never-lifted and never-pressed flags are kept in module memory. They
  reset when the object and both arms are at their starts.
- **Checked:** with the object placed exactly on its mark (ON_MARK switch, w7), success() gives coverage 1.0 and
  ok = true for a P and a U. That test leaves both at the same yaw, so a wrong yaw sign would cancel out. The yaw
  convention itself rests on docs/worlds.md ("rot() columns are the body's axes").

## What I could not tell (assumptions)

- **Letters.** Only a T is seen. The set of letters, the font (I use block letters with straight or round strokes),
  the stroke proportions, and whether curved letters or holes occur in the target are guesses.
- **Mass and friction.** The object's true mass and its and the table's friction are unknown. The ranges come from
  the task's words: "light or heavy", "grippy to very slippery".
- **Contact behaviour.** The target is not MuJoCo-like (it takes the mean of frictions), so contact softness,
  sliding and turning after a push, and torsional friction may all differ. Practise with margins.
- **Mark patterns.** I did not see any pattern in the target (its mark is solid). Patterns and outline widths are
  guesses from the task's text.
- **Pose distributions.** Where the object and mark lie and how they are turned are guesses around the one example
  (the target's pair is 200 mm apart, about 25° apart, left of centre and near the robot). Rotations of up to 180°
  are included.
- **The table.** The target's wood texture is only approximated by bands. The target also shows finer grain and
  noise.

## Hints for whoever practises here

- The mark has no depth (0.6 mm here, 0 in the target): find it in colour only. The object stands 15 to 40 mm
  above the table in depth.
- Colours are random and can be close to the table's brown or to each other: do not key on exact colours.
- H, N, O, X and Z are the same when turned 180°. U and C are mirror-symmetric. Pick the nearer equivalent
  orientation.
- On slippery scenes the object keeps sliding after a push. Light objects (30 g) need well under the 4 N that stops
  a stop_on_contact move, so such a move will not feel them.
- An open 88 mm gripper over a 20 to 40 mm stroke can easily grip it by accident: never close the fingers around a
  stroke.

## Test switches in world.py (all off in w17)

- `CALIB`: the measured look scene.
- `ON_MARK`: start the object on its mark.
- `GALLERY = 1`: 8 cell-built letters, light and heavy, on friction 0.03.
- `GALLERY = 2`: this seed's scene plus 3 far copies of its object.
- `GALLERY = 3`: a grid of 12 light Ts at rest.
- `letters_new.txt` is a leftover scratch file (its code is in world.py) and can be ignored.
