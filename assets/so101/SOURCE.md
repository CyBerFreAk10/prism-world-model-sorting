# SO-101 model provenance

- Source: https://github.com/TheRobotStudio/SO-ARM100 , folder `Simulation/SO101`
- Commit: 141aea7bcac2744d92998e30268c413202a56f96 (fetched 2026-12-11)
- Files: `so101_new_calib.xml` (unmodified) + `assets/*.stl` (unmodified). Licence: Apache-2.0 (LICENSE).
- Why this one: it loads cleanly in MuJoCo 4.1.0 (6 joints, 6 position actuators), so the
  mujoco_playground fallback was not needed.

## Changes applied at load time (prism/env/scene.py, the file itself is untouched)
- Jaw collision: the fixed jaw is part of the `wrist_roll_follower` mesh, whose convex hull
  fills the space between the jaws (fixed/moving hulls overlap by ~2 cm at every opening),
  so a cube can't sit between the fingers. Those two hull collisions are disabled and
  replaced with two box finger pads sized from the mesh vertices. (A wrist-housing box was
  tried first and removed: it over-approximated the tapered part and collided with the shoulder
  on grasps close to the base. The servo-motor hull above it stays active.)
- Finger pads and cubes get higher friction, condim=4 and stiffer solref/solimp
  (configs/env.yaml: contact). Grasping is real contact-based; there is no weld assist.
