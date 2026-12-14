# PRISM: world-model-based robotic sorting (MuJoCo simulation MVP)

![Randomised scenes](results/phase1/random_scenes.png)

*12 randomised scenes: layout, lighting, table texture, robot base position and difficulty (cluster, bin edge, occluded).*


An SO-101 arm sorts red/green/blue cubes into matching bins. Each control cycle runs observe, then
propose candidate action chunks (ACT), then predict outcomes (learned world model), then score and pick,
then execute the first k steps. The core experiment is an ablation: the same proposer with and without
the world model.

> Work in progress: built phase by phase. Setup, reproduction commands for every table, and the
> architecture diagram arrive in Phase 8. Results so far are in `results/phase*/`.

## Setup (current)
```bash
python3 -m venv .venv && source activate.sh      # activate.sh clears ROS's PYTHONPATH / AMENT_PREFIX_PATH
pip install -r requirements.lock
python scripts/gpu_smoke.py                       # real CUDA check (conv backward + matmul)
pytest -q
```

## Live demo (current: scripted expert + live perception)
```bash
source activate.sh
python scripts/demo_live.py --seed 1                                   # clean sort, ~25 s
python scripts/demo_live.py --mode layout --seed 3                     # bins shuffled (B-G-R), ~17 s
python scripts/demo_live.py --mode combined --difficulty cluster --seed 3   # lighting+texture+base, tight cluster
python scripts/demo_live.py --mistakes --seed 0                        # slip + early release, then recovery, ~37 s
python scripts/demo_live.py --mode lighting --difficulty occluded --seed 1  # cube hidden under the arm at start
```
All five seeds were checked to finish 3/3. `--speed 0.5` gives slow motion. Rendering uses the display GPU
(GLFW), not CUDA. Pre-recorded fallbacks: `results/ppt_assets/anim_*.gif`.

## Known limitations

### Simulation
- **Finger-pad collision geometry (sim-specific fix).** The official SO-101 MJCF's jaw convex hulls
  overlap by about 2 cm, so a cube can't sit between the fingers. They are replaced at load time with box
  finger pads sized from the mesh. Grasp poses where the arm would collide with itself are rejected.
  See `assets/so101/SOURCE.md`.
- **Wrist reach.** The 5-DOF wrist can't point straight down at hover height everywhere, so carry and
  release poses tilt by up to 0.8 rad.

### Scripted expert
- **Rotated cube against a bin wall.** A cube rotated 20-65 deg within 5-10 mm of a bin wall can't be
  pinched top-down, because the open jaw lands on the wall. Expert grasp success there is 86%; a push or
  regrasp would be needed.

### Perception (Phase 3)
1. **Robot base pose is a calibration input**, not estimated from the image. It's treated like a real
   hand-eye calibration redone after the robot is moved. The "base relocation" trials therefore assume
   the arm is recalibrated after relocation.
2. **Tilted cubes.** With a single overhead camera, a cube resting tilted against a wall has its top face
   3-12 mm above the calibrated plane, so its xy estimate is biased by a few mm.
3. **Partly visible cubes** (5-50% of the footprint visible) are detected about 70% of the time. When
   they aren't, the cube is flagged `visible = False` and its last full-view position is reported
   (median error 2.3 mm), rather than a guessed position.
