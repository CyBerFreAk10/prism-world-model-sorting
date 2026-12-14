# Usage: source activate.sh
# Clears ROS's PYTHONPATH and AMENT_PREFIX_PATH so ROS packages can't leak into the venv, then activates it.
unset PYTHONPATH AMENT_PREFIX_PATH
source "$(dirname "${BASH_SOURCE[0]}")/.venv/bin/activate"
# Headless offscreen rendering via EGL on the NVIDIA GPU (viewer scripts override this).
export MUJOCO_GL="${MUJOCO_GL:-egl}"
