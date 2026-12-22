[Back to README](../../README.md) · [Documentation index](../README.md)

# DriveMind — MetaDrive Environment Research Notes (archived)

> **Archived historical research notes (last updated 2026-11-21).** Retained
> for provenance only; some descriptions predate the implemented v2–v5
> pipeline. See the [README](../../README.md) and
> [`ppo_v5_pure_rl.md`](../ppo_v5_pure_rl.md) for the current implementation.

**Last updated:** 2026-11-21\
**Scope:** Findings collected so far while developing Member 1's
Simulation & Environment component.\
**Status:** MetaDrive installation and basic environment interaction are
verified. RGB camera configuration has been traced through the source
code and official tests, but the project's own RGB runtime test has not
yet been executed.

------------------------------------------------------------------------

## 1. Project objective and experimental direction

DriveMind is a software-only autonomous-driving research project using
MetaDrive, Computer Vision (CV), and Deep Reinforcement Learning (DRL).

The intended pipeline is:

``` text
MetaDrive simulator
        |
        v
Vehicle-mounted RGB camera
        |
        v
Image preprocessing
        |
        v
CNN feature extractor
        |
        v
RL policy
        |
        v
Steering / throttle-brake action
        |
        v
Vehicle in MetaDrive
```

### Research focus

The main research theme is **generalization to unseen maps and
scenarios**.

The planned algorithm comparison includes:

-   PPO
-   SAC
-   TD3
-   DQN

Important methodological distinction:

-   PPO, SAC, and TD3 use continuous actions in the planned setup.
-   DQN requires a discrete action space. A proposed mapping is 9
    actions: steering `{left, straight, right}` × longitudinal control
    `{brake, neutral, accelerate}`.
-   This difference must be disclosed in the methodology. DQN will not
    be using the same action representation as the continuous-control
    algorithms.

### Fair-comparison principles

For the vision-based comparison:

-   Use the same RGB image source and preprocessing.
-   Use the same CNN architecture where technically possible.
-   Keep environment dynamics, reward definition, and evaluation
    protocol consistent.
-   Algorithm-specific hyperparameters may differ.
-   Use separate training, validation, and held-out test maps/scenarios.
-   Do not use held-out test maps for training or hyperparameter tuning.
-   Report multiple random seeds and mean ± standard deviation.

Suggested metrics:

-   Success rate
-   Collision rate
-   Off-road rate
-   Average episode reward
-   Episode length
-   Training time
-   Inference speed
-   Generalization gap between familiar and unseen scenarios

**Observation policy:** For the core vision-only experiment, the policy
should receive RGB images rather than privileged simulator state such as
exact vehicle coordinates, nearby vehicle coordinates, or lane geometry.
If speed or waypoint data is added later, treat it as a separate,
explicitly documented multi-input experiment.

------------------------------------------------------------------------

## 2. Team responsibilities

The current four-person division is:

### Member 1 --- Simulation & Environment (project owner of this component)

-   Understand MetaDrive's environment, sensors, observations, and
    action interface.
-   Build the Gymnasium environment wrapper.
-   Configure roads, maps, traffic, and scenarios.
-   Define and document reward behavior.
-   Configure terminal conditions: collision, off-road, success, and
    timeout.
-   Establish deterministic scenario/seed handling.
-   Support both continuous and discrete action modes.
-   Test and document the environment interface.

### Member 2 --- Computer Vision & CNN

-   Extract RGB camera frames.
-   Implement preprocessing and resizing/normalization.
-   Decide whether frame stacking is needed.
-   Build the PyTorch CNN feature extractor.
-   Integrate the extractor with Stable-Baselines3 (SB3).
-   Test tensor dimensions and gradient flow.
-   Provide a shared vision pipeline for the algorithms.

### Member 3 --- PPO & SAC

-   Implement PPO and SAC using the shared CNN.
-   Configure training scripts and algorithm hyperparameters.
-   Save/load checkpoints.
-   Log metrics, preferably with TensorBoard.

### Member 4 --- DQN & TD3, with evaluation integration

-   Implement DQN with discrete actions.
-   Implement TD3 with continuous actions.
-   Configure training/checkpointing and tests.
-   Coordinate integration with the shared evaluation protocol.

------------------------------------------------------------------------

## 3. Development environment

### Operating environment

-   OS environment: WSL Ubuntu 26.04 LTS
-   Shell user/host shown in terminal: `mogzz@Elmogy`
-   Project root:

``` text
/mnt/d/programming/Projects/Autonomous_Vehicles/DriveMind
```

-   MetaDrive source checkout:

``` text
DriveMind/metadrive
```

-   Python: 3.10.22
-   Virtual environment:

``` text
DriveMind/.venv
```

-   `uv`: 0.13.9 at `/home/mogzz/.local/bin/uv`
-   Gymnasium: 1.4.0
-   pygame: 2.6.1
-   MetaDrive: 0.4.3, installed from the local checkout
-   Distribution/package metadata name: `metadrive-simulator`

### Activate the environment

``` bash
cd /mnt/d/programming/Projects/Autonomous_Vehicles/DriveMind
source .venv/bin/activate
```

### Correct MetaDrive import

This import failed in the current installation:

``` python
from metadrive import MetaDriveEnv
```

Use this import instead:

``` python
from metadrive.envs.metadrive_env import MetaDriveEnv
```

`import metadrive; print(metadrive.__file__)` returned `None` because
`metadrive` is a namespace package in this installation.

To check the installed distribution version:

``` bash
python -c "from importlib.metadata import version; print(version('metadrive-simulator'))"
```

### GPU / rendering notes

-   The machine has an NVIDIA RTX 3050 Laptop GPU with 6 GB VRAM.
-   The GPU is visible in WSL.
-   `GALLIUM_DRIVER=d3d12 glxinfo -B` previously reported hardware
    acceleration and the RTX 3050.
-   MetaDrive's OpenGL rendering path and PyTorch CUDA training are
    separate concerns. Hardware-accelerated rendering does not by itself
    prove that PyTorch is using CUDA.
-   `GALLIUM_DRIVER=d3d12` may need to be set in each shell unless
    persisted in the shell environment or virtual-environment activation
    script. Persistence has not been confirmed.
-   MetaDrive has been tested in no-render mode. RGB image observations
    require offscreen rendering even if no visible window is opened.

------------------------------------------------------------------------

## 4. Existing project files

At the time of inspection, the project root contained:

``` text
./.gitignore
./README.md
./run_simulation.py
./test_environment.py
./test_metadrive.py
```

There was no `environment/` module folder yet.

Notes:

-   `test_environment.py` contained only commented-out test code at the
    time of inspection.
-   A previous generated `run_simulation.py` was accidentally a script
    containing another script as a triple-quoted string and writing it
    to `/mnt/data/run_simulation.py`.
-   A replacement script was proposed, but successful
    replacement/execution was not confirmed.
-   That proposed script used the incorrect
    `from metadrive import MetaDriveEnv` import and would need the
    direct import shown above.
-   Prefer saving multi-line Python into a `.py` file and running it. If
    using a heredoc, paste the entire block at once, beginning with
    `python - <<'PY'` and ending with `PY`; do not paste Python
    statements individually into Bash.

------------------------------------------------------------------------

## 5. Verified baseline MetaDrive environment

A basic environment test was successfully run with:

``` python
from metadrive.envs.metadrive_env import MetaDriveEnv

env = MetaDriveEnv({
    "use_render": False,
    "num_scenarios": 10,
    "traffic_density": 0.1,
})

try:
    obs, info = env.reset(seed=0)

    print(type(obs))
    print(getattr(obs, "shape", None))
    print(env.observation_space)

    print(env.action_space)
    print(env.action_space.shape)
    print(env.action_space.low, env.action_space.high)

    print(info)

    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

finally:
    env.close()
```

### Verified observation and action interface

The baseline non-image observation was:

``` text
Type: numpy.ndarray
Shape: (259,)
Observation space: Box(-0.0, 1.0, (259,), float32)
```

This is a vector observation from MetaDrive's non-image sensors, not an
RGB image.

The environment reported these sensors:

``` text
lidar
side_detector
lane_line_detector
```

The baseline action space was:

``` text
Box(-1.0, 1.0, (2,), float32)
Shape: (2,)
Low:  [-1. -1.]
High: [ 1.  1.]
```

A sampled action was:

``` text
[0.093045, 0.52111495]
```

The exact semantics/order of the two action dimensions should be
confirmed from MetaDrive's action implementation before documenting them
as steering and throttle/brake. Do not infer the exact mapping solely
from the shape.

The first sampled step returned:

``` text
Reward: 0.0040976125434603865
Terminated: False
Truncated: False
```

The `info` dictionary included items such as:

``` text
action
raw_action
crash_vehicle
crash_object
crash_building
crash_human
crash_sidewalk
out_of_road
arrive_dest
max_step
env_seed
crash
step_reward
route_completion
cost
episode_reward
episode_length
```

### Scenario index versus seed

With `num_scenarios=10`, calling:

``` python
env.reset(seed=42)
```

raised:

``` text
AssertionError: scenario_index (seed) should be in [0:10)
```

In this MetaDrive setup, the `seed` passed to `reset()` is interpreted
as a scenario index and must be within the configured scenario range.
`reset(seed=0)` worked.

The environment's scenario-selection and reproducibility behavior must
be designed deliberately. Do not assume Gymnasium's generic seed
semantics apply unchanged to MetaDrive's scenario environment. The
configuration also exposes `start_seed`; its relationship to scenario
selection should be verified when implementing deterministic evaluation.

------------------------------------------------------------------------

## 6. Reward function findings

The source inspected was:

``` text
metadrive/metadrive/envs/metadrive_env.py
```

Method:

``` python
reward_function(self, vehicle_id: str)
```

The inspected implementation calculates ordinary driving reward using:

1.  Longitudinal progress along the current lane.
2.  Speed relative to the vehicle's maximum speed.
3.  Optionally, a lateral-position factor that reduces reward when the
    vehicle moves away from the lane center.

Conceptually:

``` text
progress_reward =
    driving_reward
    × longitudinal_progress
    × lateral_factor
    × road_direction_sign

speed_reward =
    speed_reward_weight
    × (vehicle_speed / max_speed)
    × road_direction_sign

ordinary_reward = progress_reward + speed_reward
```

When `use_lateral_reward` is enabled, the lateral factor is:

``` text
clip(
    1 - 2 × abs(lateral_position) / current_lane_width,
    0,
    1
)
```

This reduces the progress reward as the vehicle moves away from the lane
center.

### Terminal reward overrides

The implementation then overrides the ordinary reward in this priority
order:

1.  Arrive at destination → `+success_reward`
2.  Out of road → `-out_of_road_penalty`
3.  Crash vehicle → `-crash_vehicle_penalty`
4.  Crash object → `-crash_object_penalty`
5.  Crash sidewalk → `-crash_sidewalk_penalty`

It also records:

-   `step_reward`: the ordinary reward before terminal override.
-   `route_completion`: the vehicle's route completion value.

This distinction matters: the logged `step_reward` may differ from the
reward returned by the environment on a terminal event.

### Reward design implications

-   MetaDrive's existing reward is a reasonable baseline to start from.
-   Do not add reward terms without a clear hypothesis; excessive
    shaping can create reward hacking or distort algorithm comparison.
-   The actual configured numeric values for reward weights and
    penalties have not yet been inspected. Do not assume them.

------------------------------------------------------------------------

## 7. Termination and truncation findings

The inspected method was `done_function()` in MetaDrive's environment
implementation.

It records these event flags:

-   Vehicle collision
-   Object collision
-   Building collision
-   Human collision
-   Sidewalk collision
-   Out of road
-   Success / destination reached
-   Maximum episode step
-   Environment seed

The combined `crash` flag is true for vehicle, object, building,
sidewalk, or human collision.

The inspected logic showed:

-   Destination success terminates the episode.
-   Off-road terminates when `out_of_road_done` is enabled.
-   Vehicle collision terminates when `crash_vehicle_done` is enabled.
-   Object collision terminates when `crash_object_done` is enabled.
-   Building collision terminates unconditionally in the inspected code.
-   Human collision terminates when `crash_human_done` is enabled.
-   Reaching the horizon only sets `done=True` if
    `truncate_as_terminate=True`.

Runtime configuration values were checked and returned:

``` text
horizon: 1000
out_of_road_done: True
crash_vehicle_done: True
crash_object_done: True
crash_human_done: True
truncate_as_terminate: False
```

Therefore, the observed defaults are:

-   Maximum horizon: 1000 steps.
-   Off-road: terminal.
-   Vehicle collision: terminal.
-   Object collision: terminal.
-   Human collision: terminal.
-   Building collision: terminal unconditionally in the inspected
    method.
-   Horizon: not converted to `done=True` by this method when
    `truncate_as_terminate=False`.

**Still to verify:** how this MetaDrive version maps the internal `done`
and `MAX_STEP` flags into Gymnasium's separate `terminated` and
`truncated` outputs. The normal first-step test does not establish
timeout behavior.

------------------------------------------------------------------------

## 8. RGB camera source-code investigation

### 8.1 Relevant files found

The source search identified:

``` text
metadrive/metadrive/component/sensors/base_camera.py
metadrive/metadrive/component/sensors/rgb_camera.py
metadrive/metadrive/engine/core/engine_core.py
metadrive/metadrive/engine/core/image_buffer.py
metadrive/metadrive/engine/engine_utils.py
metadrive/metadrive/envs/base_env.py
metadrive/metadrive/examples/verify_image_observation.py
metadrive/metadrive/examples/drive_in_single_agent_env.py
metadrive/metadrive/tests/test_sensors/test_rgb_cam.py
metadrive/metadrive/tests/test_sensors/test_sensor_creation.py
```

Other tests/examples also configure image observations, including
offscreen rendering and RGB capture scripts.

### 8.2 BaseCamera

The inspected `base_camera.py` source documents that image observation
is enabled with:

``` python
image_observation=True
```

Relevant properties:

``` python
BUFFER_W = 84
BUFFER_H = 84
num_channels = 3
```

The `get_image()` method temporarily reparents the camera to the
vehicle's origin, captures an image, restores its previous
parent/position/orientation, and returns the image.

The method supports:

``` python
mode="bgr"
mode="rgb"
```

For RGB mode, the implementation reverses the final channel axis:

``` python
return img[..., ::-1]
```

This is a channel-order conversion. The exact default image source and
viewpoint still need to be verified at runtime.

### 8.3 RGBCamera

The inspected class is:

``` text
metadrive/metadrive/component/sensors/rgb_camera.py
```

It defines an RGB camera based on `BaseCamera`, with default buffer
dimensions of 84 × 84. Its constructor accepts width and height,
allowing custom resolutions.

The class sets up an RGB camera buffer and configures 8-bit RGB
channels.

### 8.4 Offscreen rendering requirement

The inspected section of:

``` text
metadrive/metadrive/engine/core/engine_core.py
```

showed this logic:

-   If `use_render=True`, MetaDrive expects onscreen rendering mode.
-   If `use_render=False` and `image_observation=True`, it asserts that
    the mode is `RENDER_MODE_OFFSCREEN`.
-   If both are false, it expects `RENDER_MODE_NONE`.

This establishes that RGB image observation can run without displaying a
visible window, but it still requires offscreen rendering.

Conceptual configuration:

``` python
"use_render": False,
"image_observation": True,
```

This differs from the baseline no-render setup:

``` python
"use_render": False,
"image_observation": False,
```

The latter uses no rendering and cannot provide camera images.

------------------------------------------------------------------------

## 9. Official RGB image-observation example

The inspected file:

``` text
metadrive/metadrive/examples/verify_image_observation.py
```

defines a camera mapping. Its RGB entry is:

``` python
res = (800, 600)

mapping = {
    "rgb": {
        "rgb_camera": (RGBCamera, *res)
    }
}
```

The environment configuration includes:

``` python
image_observation=True,
image_on_cuda=True,
use_render=False,
vehicle_config=dict(image_source="{}_camera".format(camera)),
sensors=mapping[camera],
```

For the RGB case, the camera name is `rgb`, so the source becomes
`rgb_camera`.

This example demonstrates three connected configuration elements:

  -----------------------------------------------------------------------
  Setting                             Purpose
  ----------------------------------- -----------------------------------
  `sensors`                           Registers/configures the RGB camera
                                      sensor and its resolution

  `image_observation=True`            Enables image-based observation and
                                      offscreen rendering

  `vehicle_config["image_source"]`    Selects the camera used as the
                                      vehicle's image source
  -----------------------------------------------------------------------

The example accesses the image with:

``` python
o["image"]
```

Thus, in this image-observation mode, the observation is a dictionary
containing an `"image"` entry rather than the baseline 259-element
vector alone.

The example also demonstrates optional CUDA image handling using DLPack:

``` python
from_dlpack(o["image"].toDlpack())
```

This is not required for the initial CPU-based integration test. The
planned first test uses:

``` python
"image_on_cuda": False
```

The example imports `MetaDriveEnv` from `metadrive`, but that import
failed in this project's installation. Use:

``` python
from metadrive.envs.metadrive_env import MetaDriveEnv
```

when writing project scripts.

------------------------------------------------------------------------

## 10. Official RGB camera test and confirmed image shape

The inspected file:

``` text
metadrive/metadrive/tests/test_sensors/test_rgb_cam.py
```

defines this test configuration:

``` python
stack_size = 3
width = 32
height = 64
norm_pixel = True
```

It configures:

``` python
"stack_size": config["stack_size"],
"vehicle_config": dict(image_source="rgb_camera"),
"sensors": {
    "rgb_camera": (RGBCamera, config["width"], config["height"])
},
"image_observation": True,
"norm_pixel": config["norm_pixel"],
```

The official test asserts:

``` python
o["image"].shape == (
    height,
    width,
    3,
    stack_size
)
```

Therefore, the image layout used by this MetaDrive test is:

``` text
(H, W, C, Stack)
```

For its test configuration:

``` text
(64, 32, 3, 3)
```

The four dimensions represent:

  Axis   Meaning
  ------ --------------------
  0      Image height
  1      Image width
  2      Color channels (3)
  3      Stacked frames

The test also calls:

``` python
assert env.observation_space.contains(o)
```

This checks that the returned observation conforms to the declared
Gymnasium observation space.

### Pixel normalization

The test uses:

``` python
norm_pixel=True
```

The source comment describes this as clipping/normalizing RGB values to
the range `(0, 1)` instead of `(0, 255)`.

The expected range for the planned normalized test is therefore:

``` text
0.0 to 1.0
```

The exact runtime `dtype` and min/max values have not yet been measured
in this project. They must be printed and verified rather than assumed.

### Frame stacking

The test uses `stack_size=3`, so the image observation contains three
frames on its final axis.

Frame stacking can help a policy infer temporal changes from images. It
increases the input size and should be kept consistent across
algorithms. The research team should decide whether to use frame
stacking or a temporal model, and document that decision.

------------------------------------------------------------------------

## 11. Camera viewpoint: unresolved

The question was raised whether the image shows:

-   A top-down/bird's-eye view of the vehicle, or
-   A driver/onboard perspective looking toward the road.

The inspected code so far establishes how to configure and retrieve an
RGB image, but it does **not yet establish the exact viewpoint and
camera mounting pose** for the selected `rgb_camera` source.

Do not describe the viewpoint as confirmed until the camera
configuration/vehicle mounting code is inspected or an actual captured
frame is viewed.

For the project's core autonomous-driving vision experiment, an onboard
forward-facing camera is the more appropriate starting point if the
objective is to learn from a driver's visual perspective. A bird's-eye
view is a materially different observation setting and should be treated
as a separate experiment.

------------------------------------------------------------------------

## 12. Planned RGB runtime verification (not yet confirmed as executed)

A project-local test script was proposed to validate the actual RGB
observation. The proposed configuration is:

``` python
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera

env = MetaDriveEnv({
    "use_render": False,
    "image_observation": True,
    "image_on_cuda": False,

    "num_scenarios": 1,
    "start_seed": 4,

    "traffic_density": 0.1,

    "stack_size": 3,
    "norm_pixel": True,

    "sensors": {
        "rgb_camera": (RGBCamera, 84, 84)
    },

    "vehicle_config": {
        "image_source": "rgb_camera"
    },

    "show_interface": False,
})

try:
    obs, info = env.reset()

    image = obs["image"]

    print("Observation type:", type(obs))
    print("Image type:", type(image))
    print("Image shape:", image.shape)
    print("Image dtype:", image.dtype)
    print("Image min:", image.min())
    print("Image max:", image.max())
    print("Observation space:", env.observation_space)

    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    print("Reward:", reward)
    print("Terminated:", terminated)
    print("Truncated:", truncated)
    print("New image shape:", obs["image"].shape)
    print("Observation valid:", env.observation_space.contains(obs))

finally:
    env.close()
```

Proposed filename:

``` text
test_rgb_observation.py
```

Run it from the project root after activating `.venv`:

``` bash
python test_rgb_observation.py
```

Expected shape, based on the official test's layout and the proposed
settings:

``` text
(84, 84, 3, 3)
```

This is an expected result, not yet a project runtime result.

The test should verify:

1.  RGB camera can run in offscreen mode without opening a visible
    window.
2.  `obs` contains the `"image"` key.
3.  Image shape is `(84, 84, 3, 3)`.
4.  Image is a NumPy array when `image_on_cuda=False`.
5.  Pixel values are in the expected normalized range.
6.  The observation satisfies `env.observation_space.contains(obs)`.
7.  The environment can execute at least one action step and return a
    new image.

After this test succeeds, save an actual frame to disk and inspect it to
confirm the camera viewpoint. This is also the best way to verify that
the camera is looking at the road and not producing an unexpected view.

------------------------------------------------------------------------

## 13. Decisions and open questions

### Established

-   MetaDrive 0.4.3 is installed and a basic environment has been run.
-   The correct import path is `metadrive.envs.metadrive_env`.
-   The default non-image observation is a 259-element vector.
-   The default action space is continuous with shape `(2,)` and bounds
    `[-1, 1]`.
-   Image observations require offscreen rendering when
    `use_render=False`.
-   RGB camera sensors are registered through `sensors`.
-   `vehicle_config["image_source"]` selects the camera source.
-   Image observations are accessed through `obs["image"]`.
-   The official RGB camera test uses layout `(H, W, 3, Stack)`.
-   The official test demonstrates `stack_size=3` and `norm_pixel=True`.

### Not yet established

-   The actual runtime output shape, dtype, and pixel range in this
    project's own test.
-   The exact camera viewpoint and mounting pose.
-   Whether the camera's first frame is valid immediately after reset or
    requires a warm-up step.
-   The exact action dimension semantics and action mapping.
-   The exact numeric reward weights and terminal penalties in the
    active configuration.
-   The Gymnasium `terminated` versus `truncated` mapping at the
    horizon.
-   The exact reproducibility strategy across MetaDrive scenarios and
    repeated runs.
-   The runtime performance/FPS cost of RGB observations at the selected
    resolution.
-   Whether CUDA image transfer improves throughput compared with CPU
    image observations.

### Recommended immediate next steps

1.  Run `test_rgb_observation.py`.
2.  Record the actual shape, dtype, pixel range, and observation-space
    validity.
3.  Save and inspect a frame to confirm the camera viewpoint.
4.  Inspect the vehicle camera mounting/source configuration if the
    viewpoint is not clear.
5.  Inspect MetaDrive's action implementation and document the two
    action dimensions.
6.  Verify horizon handling and Gymnasium termination/truncation
    behavior.
7.  Only then design the reusable environment wrapper and finalize its
    observation/action contract.

------------------------------------------------------------------------

## 14. Design boundary for Member 1

Member 1 should provide a stable simulator/environment interface, not
implement the CNN or RL algorithms.

The intended handoff to the rest of the team should specify:

-   Observation keys and shapes.
-   Image channel ordering and pixel normalization.
-   Frame-stack behavior.
-   Action-space type, dimensions, bounds, and exact semantics.
-   Reward definition and configuration.
-   Terminal/truncation conditions.
-   Map/scenario selection and reproducibility behavior.
-   Environment creation/reset/step/close API.
-   Any performance constraints discovered during testing.

The CNN architecture and PyTorch tensor conversion belong primarily to
Member 2. PPO/SAC/DQN/TD3 training logic belongs to Members 3 and 4.

------------------------------------------------------------------------

**Document status:** Research notes based on source inspection and the
successful baseline environment test. The RGB camera integration remains
pending runtime verification.
