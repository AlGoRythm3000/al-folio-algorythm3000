---
layout: page
title: Autonomous racing car (COVAPSY)
description: Camera-only driving policy learned with reinforcement learning (PPO) in simulation, for a 1/10-scale autonomous racing car
img: assets/img/projects/covapsy/card.jpg
importance: 5
category: engineering
related_publications: false
---

**ENS Paris-Saclay &mdash; M1 research project (TER), COVAPSY autonomous-car race (Jan &ndash; Jun 2024)**

<table class="table table-sm text-center">
  <thead>
    <tr><th>Sensor used to drive</th><th>Learning method</th><th>Stack</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>one camera</strong></td><td><strong>PPO</strong> reinforcement learning, trained in simulation</td><td>Webots &middot; Python &middot; Gymnasium &middot; Stable-Baselines3 &middot; OpenCV &middot; Raspberry Pi 5</td></tr>
  </tbody>
</table>

## Part 1 &mdash; The project at a glance

### Situation

[COVAPSY](https://github.com/ajuton-ens/CourseVoituresAutonomesSaclay) is the autonomous-car race held every year at ENS Paris-Saclay: 1/10-scale cars must lap a walled track with no human input. Most teams rely on a lidar, which is accurate but expensive. A camera is cheap and far more versatile (lines, signs, obstacles), but turning pixels into steering commands is much harder to hand-code. A previous student project had set up a Webots simulator of the car and a first camera-based reinforcement-learning pipeline.

### Task

Push the camera-only approach further: make the simulated environment and the visual observations rich enough for a driving policy learned in simulation to have a chance on the real car, train and compare agents, and prepare the software of the real car for the transfer.

### Action

- **Extended the simulation.** Built a line-marked version of the COVAPSY track in Webots (dashed centre line, solid edge lines) from reusable primitives, next to the walled training and test tracks.
- **Wrote a supervisor** that respawns the car after every crash at a random pose (five track sections, &plusmn;15&deg; heading noise), so the agent cannot overfit a single starting point.
- **Wrapped the car as a Gymnasium environment.** The observation is two consecutive camera frames cropped to the road, plus the previous speed and steering commands; actions are increments of steering and speed. Five simulated range sensors shape the reward (distance to the walls, speed bonus, &minus;300 on a crash) but are never given to the policy.
- **Trained PPO agents** with Stable-Baselines3 (multi-input CNN policy, state-dependent exploration, entropy bonus), first for 2 M steps then in 100 k-step chunks with checkpoints, monitored in TensorBoard.
- **Explored a lighter observation**: a grayscale, thresholded crop in which the line markings stand out, compared across positions in a turn.
- **Started the real-car software** on a Raspberry Pi 5: hardware-PWM control of the motor speed controller and steering servo with calibrated dead band and steering range, arming sequence, and threaded acquisition from the Pi Camera.

### Result

- The agents learned to drive in simulation: in the longest runs the mean episode length, i.e. how long the car drives before crashing, grew several-fold during training, up to about 10,000 simulation steps.
- Training proved highly variable from one run to another, which made comparisons over several runs necessary before trusting a setting.
- The actuator and camera layers of the real-car software were written for the transfer, and I took part in the COVAPSY race.

<div class="row mt-3">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/projects/covapsy/pipeline.png" alt="Training loop: Webots simulator, camera observation, PPO agent, steering and speed actions, reward from simulated range sensors" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    The training loop. The policy only sees the camera and its own previous commands; range sensors exist only in simulation, to compute the reward.
</div>

---

## Part 2 &mdash; Deep dive

### The simulated world

The simulator reproduces the race car (a 1/10-scale chassis with a front camera) and several tracks. I added a line-marked track whose dashed and solid lines are built from a few reusable Webots shapes (DEF/USE), so that new corners can be assembled quickly and the markings stay consistent.

<div class="row">
    <div class="col-sm-8 mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/projects/covapsy/track-overview.png" alt="Line-marked track in Webots" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
    <div class="col-sm-4 mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/covapsy/webots-scene-tree.png" alt="Webots scene tree with reusable line segments" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    The line-marked track (left) and the Webots scene tree, where each corner reuses the same line-segment primitive (right).
</div>

<div class="row">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/covapsy/car-sim.png" alt="Simulated race car with its sensors" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/covapsy/track-corner-sensors.png" alt="Car entering a corner with range sensor rays and camera view" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    The simulated car (left) and the car entering a corner (right): red rays are the range sensors used for the reward, the inset is the camera view given to the policy.
</div>

### What the policy sees

The policy receives the current and the previous frame, so that it can infer motion (speed, drift) from a single observation, together with its last speed and steering commands. Frames are cropped to the road ahead, without the car's own bonnet, which shrinks the input and keeps the network focused on the track.

To make the markings the dominant feature and reduce the input further, I tested a grayscale conversion followed by a binary threshold. Comparing the processed views on the line, at the corner entry and 10 cm inside or outside the ideal path shows how much the line geometry changes with the car's position, which is exactly the signal the policy has to exploit.

<div class="row">
    <div class="col-sm-4 mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/covapsy/onboard-camera.png" alt="Onboard camera view in the simulator" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
    <div class="col-sm-4 mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/covapsy/camera-right-turn.png" alt="Low-resolution camera frame in a right turn" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
    <div class="col-sm-4 mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/covapsy/grayscale-observations.png" alt="Grayscale observations at different positions in a right turn" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    Onboard camera (left), low-resolution frame in a right turn (middle), and grayscale crops on the line, at the corner entry, 10 cm inside and 10 cm outside (right).
</div>

### Reward and episodes

At each step, the reward grows with the distance to the closest wall (from the five range sensors) and with the target speed, which pushes the car to stay centred and keep moving. An episode ends with a &minus;300 penalty when the car gets too close to a wall or when the physics engine glitches (the car falling through the floor), and is also reset every 32,768 steps to avoid overfitting one part of the track. After a crash, the car stops, notifies the supervisor and is respawned at a random pose.

<table class="table table-sm">
  <thead>
    <tr><th>PPO setting</th><th>Value</th></tr>
  </thead>
  <tbody>
    <tr><td>Policy</td><td>multi-input (two images + previous commands)</td></tr>
    <tr><td>Learning rate</td><td>1e-4</td></tr>
    <tr><td>Exploration</td><td>state-dependent exploration (gSDE), entropy coefficient 0.01</td></tr>
    <tr><td>Actions</td><td>steering increment (up to 8&deg; per step, &plusmn;16&deg; max), speed increment (up to 12 km/h)</td></tr>
    <tr><td>Schedule</td><td>2 M steps, then 20 chunks of 100 k steps with a checkpoint after each</td></tr>
  </tbody>
</table>

### Training curves

<div class="row">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/covapsy/training-curves-runs.png" alt="TensorBoard curves of several PPO runs" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/covapsy/training-curves-long.png" alt="TensorBoard curves of the longest PPO runs" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    TensorBoard curves over 100 k-step chunks: mean episode length and mean episode reward for several runs (left) and for the longest runs, reaching about 10,000 steps per episode (right).
</div>

Two things stand out. Progress comes in plateaus and sudden jumps rather than smoothly. And runs differ strongly from one another, so a fair comparison of settings needs several runs per configuration rather than a single one.

### From simulation to the real car

The real car runs on a Raspberry Pi 5 with a Pi Camera. I rewrote the actuator code as a single class that drives the motor speed controller and the steering servo through hardware PWM, with an empirical calibration of the dead band and steering range, and set up a threaded camera acquisition loop for the driving policy. The remaining steps of the transfer were domain randomisation in simulation (image noise, lighting, textures), on-board inference with the trained policy, and closed-loop tests on the real track.

<p class="text-muted small mt-4">This work builds on the Webots simulator and PPO baseline from a previous TER at ENS Paris-Saclay.</p>
