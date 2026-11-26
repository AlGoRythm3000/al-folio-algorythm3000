---
layout: page
title: Camera-only autonomous car (M1 research project, 2023/2024)
description: Reinforcement learning in simulation and image preprocessing to drive a 1/10-scale car on a track marked only by white lines
img: assets/img/projects/covapsy/card.jpg
importance: 5
category: engineering
related_publications: false
---

<div style="display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 1rem;">
  <a href="https://ens-paris-saclay.fr/" title="ENS Paris-Saclay" target="_blank" rel="noopener" style="background: #fff; border-radius: 8px; padding: 6px 12px; display: flex; align-items: center; height: 54px;"><img src="{{ '/assets/img/logos/ens-paris-saclay.png' | relative_url }}" alt="ENS Paris-Saclay" style="height: 34px; width: auto;"></a>
</div>

**ENS Paris-Saclay &mdash; M1 research project (TER), supervised by Anthony Juton and Sergio Rodriguez (Jan &ndash; Jun 2024)** &middot; part of the school's autonomous-car projects built around the [COVAPSY](https://github.com/ajuton-ens/CourseVoituresAutonomesSaclay) race.

<table class="table table-sm text-center">
  <thead>
    <tr><th>Sensor used to drive</th><th>Learning</th><th>Network input</th><th>Stack</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>one camera</strong> (&asymp; 30 &euro;)</td><td><strong>PPO</strong>, trained in a Webots digital twin</td><td>two 90&times;45 binarised frames + previous commands</td><td>Python &middot; Gymnasium &middot; Stable-Baselines3 &middot; OpenCV &middot; Raspberry Pi 5</td></tr>
  </tbody>
</table>

## Part 1 &mdash; The project at a glance

### Situation

Previous student projects at ENS Paris-Saclay had built a Webots digital twin of a 1/10-scale race car and a camera-based reinforcement-learning pipeline for COVAPSY, whose tracks are bounded by coloured walls. Unlike most students, I turned to the tracks of the DIY Robocars France community, which are marked only by white lines on the floor. A camera is the natural sensor there: it costs a fraction of a lidar, which in any case cannot see lines painted on the floor. But nothing physical stops the car when it leaves the track.

### Task

Adapt the simulator and the learning pipeline to a white-line track, and use image preprocessing both to speed up learning and to narrow the gap between simulated and real camera images.

### Action

- **Built a white-line track in Webots** following DIY Robocars dimensions: 1 m wide between the outer edges, 5 cm lines, corners of 50 cm inner and 150 cm outer radius, assembled from reusable primitives.
- **Solved "how do you crash on a painted line?" with invisible walls**: collision shapes with no appearance, placed just outside the lines. The camera never sees them, but five range sensors spread over &plusmn;30&deg; at the front of the car measure the distance to them, and the car can straddle a line and come back.
- **Adapted the controller and the reward**: &minus;300 and a reset when the closest wall is under 100 mm, otherwise a reward that grows with the distance to the walls and with the speed. I set start positions in both driving directions, so that the agent does not learn to turn one way only.
- **Preprocessed the camera images**: crop out the car's bonnet, convert to grayscale, binarise with a threshold, which divides the input size by three. I compared the learning speed with and without each step.
- **Compared real and simulated views**: images from the Pi Camera on the real car against simulated images taken at the same spot of the track.

### Result

- In simulation, the car learns to drive around the new track, and preprocessing makes training clearly faster: the more preprocessing, the faster the learning.
- The gain is less clear in the test phases, and an advanced agent starts oscillating from left to right at every step.
- Real and simulated images still differ in the position and shape of the line. Registering simulation onto reality is the main open step before the white-line car could compete.
- Alongside the TER, I took part in the COVAPSY race at ENS Paris-Saclay.

<div class="row mt-3">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/projects/covapsy/pipeline.png" alt="Training loop: Webots simulator with a white-line track, preprocessed camera observation, PPO agent, steering and speed actions, reward from range sensors" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    The training loop. The policy only sees the camera and its own previous commands; the range sensors and invisible walls exist only in simulation, to compute the reward.
</div>

---

## Part 2 &mdash; Deep dive

### The car and its digital twin

The car is a 1/10-scale chassis carrying a Raspberry Pi 5, which processes the sensor data and steers the car, and a Raspberry Pi Camera V2 (8 MP Sony IMX219 sensor, 62.2&deg; horizontal field of view). Its digital twin in Webots carries the same camera, plus the range sensors used for the reward.

<div class="row">
    <div class="col-sm-6 mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/projects/covapsy/real-car.png" alt="The real 1/10-scale car with its camera, motor, speed sensor, battery and Raspberry Pi" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
    <div class="col-sm-6 mt-3 mt-md-0 d-flex align-items-center">
        {% include figure.liquid loading="eager" path="assets/img/projects/covapsy/car-sim.png" alt="The digital twin of the car in Webots" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    The real car without its body (left; labels: camera, motor, speed sensor, 7.2 V battery, Raspberry Pi) and its digital twin in Webots (right).
</div>

A practical lesson: asking the camera directly for a very small image narrows its field of view, because the sensor then crops instead of downsampling. It is better to capture a large image and resize it with OpenCV.

### The track and the invisible walls

<div class="row">
    <div class="col-sm-8 mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/covapsy/track-overview.png" alt="The white-line track in Webots" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
    <div class="col-sm-4 mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/covapsy/webots-scene-tree.png" alt="Webots scene tree with reusable line segments" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    The full track (left) and the Webots scene tree, where each corner is a group of thin boxes sharing one shape through DEF/USE, so a whole corner can be moved or restyled at once (right).
</div>

<div class="row justify-content-sm-center">
    <div class="col-sm-8 mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/covapsy/track-corner-sensors.png" alt="Range sensor rays hitting invisible walls in a corner, with the camera view in the corner of the image" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    The five range sensors in a corner: rays are red until they hit an invisible wall (green beyond). The camera view (top left) does not show the walls.
</div>

### Learning set-up

The agent observes the current and the previous camera frames, plus its last speed and steering commands. Each frame goes through a convolutional feature extractor (256 features per image), followed by two fully connected layers of 64 units; the actions are increments of steering angle and speed. At every step the reward is

$$r = 0.02\,(d_\text{min} - 200) + v_\text{target},$$

with $$d_\text{min}$$ the smallest of the five distances in millimetres, replaced by &minus;300 and a reset on a crash or a physics glitch.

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

### Image preprocessing

The camera is fixed and the useful information always sits in the same region, so the bonnet can be cropped out (90&times;60 &rarr; 90&times;45). Grayscale conversion and a binary threshold at 128 then keep only the bright line markings and remove the light background. The same processing must be applied to simulated and real images.

<div class="row">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/covapsy/preprocessing.png" alt="Camera view raw, in grayscale and binarised" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    The onboard view, from left to right: raw, grayscale, binarised.
</div>

### Results

<div class="row">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/covapsy/training-curves.png" alt="Training curves with and without preprocessing" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/covapsy/test-curves.png" alt="Test curves with and without preprocessing" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    Mean episode length and mean reward against training steps. Left, training: no preprocessing (yellow), grayscale (black), grayscale and threshold (orange). Right, test phases: no preprocessing (green), grayscale (red), grayscale and threshold (yellow).
</div>

During training, each preprocessing step makes the agent reach long episodes sooner, with grayscale and threshold the fastest. The test phases are less conclusive. The runs suggested two improvements to the reward, not tested yet: penalising a change in the direction of steering from one step to the next, to stop the oscillations, and weighting the sensors so that a frontal crash counts more than a graze on the side, which would allow tighter inside lines.

### From simulation to reality

<div class="row justify-content-sm-center">
    <div class="col-sm-8 mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/covapsy/sim-vs-real.png" alt="Simulated and real camera images at the same place on the track" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    Simulated (left) and real (right) camera images at the same place: 10 cm from the outer edge, with the car's nose 1 m before a right-hand corner.
</div>

Even with the camera set up as in the simulation, the line does not sit at the same place or with the same shape. Since the network was trained on simulated images, a small shift of its input can change its output a lot. The registration I proposed, not tested yet, is to find the shift $$(k, l)$$ that maximises the cross-correlation between a real image $$f$$ and a simulated image $$g$$,

$$\varphi_{f,g}(k, l) = \frac{1}{N^2} \sum_{i,j} f(i, j)\, g(i - k, j - l),$$

computed once on the first frame, assuming the offset stays constant. Other next steps: a more complex track with obstacles, robustness to light reflections on the floor, a depth camera (Intel RealSense D435i), and a longer history of frames as input.

<p class="mt-4" style="opacity: 0.7; font-size: 0.85em;">This work builds on the Webots simulator, the PPO pipeline and the supervisor developed in previous TER projects at ENS Paris-Saclay.</p>
