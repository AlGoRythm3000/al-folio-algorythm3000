---
layout: page
title: RNN control for an exoskeleton (M2 industrial project, 2024/2025)
description: Predicting when the operator wants to release a load, with LSTM and CNN-LSTM models, for an industrial ergoskeleton
img: assets/img/projects/exoskeleton/card.png
importance: 4
category: engineering
related_publications: false
---

<div style="display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 1rem;">
  <a href="https://www.hublex.fr/" title="Hublex" target="_blank" rel="noopener" style="background: #fff; border-radius: 8px; padding: 6px 12px; display: flex; align-items: center; height: 54px;"><img src="{{ '/assets/img/logos/hublex.jpg' | relative_url }}" alt="Hublex" style="height: 42px; width: auto;"></a>
  <a href="https://ens-paris-saclay.fr/" title="ENS Paris-Saclay" target="_blank" rel="noopener" style="background: #fff; border-radius: 8px; padding: 6px 12px; display: flex; align-items: center; height: 54px;"><img src="{{ '/assets/img/logos/ens-paris-saclay.png' | relative_url }}" alt="ENS Paris-Saclay" style="height: 34px; width: auto;"></a>
</div>

**Hublex &mdash; R&amp;D part-time engineer (Sep 2024 &ndash; Jun 2025)** &middot; also the industrial case study of my _agrégation_ dossier (Engineering Sciences, computer engineering option).

<table class="table table-sm text-center">
  <thead>
    <tr><th>Window accuracy</th><th>Release events detected</th><th>On-device inference</th><th>Outcome</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>99.5 %</strong></td><td><strong>98.6 %</strong></td><td><strong>50&ndash;70 ms</strong> / prediction (STM32N6)</td><td>Proof of concept endorsed by Hublex&rsquo;s technical team</td></tr>
  </tbody>
</table>

## Part 1 &mdash; The project at a glance

### Situation

Musculoskeletal disorders are the leading recognised occupational disease in France, and up to 87 % of occupational diseases in transport and logistics. [Hublex](https://www.hublex.fr), a start-up based in Cachan, builds **Ergoskel**, a light (1.8 kg) "backpack" ergoskeleton for manual handling: cords run from a back unit to the operator's gloves, and an electromagnet locks them so that part of the load (up to 25 kg) is transferred to the hips.

The operator engages and releases the assistance by clicking a small remote strapped to the glove. Releasing is the awkward step: the hand is still clenched on the box, the click breaks the flow of the gesture, and a forgotten click leaves the arms locked.

### Task

Deliver a **proof of concept**: predict, from the operator's motion alone, the moment they want to release the load, so that the remote is no longer needed for that step. The decision has to be reliable and fast, never too late (arms stay locked) nor too early (the load is suddenly unassisted), and light enough to eventually run on the device's microcontroller.

### Action

- **Instrumented the device.** Added an inertial measurement unit (accelerometer + gyroscope) to the electronics by hot-air soldering, validated the I²C link with the microcontroller and converted the raw readings into physical units.
- **Built a dataset.** Recorded 125 repetitions of a typical handling cycle (rest, bend, grasp, lift, carry, put down, stand up) at 50 Hz: linear and angular velocities, cord force and button state. Each recording was segmented and labelled with the release click; 100 were used for training and 25 held out for testing.
- **Designed and compared two models** in Keras/TensorFlow that read a sliding 3-second window and output the probability of "release now": a stacked bidirectional LSTM, and a hybrid CNN-LSTM in which 1-D convolutions extract local features before the LSTM models the dynamics of the gesture.
- **Defined a success criterion that matches the use case.** A predicted release counts as correct only if it lands between 0.3 s before and 0.7 s after the real click.
- **Checked the embedded budget.** Ported the CNN-LSTM to an STM32N6 discovery kit, a microcontroller board with a neural processing unit, and connected it to the real ergoskeleton to measure inference times live: **50&ndash;70 ms** per prediction.

### Result

- The **CNN-LSTM** reaches **99.5 % accuracy** over ~8,000 test windows, detects **98.6 %** of the release windows with **94.9 % precision**, and runs in **0.51 ms per window**, three times faster than the LSTM (1.54 ms, both measured on a GPU).
- Every remaining error is a slightly _early_ prediction (about 0.5 s before the click, with a spread of 0.02 s), never a late one.
- On a microcontroller board connected to the real device, one prediction takes **50&ndash;70 ms**, well within the 0.3 s tolerance of the release criterion.
- The proof of concept satisfied Hublex's technical team, and a follow-up as a CIFRE PhD was proposed.

<div class="row mt-3">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/projects/exoskeleton/pipeline.png" alt="Pipeline: motion sensors at 50 Hz, 3-second sliding window, CNN-LSTM classifier, release of the cords" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    From motion to assistance: a 3-second window of sensor data goes through the CNN-LSTM, which outputs the probability that the operator wants to release the load now.
</div>

---

## Part 2 &mdash; Deep dive

### Modelling the existing system

Before changing the control logic, I modelled the Ergoskel in SysML (use cases, block definition, requirements, behaviour). The state machine makes the target explicit: once the remote is paired, each button press toggles the cords between _locked_ and _released_, and the device switches off after 10 minutes of inactivity or a 5-second press. The project replaces the trigger of the _release_ transition with a prediction.

<div class="row">
    <div class="col-sm-4 mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/exoskeleton/sysml-use-case.png" alt="SysML use case diagram of the ergoskeleton" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
    <div class="col-sm-8 mt-3 mt-md-0 d-flex align-items-center">
        {% include figure.liquid path="assets/img/projects/exoskeleton/sysml-state-machine.png" alt="SysML state machine of the current remote-based control" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    SysML use case diagram (left) and state machine of the current remote-based control (right). Diagrams were drawn in French.
</div>

### Choosing the approach

Intent detection for exoskeletons usually relies on surface EMG (direct but sensitive to electrode placement, sweat and fatigue), force sensors, or inertial sensors, which are cheap, robust and well suited to segmenting the phases of a movement. Since the device already measures cord force, I combined it with an added IMU.

On the algorithm side, a release decision depends on the whole gesture over several seconds, which is exactly what recurrent networks with long short-term memory (LSTM) are good at. The hybrid CNN-LSTM adds convolutional layers that compress the raw signal into salient features first, which cuts the sequence length seen by the LSTM and therefore the inference time.

<table class="table table-sm">
  <thead>
    <tr><th>Model</th><th>Layers</th></tr>
  </thead>
  <tbody>
    <tr><td>BiLSTM</td><td>input &rarr; BiLSTM &rarr; dropout &rarr; BiLSTM &rarr; dropout &rarr; dense &rarr; dense (sigmoid)</td></tr>
    <tr><td>CNN-LSTM</td><td>input &rarr; [Conv1D &rarr; max-pool &rarr; dropout] &times; 2 &rarr; BiLSTM &rarr; dropout &rarr; dense &rarr; dense (sigmoid)</td></tr>
  </tbody>
</table>

Both models take a 3-second window (150 samples) of linear and angular velocities, cord forces and button state; the release click itself is removed from the inputs and only used as the label. They are trained for 30 epochs with Adam on the binary cross-entropy

$$\mathcal{L} = -\big[\, y \log \hat{y} + (1 - y) \log (1 - \hat{y}) \,\big],$$

and a predicted release time $$t_\text{pred}$$ is accepted if

$$t_\text{click} - 0.3\ \text{s} \;\le\; t_\text{pred} \;\le\; t_\text{click} + 0.7\ \text{s}.$$

The window is asymmetric on purpose: a late release only keeps the arms locked a little longer, whereas an early one makes the operator suddenly carry the full load.

### Results in detail

Metrics are computed per window on the 25 held-out recordings (7,999 windows, 625 of them labelled "release").

<table class="table table-sm text-center">
  <thead>
    <tr><th>Model</th><th>Accuracy</th><th>Precision (release)</th><th>Recall (release)</th><th>Inference (ms / window)</th></tr>
  </thead>
  <tbody>
    <tr><td>BiLSTM</td><td>99.3 %</td><td>92.4 %</td><td>99.2 %</td><td>1.54</td></tr>
    <tr><td><strong>CNN-LSTM</strong></td><td><strong>99.5 %</strong></td><td><strong>94.9 %</strong></td><td>98.6 %</td><td><strong>0.51</strong></td></tr>
  </tbody>
</table>

<div class="row">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/exoskeleton/confusion-lstm.png" alt="Confusion matrix of the BiLSTM model" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/exoskeleton/confusion-cnn-lstm.png" alt="Confusion matrix of the CNN-LSTM model" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    Confusion matrices on the test windows: BiLSTM (left) and CNN-LSTM (right). Rows are the true labels ("Pas de clic" = no release, "Clic" = release).
</div>

The two models are close in accuracy; the CNN-LSTM makes fewer false alarms (33 vs. 51) and is three times faster, which matters most for an embedded target. To understand the remaining errors, I measured the time gap between each wrong prediction and the real click:

<div class="row">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/exoskeleton/timing-errors-cnn-lstm.png" alt="Distribution of prediction time errors for the CNN-LSTM" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/exoskeleton/timing-errors-lstm.png" alt="Distribution of prediction time errors for the BiLSTM" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    Time gap between predicted and real release for the wrong predictions: CNN-LSTM (left) and BiLSTM (right). Orange: early limit (&minus;0.3 s); red: late limit (+0.7 s).
</div>

<table class="table table-sm text-center">
  <thead>
    <tr><th>Model</th><th>Mean gap</th><th>Median</th><th>Std. dev.</th><th>Range</th></tr>
  </thead>
  <tbody>
    <tr><td>CNN-LSTM</td><td>&minus;0.490 s</td><td>&minus;0.480 s</td><td>0.019 s</td><td>[&minus;0.56, &minus;0.44] s</td></tr>
    <tr><td>BiLSTM</td><td>&minus;0.485 s</td><td>&minus;0.480 s</td><td>0.019 s</td><td>[&minus;0.54, &minus;0.44] s</td></tr>
  </tbody>
</table>

All errors sit in a narrow band just beyond the early limit: the models anticipate the release by about half a second rather than missing it. This questions the criterion itself: with a &minus;1 s bound, every one of these predictions would count as correct. Whether such an anticipation is acceptable, or whether the operator would feel the load drop before setting it down, can only be settled by tests on the real device.

### Limitations

- Only the _release_ is predicted; engaging the assistance still uses the remote.
- Accuracy was evaluated offline on recorded data. On the hardware side, the model was only timed live on a development board connected to the device; it does not drive the release yet.
- The dataset covers one typical handling gesture; generalisation to new operators and other tasks remains to be validated.
- A wrong early release has safety implications, so any deployment would need a conservative threshold and real-world trials.

### On-device inference

The figures above come from a desktop GPU (GTX 1080 Ti), which says little about a battery-powered wearable. I therefore went one step further than the dossier: the CNN-LSTM was ported to an STM32N6 discovery kit, whose Neural-ART accelerator runs neural networks next to a Cortex-M55 core, and the board was connected to the real ergoskeleton to time the inference live, on real sensor streams. One prediction takes **50&ndash;70 ms** on the board: slower than on the GPU, but well within the 0.3 s early tolerance of the release criterion, so the model fits a microcontroller-class budget.

The remaining steps are to run the model inside the device's own firmware and to let it actually trigger the release, with a conservative threshold and trials with operators. The same compute budget would also open the way to Hublex's other idea of voice commands, and to assistance that adapts to each operator.

### Teaching sequence built on the system

The second half of the agrégation dossier turns the Ergoskel into teaching material: a three-week sequence for a final-year STI2D class (32 students, digital systems and eco-design tracks) around the theme of the _augmented and assisted human_.

- **Sensors and buses:** architecture of the information chain, I²C and UART, reading a sensor datasheet, programming the acquisition on an STM32 board.
- **Flagship lab:** decode an I²C frame on the oscilloscope and plot the IMU accelerations to answer "what is the maximum acceleration the device can measure?".
- **Project and English:** a mini-project building a complete acquisition and display chain, plus technological English sessions ending with a pitch of an exoskeleton to "investors".

<div class="row justify-content-sm-center">
    <div class="col-sm-8 mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/exoskeleton/i2c-frame-oscilloscope.jpg" alt="I2C frame captured on an oscilloscope" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    An I²C frame captured on the oscilloscope, the starting point of the flagship lab.
</div>

<p class="mt-4" style="opacity: 0.7; font-size: 0.85em;">Part of the technical details of the device are covered by a confidentiality agreement with Hublex and are intentionally left out of this page.</p>
