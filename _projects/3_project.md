---
layout: page
title: Post-seismic damage detection (M1 internship, 2023/2024)
description: Fine-tuning YOLOv8, v9 and v10 to detect cracks, spalling, corrosion and leaching on photos taken after earthquakes
img: assets/img/projects/damage-detection/card.jpg
importance: 5
category: research
related_publications: false
---

<div style="display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 1rem;">
  <a href="https://en.unipv.it/" title="Università di Pavia" target="_blank" rel="noopener" style="background: #fff; border-radius: 8px; padding: 6px 12px; display: flex; align-items: center; height: 54px;"><img src="{{ '/assets/img/logos/unipv.svg' | relative_url }}" alt="Università di Pavia" style="height: 42px; width: auto;"></a>
</div>

**Università di Pavia &mdash; Computer Vision &amp; Multimedia Lab (CVMLab), deep learning intern supervised by Piercarlo Dondi (Jun &ndash; Aug 2024)**

<table class="table table-sm text-center">
  <thead>
    <tr><th>Data</th><th>Models</th><th>Detection quality</th><th>Stack</th></tr>
  </thead>
  <tbody>
    <tr><td>~10,000 post-earthquake photos, 4 damage classes</td><td>YOLOv8, YOLOv9 and YOLOv10, fine-tuned from COCO</td><td><strong>+0.16</strong> mAP over the internship</td><td>Ultralytics 8.2 &middot; PyTorch &middot; Tkinter &middot; GTX 1080 Ti / RTX 4090</td></tr>
  </tbody>
</table>

## Part 1 &mdash; The project at a glance

### Situation

After an earthquake, assessing the damage to buildings quickly is critical to keep people safe and to direct rescue teams, but manual inspection is slow and error-prone. The CVMLab works on automating it with object detectors trained on a dataset from EUCENTRE, the Pavia foundation for earthquake engineering: about 10,000 photos taken after Italian earthquakes between 2012 and 2020, annotated with four kinds of damage (cracks, spalling, corrosion with exposed rebar, and leaching from water infiltration).

### Task

Bring the lab's detection pipeline, built on YOLOv8, to the newest generations of the model (YOLOv9 and YOLOv10), find out whether they detect damage better, and improve the tooling used to inspect the predictions.

### Action

- **Ported the lab's YOLOv8 project to Ultralytics 8.2**, the version of the framework that can run any YOLO generation. The project was deeply nested, so every call, class and variable had to be checked against the reorganised framework to keep the behaviour identical. This unblocked the experiments with YOLOv9 and YOLOv10, the latter together with a fellow intern.
- **Fine-tuned COCO-pretrained YOLOv8, YOLOv9 and YOLOv10 models** (mostly the small versions, plus a few nano tests) over many runs, varying the number of epochs, the image size (up to 1088 px) and the batch size: short runs on a GTX 1080 Ti, long ones (100+ epochs, 6 to 12 hours) on an RTX 4090.
- **Extended an open-source image viewer** written with Tkinter (about 900 lines): browse a whole dataset from a searchable list, switch between the ground-truth and the predicted boxes, and sort images by their number of true positives read from the validation results.
- **Evaluated per class** with precision–recall curves and the mean average precision (mAP@0.5).

### Result

- Over the whole internship, fine-tuning and data curation improved the mean average precision by **0.16**.
- The batch size matters most for YOLOv9s: its mAP stays around 0.25 with batches of 4 to 12, and levels off around 0.37 from 16 upwards. Larger images also help, within the GPU memory limits.
- In the comparison of June 2024, YOLOv9s reaches a mAP@0.5 of **0.377** against **0.367** for YOLOv8s (+2.7 %), with fewer parameters but more epochs to converge. The gain comes mostly from leaching; on the other classes the two models are on par, so the improvement is not significant overall.
- The extended viewer makes it possible to compare predictions with the ground truth image by image. The side-by-side view I started was left unfinished.

<div class="row mt-3">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/projects/damage-detection/image-viewer.jpg" alt="Image viewer showing damage annotations on a bridge pillar, with a searchable list of images" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    The extended image viewer: searchable list of the dataset on the right, annotated boxes (spalling, leaching, corrosion and exposed rebar) on a bridge pillar. Local paths are blurred.
</div>

---

## Part 2 &mdash; Deep dive

### Why YOLO, and why version 9

YOLO detectors predict all the boxes and classes of an image in a single pass, which makes them fast enough for field use. YOLOv9 introduces a new backbone (GELAN) and _programmable gradient information_, an auxiliary branch meant to keep reliable gradients in deep networks. On the COCO benchmark it is more accurate than YOLOv8 at a lower cost:

<table class="table table-sm text-center">
  <thead>
    <tr><th>Model</th><th>Parameters</th><th>FLOPs (COCO)</th><th>mAP val (COCO)</th></tr>
  </thead>
  <tbody>
    <tr><td>YOLOv8s</td><td>11.2 M</td><td>28.6 B</td><td>44.9</td></tr>
    <tr><td>YOLOv9s</td><td>7.2 M</td><td>26.7 B</td><td>46.8</td></tr>
  </tbody>
</table>

The question of the internship was whether this advantage carries over to a small, specialised dataset of damage photos.

### How detections are scored

A predicted box counts as correct when it overlaps a ground-truth box of the same class enough, measured by the intersection over union (IoU). Sweeping the confidence threshold traces a precision–recall curve for each class; the area under it is the average precision, and the mean over the $$n$$ classes is the headline metric:

$$\text{AP}_k = \int_0^1 p_k(r)\, dr, \qquad \text{mAP} = \frac{1}{n} \sum_{k=1}^{n} \text{AP}_k.$$

For damage assessment, both errors matter: a missed crack can hide a dangerous structure, while too many false alarms waste the inspectors' time.

### Results per class

The comparison below dates from the mid-internship report (June 2024), between the small versions of YOLOv8 and YOLOv9.

<table class="table table-sm text-center">
  <thead>
    <tr><th>AP@0.5</th><th>Crack</th><th>Spalling</th><th>Corrosion</th><th>Leaching</th><th>All classes</th></tr>
  </thead>
  <tbody>
    <tr><td>YOLOv8s (50 epochs, batch 8)</td><td>0.365</td><td>0.326</td><td>0.308</td><td>0.468</td><td>0.367</td></tr>
    <tr><td>YOLOv9s (100 epochs, batch 24)</td><td>0.353</td><td>0.319</td><td>0.332</td><td><strong>0.505</strong></td><td><strong>0.377</strong></td></tr>
  </tbody>
</table>

<div class="row">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/damage-detection/pr-curve-yolov8s.png" alt="Precision-recall curves per class for YOLOv8s" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/damage-detection/pr-curve-yolov9s.png" alt="Precision-recall curves per class for YOLOv9s" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    Precision–recall curves per class on the test images, at 1088 px: YOLOv8s (left) and YOLOv9s (right).
</div>

Reading the results class by class changes the conclusion: the overall gain of YOLOv9s comes almost entirely from leaching, while cracks and spalling are slightly worse and corrosion slightly better. The two runs also use different settings, since YOLOv9s needed a larger batch and more epochs to converge; with the batch-size effect seen above, part of the difference may come from the training budget rather than the architecture.

### Lessons

- Most of the time went into understanding and adapting an existing, deeply nested code base rather than writing new code: a realistic picture of applied research, and a good exercise in keeping behaviour identical through a migration.
- A single headline metric can hide opposite trends between classes; per-class curves and an image-by-image viewer are what made the results interpretable.

<p class="mt-4" style="opacity: 0.7; font-size: 0.85em;">The dataset was provided by EUCENTRE; apart from the viewer screenshot, its photos are not reproduced here.</p>
