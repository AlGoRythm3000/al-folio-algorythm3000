---
layout: page
title: "Music Transformer: scores vs performances (MSc course project, 2026/2027)"
description: Reimplementing relative self-attention with its memory-efficient skewing trick, and testing whether it helps more on quantized scores or on expressive piano performances
img: assets/img/projects/music-transformer/card.png
importance: 6
category: research
related_publications: false
---

<div style="display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 1rem;">
  <a href="https://dauphine.psl.eu/" title="Université Paris Dauphine-PSL" target="_blank" rel="noopener" style="background: #fff; border-radius: 8px; padding: 6px 12px; display: flex; align-items: center; height: 54px;"><img src="{{ '/assets/img/logos/dauphine-psl.png' | relative_url }}" alt="Université Paris Dauphine-PSL" style="height: 26px; width: auto;"></a>
</div>

**Université Paris Dauphine-PSL, MSc IASD &mdash; course project for the Large Language Models course (December 2026)** &middot; reimplementation and study of [Music Transformer](https://arxiv.org/abs/1809.04281) (Huang et al., 2018).

<table class="table table-sm text-center">
  <thead>
    <tr><th>Question</th><th>Data</th><th>Model</th><th>Stack</th></tr>
  </thead>
  <tbody>
    <tr><td>does relative attention help more on <strong>scores</strong> or on <strong>performances</strong>?</td><td>ASAP: 221 piano pieces, each as a score and as an aligned performance &middot; JSB Chorales</td><td>Transformer decoder, 4 layers &times; 8 heads, 1,024-token context (3.3&ndash;4.3 M parameters)</td><td>PyTorch &middot; 12 main runs, one A100 each on Modal</td></tr>
  </tbody>
</table>

<div class="row mt-3">
    <div class="col-sm mt-3 mt-md-0">
        <video src="{{ '/assets/video/music-transformer/arcs.mp4' | relative_url }}" class="img-fluid rounded z-depth-1" style="width: 100%;" autoplay loop muted playsinline aria-label="Attention arcs on a piano roll of a Bach prelude, for the score and the performance, with absolute and relative attention"></video>
    </div>
</div>
<div class="caption">
    Where the model looks. Each frame: one note of a Bach prelude (black, pink band) and the earlier notes that each head of the last layer attends to most (colour = head, width = weight). Top: the score; bottom: a pianist's performance of the same passage. Left: absolute attention; right: relative.
</div>

## Part 1 &mdash; The project at a glance

### Situation

Music Transformer adds **relative attention** to a Transformer decoder: on top of the usual query&ndash;key score, each head learns a term that depends only on the _distance_ between two tokens. Music should benefit, since motifs and rhythms repeat at regular distances. The paper reports a large gain on JSB Chorales (&minus;14 % NLL) but a small one on piano performances (&minus;1.4 %). Between those two datasets, the musical style, the encoding and the type of data all change at once, so one cannot tell why the gain shrinks.

### Task

Reimplement relative attention with the paper's memory-efficient _skewing_ trick, then isolate one factor, **the type of data**. A score is quantized: a repeated motif gives the same tokens every time. A performance is played by a pianist: its timing is expressive, so the same motif never gives exactly the same tokens twice. The [ASAP](https://github.com/fosfrancesco/asap-dataset) dataset has the same piano pieces in both forms, so with the same encoding and the same model, only the data type changes.

<div class="row mt-3">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/projects/music-transformer/tokens.png" alt="The first notes of a Bach prelude as a score and as a performance, with the event tokens of each: regular 120 ms time shifts for the score, irregular shifts for the performance" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    Each piece becomes a sequence of events: a note starts, a note stops, time moves forward by 10 ms to 1 s. In this score every step is +120 ms (a sixteenth note); in the performance, the same notes give irregular steps.
</div>

### Action

- **Implemented** a decoder with absolute or relative attention, the relative term computed either naively (Shaw et al., 2018) or with skewing. Unit tests check that both give the same logits.
- **Measured** the peak memory of one attention layer against the sequence length, on an A100.
- **Checked** the paper's result on JSB Chorales.
- **Ran the main experiment**: {absolute, relative} &times; {score, performance} on ASAP, 3 seeds each, early stopping within 40,000 steps, with 95 % bootstrap intervals over test pieces and seeds.
- **Visualized** where the model looks: attention arcs on a piano roll, videos with sound, generated continuations.

### Result

- **Skewing works**: same logits as the naive version, **16&times; less memory** at 1,024 tokens. The naive version runs out of memory at 4,096 tokens on a 40 GB A100; skewing reaches 12,288.
- **The paper's JSB result holds**: relative attention lowers the test NLL by 6.8 % (paper: 14 %, comparing models of different sizes).
- **The gain is larger on scores**: 1.9 % on scores against 0.55 % on performances, about 3.5&times; more, the same direction as the paper. The gap is clear over test pieces but only borderline once seed variance is included (P &asymp; 0.06 with 3 seeds).
- **Relative attention learns faster**: it reaches the absolute model's best NLL in about 3&times; fewer steps, though each step costs about 4&times; more time in our implementation.

---

## Part 2 &mdash; Deep dive

### Skewing: relative attention without an L &times; L &times; D tensor

The relative term needs, for every query $$i$$ and key $$j$$, a learned embedding of the distance $$i - j$$. The naive version gathers these embeddings into an $$L \times L \times D$$ tensor. Skewing multiplies the queries once by the $$L$$ distance embeddings, $$Q E_r^\top$$ ($$L \times L$$), then pads one column, reshapes and drops a row, so that every entry lands at its $$(i, j)$$ position:

$$\mathrm{Attention} = \mathrm{softmax}\!\left(\frac{QK^\top + \mathrm{skew}(Q E_r^\top)}{\sqrt{D_h}}\right) V.$$

With PyTorch's fused kernels, as used in training, absolute attention never stores the $$L \times L$$ matrix at all, while relative attention still needs its $$L \times L$$ bias: skewing removes the $$O(L^2 D)$$ term, not the $$O(L^2)$$ one.

### Results

<div class="row">
    <div class="col-sm-6 mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/music-transformer/memory.png" alt="Peak memory of one attention layer against sequence length: the naive relative attention uses 16 times more memory than skewing, which matches absolute attention" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
    <div class="col-sm-6 mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/music-transformer/gain.png" alt="Test NLL reduction from relative attention: 1.9 percent on scores, 0.6 percent on performances, with 95 percent intervals and one point per seed" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    Left: peak memory of one attention layer (forward + backward); with skewing, relative attention costs the same memory as absolute attention. Right: gain of relative attention on each data type, with 95 % intervals and one circle per seed.
</div>

<table class="table table-sm">
  <thead>
    <tr><th>Dataset</th><th>Data type</th><th>Gain of relative attention (ours)</th><th>Paper</th></tr>
  </thead>
  <tbody>
    <tr><td>JSB Chorales</td><td>score</td><td>6.8 % [4.8, 9.1]</td><td>14 %</td></tr>
    <tr><td>ASAP</td><td>score</td><td><strong>1.9 %</strong> [0.1, 3.7]</td><td>&mdash;</td></tr>
    <tr><td>ASAP</td><td>performance</td><td><strong>0.55 %</strong> [0.1, 1.0]</td><td>&mdash;</td></tr>
    <tr><td>Piano-e-Competition</td><td>performance</td><td>&mdash;</td><td>1.4 %</td></tr>
  </tbody>
</table>

The paper's two numbers come from different datasets; ours compare the two data types on the same pieces. Relative attention is better on 18 of the 21 test pieces, for both data types.

<div class="row">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/music-transformer/curves.png" alt="Validation NLL during training: relative attention reaches a lower NLL in far fewer steps, on scores and on performances" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    Validation NLL during training, one line per seed. Relative attention learns much faster, then stops improving sooner and is stopped early.
</div>

### Listen

<div class="row">
    <div class="col-sm-6 mt-3 mt-md-0">
        <video src="{{ '/assets/video/music-transformer/attention_score.mp4' | relative_url }}" class="img-fluid rounded z-depth-1" style="width: 100%;" controls preload="metadata" aria-label="Video of the attention following the score, with sound"></video>
    </div>
    <div class="col-sm-6 mt-3 mt-md-0">
        <video src="{{ '/assets/video/music-transformer/attention_performance.mp4' | relative_url }}" class="img-fluid rounded z-depth-1" style="width: 100%;" controls preload="metadata" aria-label="Video of the attention following the performance, with sound"></video>
    </div>
</div>
<div class="caption">
    The attention following the music, for the score (left) and the performance (right); absolute attention on top, relative below. The sound is a simple synthesizer, every note at the same loudness (the models have no velocity).
</div>

Continuations of the same prelude: the first 6 seconds or so are the real opening (256 tokens), the rest is generated by each model (1,024 tokens).

<table class="table table-sm text-center">
  <thead>
    <tr><th></th><th>Absolute attention</th><th>Relative attention</th></tr>
  </thead>
  <tbody>
    <tr><td style="vertical-align: middle;"><strong>Score</strong></td><td><audio controls preload="none" style="width: 100%;" src="{{ '/assets/audio/music-transformer/score-absolute.mp3' | relative_url }}"></audio></td><td><audio controls preload="none" style="width: 100%;" src="{{ '/assets/audio/music-transformer/score-relative.mp3' | relative_url }}"></audio></td></tr>
    <tr><td style="vertical-align: middle;"><strong>Performance</strong></td><td><audio controls preload="none" style="width: 100%;" src="{{ '/assets/audio/music-transformer/performance-absolute.mp3' | relative_url }}"></audio></td><td><audio controls preload="none" style="width: 100%;" src="{{ '/assets/audio/music-transformer/performance-relative.mp3' | relative_url }}"></audio></td></tr>
  </tbody>
</table>

### Limitations

- **3 seeds.** The gap between scores and performances is consistent across seeds and test pieces, but its interval over seeds touches zero.
- **Not a parameter-matched comparison.** The relative model has 32 % more parameters (its distance embeddings). This does not affect the comparison between data types, since both use the same two models, but the size of each gain is not only due to the inductive bias.
- **Simplified encoding.** No velocity or pedal, one performance per piece, and scores played at a fixed tempo.
