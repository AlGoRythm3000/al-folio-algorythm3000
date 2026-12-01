---
layout: page
title: Learned liftings for topological neural networks (gap-year research internship, 2025/2026)
description: What does a differentiable lifting actually learn? A modular pipeline, structure-aware cell scoring and a differentiable over-squashing objective
img: assets/img/projects/learned-liftings/card.png
importance: 1
category: research
related_publications: false
---

<div style="display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 1rem;">
  <a href="https://www.inria.fr/en/inria-saclay-centre" title="Inria Saclay" target="_blank" rel="noopener" style="background: #fff; border-radius: 8px; padding: 6px 12px; display: flex; align-items: center; height: 54px;"><img src="{{ '/assets/img/logos/inria.svg' | relative_url }}" alt="Inria" style="height: 26px; width: auto;"></a>
  <a href="https://www.centralesupelec.fr/" title="CentraleSupélec" target="_blank" rel="noopener" style="background: #fff; border-radius: 8px; padding: 6px 12px; display: flex; align-items: center; height: 54px;"><img src="{{ '/assets/img/logos/centralesupelec.svg' | relative_url }}" alt="CentraleSupélec" style="height: 38px; width: auto;"></a>
</div>

**INRIA Saclay &amp; CentraleSupélec &mdash; research intern during my gap year (Mar &ndash; Aug 2026)** &middot; first part of the internship, written up as an internal working draft.

<table class="table table-sm text-center">
  <thead>
    <tr><th>Datasets</th><th>Protocol</th><th>Stack</th><th>Status</th></tr>
  </thead>
  <tbody>
    <tr><td>MUTAG &middot; PROTEINS &middot; NCI1</td><td>7 arms &times; 10 seeds, contrasts fixed before the runs</td><td>PyTorch Geometric &middot; TopoModelX &middot; Optuna &middot; GPU runs on Modal and Kaggle</td><td>working draft</td></tr>
  </tbody>
</table>

## Part 1 &mdash; The project at a glance

### Situation

Topological neural networks (TNNs) pass messages on cell complexes, simplicial complexes or hypergraphs, so an input graph must first be _lifted_: something has to decide which groups of nodes become higher-order cells. Classical liftings are fixed rules (every cycle, every clique). ∂lift (ICLR 2026) makes the lifting learnable, but it scores each candidate cell as a bag of node embeddings and trains it on the task loss alone.

### Task

Understand what such a learned lifting actually learns, and test two changes to it: a scorer that sees the _structure_ of a candidate cell, and an objective that explicitly targets over-squashing, the difficulty for distant nodes to exchange information through a message-passing network.

### Action

- **Designed a modular pipeline** in which each stage (node embeddings, candidate cells, cell encoder, acceptance, downstream network, objective) is selected by configuration, so that a simple and a richer implementation of any stage can be swapped and compared.
- **Identified a blind spot of set-based scoring**: a set encoder cannot separate candidate cells whose members a message-passing encoder colours alike. I replaced it with a scorer that reads the subgraph the candidate induces.
- **Added a differentiable over-squashing term**: the mean effective resistance between the original nodes of the lifted structure, estimated with random (Hutchinson) probes whose conjugate-gradient solves also give its gradient. I proved that this term alone would accept every cell, and that a sparsity penalty turns it into a _price per cell_: a budgeted, learnable form of resistance-based rewiring.
- **Ran a protocol fixed in advance**: seven arms, 10 seeds, three benchmarks, contrasts chosen before the runs and hyperparameters tuned on held-out seeds.

### Result

- The static lifting reaches the accuracies published for ∂lift, which validates the set-up.
- The evaluation separates what each change does to the _selection_ of cells from what it does to _accuracy_. Trained on the task loss alone, the learned selection tends to give the cells of a graph a common level of acceptance rather than choosing between them; the resistance and sparsity terms mainly change how much of the lifting is kept.
- Rather than claiming a mitigation, the working draft reports these mechanisms, together with the baselines still needed to settle them.

<div class="row mt-3">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/projects/learned-liftings/pipeline-vs-difflift.png" alt="Pipeline of the learned lifting compared with the ∂lift recipe" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    The pipeline (bottom) against the ∂lift recipe it is an analogue of (top). The two accented boxes are the contributions: a structure-aware cell encoder (L1) and a resistance term in the objective (L2).
</div>

---

## Part 2 &mdash; Deep dive

### Two kinds of bottleneck

Over-squashing has two distinct causes: a _topological_ bottleneck (a narrow cut between two parts of the graph) and a _computational_ one (the number of messages a node must compress grows quickly with depth). A lifting sits between the two: a 2-cell that spans a narrow cut relieves the topological bottleneck, but it also adds new routes and therefore more messages to compress.

<div class="row">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/learned-liftings/bottlenecks.png" alt="A grid, two clusters joined by a narrow cut, and the same with one 2-cell" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    (a) A grid has no topological bottleneck but a severe computational one. (b) Two clusters joined by a narrow cut have both. (c) A 2-cell across the cut makes the topological bottleneck milder and the computational one worse.
</div>

### A pipeline made of interchangeable bricks

<table class="table table-sm">
  <thead>
    <tr><th>Stage</th><th>Simple brick</th><th>Richer bricks</th></tr>
  </thead>
  <tbody>
    <tr><td>1. Node embeddings</td><td>GCN, GIN</td><td>frozen pretrained structural encoder (GPSE); explicit Laplacian and random-walk encodings</td></tr>
    <tr><td>2. Candidate cells</td><td>top-k in the latent space</td><td>autoregressive proposal (Gumbel-softmax at each step); cycle basis of the graph, as in ∂lift</td></tr>
    <tr><td>3. Cell encoder</td><td>DeepSets</td><td>Set Transformer; a mini-GNN over the subgraph the cell induces</td></tr>
    <tr><td>4. Acceptance</td><td>Gumbel-sigmoid with straight-through</td><td>relaxed k-subset; REINFORCE with a moving baseline</td></tr>
    <tr><td>5. Downstream network</td><td>GNN on the rewired graph</td><td>CW Network on a genuine cell complex (TopoModelX)</td></tr>
  </tbody>
</table>

Only the mini-GNN encoder can tell a triangle from a path on the same three nodes, which is what the structure-aware scorer relies on.

### The objective

The lifting is trained with

$$\mathcal{L} = \mathcal{L}_\text{task} + \mu\, \mathcal{L}_\text{sparsity} + \gamma\, \mathcal{L}_\text{osq},$$

where $$\mathcal{L}_\text{osq}$$ is the mean effective resistance between original nodes in the structure where each candidate cell carries its soft acceptance weight $$w_C \in [0, 1]$$. It is evaluated on these soft weights, never on a thresholded structure, which is what makes it differentiable.

Each cell has a _resistance gain_ $$g_C \ge 0$$: accepting more of it can only lower the mean resistance. On its own, the resistance term therefore pushes every cell towards acceptance. Combined with sparsity, a gradient step raises $$w_C$$ only if $$\gamma\, g_C$$ exceeds the sparsity price $$\mu / n_G$$ ($$n_G$$ candidate cells in the graph): cells are kept when they shorten effective distances enough to pay for themselves.

### What the learned liftings build

<div class="row justify-content-sm-center">
    <div class="col-sm-10 mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/learned-liftings/learned-liftings-proteins.png" alt="Acceptance probabilities of candidate cells on a PROTEINS graph for three learned liftings" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    One test graph of PROTEINS (25 nodes, 19 candidate cells), each cell shaded by its acceptance probability, for three variants: task loss only (top), with sparsity and resistance (middle), and the same with the structure-aware scorer (bottom).
</div>

The figure shows the pattern discussed above on a single graph: under the task loss alone the cells receive similar, intermediate weights, while the objective with resistance and sparsity separates them more.

### Limitations and next steps

- Only cell complexes with cycle-basis candidates are studied; hypergraph liftings with nearest-neighbour candidates, as in ∂lift, are the natural extension.
- Three baselines are still missing to settle the mechanisms: a plain GNN under the same protocol, a random selection at the same acceptance rate, and a static resistance-based rewiring.
- The benchmarks are small molecular and protein graphs; long-range benchmarks would test the over-squashing side more directly.

<p class="mt-4" style="opacity: 0.7; font-size: 0.85em;">Internal working draft. The code is not public yet.</p>
