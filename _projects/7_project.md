---
layout: page
title: Do liftings reduce over-squashing? (gap-year research internship, 2025/2026)
description: A controlled measurement of how lifting a graph to a cell complex, a simplicial complex or a hypergraph changes over-squashing between its nodes
img: assets/img/projects/lifting-oversquashing/card.png
importance: 2
category: research
related_publications: false
---

<div style="display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 1rem;">
  <a href="https://www.inria.fr/en/inria-saclay-centre" title="Inria Saclay" target="_blank" rel="noopener" style="background: #fff; border-radius: 8px; padding: 6px 12px; display: flex; align-items: center; height: 54px;"><img src="{{ '/assets/img/logos/inria.svg' | relative_url }}" alt="Inria" style="height: 26px; width: auto;"></a>
  <a href="https://www.centralesupelec.fr/" title="CentraleSupélec" target="_blank" rel="noopener" style="background: #fff; border-radius: 8px; padding: 6px 12px; display: flex; align-items: center; height: 54px;"><img src="{{ '/assets/img/logos/centralesupelec.svg' | relative_url }}" alt="CentraleSupélec" style="height: 38px; width: auto;"></a>
</div>

**INRIA Saclay &amp; CentraleSupélec &mdash; research intern during my gap year (Mar &ndash; Aug 2026)** &middot; first-author manuscript in preparation (_Does Lifting Relieve Oversquashing? Measuring Influence Between the Original Nodes_, to be submitted to ICML 2027; draft available upon request).

<a href="https://github.com/AlGoRythm3000/difflifting" class="btn btn-sm z-depth-0" role="button" target="_blank" rel="noopener"><i class="fa-brands fa-github"></i> Code</a> <span style="opacity: 0.7; font-size: 0.85em;">my fork of the official ∂lift code base; the study lives in <code>oversquashing/</code>.</span>

<table class="table table-sm text-center">
  <thead>
    <tr><th>Liftings compared</th><th>Measures</th><th>Data</th><th>Reference</th></tr>
  </thead>
  <tbody>
    <tr><td>9 fixed + ∂lift in 3 domains</td><td>resistance &middot; structural influence &middot; Jacobians</td><td>MUTAG &middot; NCI1 &middot; PROTEINS &middot; ENZYMES + synthetic graphs</td><td>budget-matched random lifting</td></tr>
  </tbody>
</table>

## Part 1 &mdash; The project at a glance

### Situation

In a message-passing network, information from distant nodes is squeezed through a few paths and decays with depth: this is _over-squashing_. Papers on topological neural networks often claim that lifting a graph to a higher-order domain mitigates it, but this is rarely measured, and comparing a graph with its lifting is tricky: a lifting changes the number of cells and the routes messages can take.

### Task

Measure, under a single message-passing scheme and on equal footing, whether each lifting changes over-squashing between the _original_ nodes of the graph, by how much, and for which pairs of nodes. The study makes no claim about accuracy or about less over-squashing being better.

### Action

- **Built a measurement package on top of the official ∂lift code base** (ICLR 2026): nine classical liftings re-implemented from their definitions and tested against their reference implementations, plus ∂lift in its simplicial, cellular and hypergraph forms.
- **Put every lifted structure into one weighted graph over all its cells**, and measured three quantities between original nodes: effective resistance, a structural influence derived from a random walk (which bounds the network's sensitivity), and the influence actually measured through the Jacobians of a reference network.
- **Compared each lifting with a budget-matched random lifting**: the same number of cells of each size, placed at random, so that an effect cannot come from "adding cells" alone.
- **Designed the protocol before the runs**: per-graph effects, Wilcoxon signed-rank tests against the random reference, synthetic controls (ring of cliques, grid, random trees on which some liftings must equal the identity exactly), 62 tests, and GPU runs for the Jacobians on Kaggle and Modal.
- **Audited the code base along the way**, fixing several issues so that the structures the models are trained on are exactly the ones that are measured.

### Result

- Some answers are known before measuring. For resistance, a lifting that keeps the nodes and edges acts as a weighted rewiring of the graph and can only lower resistance, so the sign of the effect is not a finding: its size against the random reference is. Influence has no such guarantee, because adding cells also dilutes what each node receives.
- An exploratory phase on MUTAG and PROTEINS showed that connectivity metrics can be "gamed": liftings that collapse a graph into a few huge hyperedges look best on every over-squashing metric while discarding the structure a classifier needs. This is why the final protocol compares against a budget-matched reference rather than against raw values.
- The manuscript is in preparation, to be submitted to ICML 2027.

<div class="row mt-3">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/projects/lifting-oversquashing/pipeline.png" alt="Study design: graph, lifting, weighted graph over cells, three measures, comparison with a random lifting" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    Study design: every lifting is turned into one weighted graph over its cells, on which three measures are computed between the original nodes and compared with a budget-matched random lifting.
</div>

---

## Part 2 &mdash; Deep dive

### One scheme, one graph over all cells

All liftings are compared under a single relational message-passing scheme with four relations (boundary, coboundary, lower and upper adjacency) and mean aggregation. Following the influence-graph view of Taha et al. (ICLR 2025), the whole lifted structure is then described by one symmetric weighted graph $$W$$ over all its cells: incidence blocks between consecutive ranks, and shared faces or cofaces within a rank. Every measure is read on $$W$$, which makes liftings of different dimensions comparable.

### The three measures

- **M1 &mdash; effective resistance** $$R(u, v)$$ on $$W$$, reported as the ratio between the lifted structure and the original graph for each pair of original nodes.
- **M2 &mdash; structural influence.** With the lazy random walk $$P = \tfrac{1}{2}(I + D^{-1} W)$$, the share of what node $$u$$ receives at depth $$t$$ that comes from node $$v$$ is

$$I_t(u \leftarrow v) = \frac{(P^t)_{uv}}{\sum_{w \in V} (P^t)_{uw}}.$$

For this scheme, $$2P$$ is exactly the matrix of Taha et al.'s sensitivity bound, so M2 is backed by a proven bound on M3: in particular, $$(P^t)_{uv} = 0$$ forces the measured influence to be zero.

- **M3 &mdash; measured influence**: the same share computed from the Jacobian norms $$\lVert \partial h_u^{(t)} / \partial x_v \rVert_1$$ of a reference network (one linear map per relation and rank, ReLU, five random initialisations). M3 is the phenomenon; M1 and M2 are structural predictors of it.

Pairs are stratified by their distance in the original graph, with a focus on long-range pairs, and the statistical unit is the graph.

### The liftings

<table class="table table-sm">
  <thead>
    <tr><th>Lifting</th><th>Domain</th><th>Keeps the graph?</th><th>Built from</th></tr>
  </thead>
  <tbody>
    <tr><td>clique, 1-hop simplicial</td><td>simplicial</td><td>yes</td><td>structure</td></tr>
    <tr><td>neighbourhood complex</td><td>simplicial</td><td>no</td><td>structure</td></tr>
    <tr><td>cycle</td><td>cellular</td><td>yes</td><td>structure</td></tr>
    <tr><td>1-hop, k-NN, heat kernel</td><td>hypergraph</td><td>no</td><td>structure or features</td></tr>
    <tr><td>neighbourhood, community</td><td>combinatorial</td><td>yes</td><td>structure</td></tr>
    <tr><td>∂lift</td><td>simplicial, cellular, hypergraph</td><td>yes</td><td>learned for graph classification</td></tr>
  </tbody>
</table>

### Exploratory results

Before freezing the protocol, an exploratory phase computed resistance, spectral gap, curvature and sensitivity profiles for the cycle and hypergraph liftings on MUTAG and PROTEINS.

<div class="row">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/lifting-oversquashing/resistance-vs-distance-mutag.png" alt="Mean effective resistance against base distance on MUTAG for several liftings" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/lifting-oversquashing/resistance-vs-distance-proteins.png" alt="Mean effective resistance against base distance on PROTEINS for several liftings" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    Mean effective resistance between original nodes against their distance in the graph, on MUTAG (left) and PROTEINS (right). <code>GNN_brut</code> is the graph without lifting. The k-NN and kernel hypergraph liftings sit near zero because they collapse the graph into a few very large hyperedges.
</div>

The cycle lifting lowers long-range resistance much more on PROTEINS, whose graphs are large with long diameters, than on the small molecules of MUTAG. The near-zero curves of two hypergraph liftings are the "gamed" metrics mentioned above.

<div class="row">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/lifting-oversquashing/jacobian-vs-bound-mutag.png" alt="Empirical Jacobian norms against the structural bound at depths 1 to 3" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    Sanity check on a MUTAG graph: empirical Jacobian norms of an untrained cellular network against the structural bound, at depths 1 to 3 (log scales). No gradient appears where the bound is zero.
</div>

### Fixes to the code base

Measuring the structures ∂lift actually builds required several corrections, each covered by a test and documented in the fork: learned 2-cells now connect only to their boundary edges, learned hyperedges follow the paper's definition, the hypergraph branch averages its messages so that training does not reject every learned hyperedge, and Hodge Laplacians stay sparse so that the larger datasets fit in GPU memory.
