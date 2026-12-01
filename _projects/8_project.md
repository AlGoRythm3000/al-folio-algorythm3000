---
layout: page
title: Measuring over-squashing beyond graphs (research project, 2026/2027)
description: A survey of what is proved, heuristic or open about over-squashing measures on simplicial complexes, cell complexes, hypergraphs and combinatorial complexes
img: assets/img/projects/oversquashing-survey/card.png
importance: 3
category: research
related_publications: false
---

<div style="display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 1rem;">
  <a href="https://www.inria.fr/en/inria-saclay-centre" title="Inria Saclay" target="_blank" rel="noopener" style="background: #fff; border-radius: 8px; padding: 6px 12px; display: flex; align-items: center; height: 54px;"><img src="{{ '/assets/img/logos/inria.svg' | relative_url }}" alt="Inria" style="height: 26px; width: auto;"></a>
  <a href="https://www.centralesupelec.fr/" title="CentraleSupélec" target="_blank" rel="noopener" style="background: #fff; border-radius: 8px; padding: 6px 12px; display: flex; align-items: center; height: 54px;"><img src="{{ '/assets/img/logos/centralesupelec.svg' | relative_url }}" alt="CentraleSupélec" style="height: 38px; width: auto;"></a>
</div>

**Sole-author survey written after my research internship at INRIA Saclay &amp; CentraleSupélec (2026)** &middot; full draft, in revision (_Measuring Over-Squashing Beyond Graphs: A Survey of Measures on Higher-Order Domains_).

<a href="{{ '/assets/pdf/Franco_2026_survey_oversquashing_higher_order.pdf' | relative_url }}" class="btn btn-sm z-depth-0" role="button" target="_blank" rel="noopener"><i class="fa-solid fa-file-pdf"></i> PDF</a> <span style="opacity: 0.7; font-size: 0.85em;">draft, December 2026</span>

<table class="table table-sm text-center">
  <thead>
    <tr><th>Format</th><th>Domains</th><th>Sources</th><th>Status</th></tr>
  </thead>
  <tbody>
    <tr><td>short survey, one large comparative table</td><td>simplicial &middot; cellular &middot; hypergraph &middot; combinatorial</td><td>about 100 references</td><td>full draft (11 pages), in revision</td></tr>
  </tbody>
</table>

## Part 1 &mdash; The project at a glance

### Situation

On graphs, over-squashing is diagnosed through a small set of structural quantities (walk counts, effective resistance, spectral gap, discrete curvature), several of which are _provably_ tied to the sensitivity of message-passing networks. Topological deep learning runs message passing on higher-order domains and frequently claims to mitigate over-squashing, but the corresponding measures are scattered: rigorous definitions live in discrete geometry and spectral theory, over-squashing results in a handful of machine-learning papers, and the two are rarely connected.

### Task

Write a short, rigorous survey that states every known measure on the most general domain it applies to, says what it reduces to on graphs, and records what is actually proved about its link to sensitivity, under which hypotheses and for which class of architectures.

### Action

- **Unified the notation** for four domains (simplicial complexes, regular cell complexes, hypergraphs, combinatorial complexes) and for higher-order message passing.
- **Separated three routes to a measure**: _induced_ measures, computed on the graph of messages of a given architecture; _intrinsic_ ones, defined from the domain and a canonical operator such as a Hodge Laplacian; and _learned_ ones, computed from parameters the network learns.
- **Built a reproducible reference workflow**: one manifest as the single source of truth, metadata checked against the arXiv API, reading cards for the key papers, claim tags (proved, definition, heuristic, empirical, open), automated checks of citation locators, and numerical tests for the facts the text relies on.
- **Re-checked every cited result against the PDF**, at the page cited, during a line-by-line revision of the draft.

### Result

- A complete draft whose central piece is a _status matrix_: for each measure, domain and architecture class, whether its link to over-squashing is proved, heuristic, empirical or open.
- The matrix makes visible that proofs cover only part of what the literature claims, and that some published links are weaker than their statements suggest.
- The empty cells of the matrix are stated precisely as open problems.

<div class="row mt-3">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/projects/oversquashing-survey/domains.png" alt="A graph, a simplicial complex, a cell complex and a hypergraph on the same nodes" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    The same nodes as a graph, a simplicial complex (filled triangles), a cell complex (a triangle and a four-sided cell) and a hypergraph (two hyperedges). Each domain comes with its own operators, and not every measure makes sense on all of them.
</div>

---

## Part 2 &mdash; Deep dive

### The questions behind the matrix

A theorem linking a measure to sensitivity is always a theorem about a _pair_: a measure and a class of architectures. The survey therefore never writes "measure _m_ controls over-squashing on simplicial complexes" without saying for which message-passing scheme, with which normalisation and under which hypotheses.

<table class="table table-sm">
  <thead>
    <tr><th>Route</th><th>Defined from</th><th>Strength</th><th>Weakness</th></tr>
  </thead>
  <tbody>
    <tr><td>Induced</td><td>the graph of messages of an architecture</td><td>inherits graph theorems when the architecture meets their hypotheses</td><td>architecture-dependent</td></tr>
    <tr><td>Intrinsic</td><td>the domain and a canonical operator (Hodge or hypergraph Laplacian)</td><td>independent of any model</td><td>link to sensitivity usually unproved</td></tr>
    <tr><td>Learned</td><td>parameters learned by the network (e.g. a sheaf)</td><td>adapts to the task</td><td>neither intrinsic nor induced</td></tr>
  </tbody>
</table>

### Graph reduction, and why it is a trap

Every higher-order measure must reduce to a known graph measure when the domain is a graph, and the survey states that reduction for each one. The reduction depends on the neighbourhoods messages use: a graph seen as a 1-dimensional complex whose messages go from nodes to edges and back becomes its _subdivision_, in which every distance doubles. Comparing a graph with its lifting raises the same issue, since the number of cells changes; meaningful comparisons use a fixed set of original node pairs and size-normalised quantities.

### Facts the text relies on

Some facts recur across the literature and are easy to get wrong, so each one enters the paper as an observation backed by references, with a numerical test in the repository:

- **Skeleton invariance.** Any measure computed from the node Laplacian (node resistance, spectral gap, commute times) is unchanged by a lifting that preserves the graph. "Lifting reduces over-squashing" can only be seen through induced measures or through intrinsic measures at higher rank.
- **Star and clique expansions.** Reducing the star expansion of a hypergraph onto its nodes (Kron reduction) gives a weighted clique expansion: node resistances coincide in both representations, while walk lengths, and hence walk-based bounds, double in the star expansion.
- **Augmented Forman curvature.** The curvature used by several graph-rewiring methods is exactly Forman's curvature of a 2-dimensional complex whose 2-cells are the triangles: graph rewiring already works with a higher-order curvature in disguise.
- **Homology replaces connectivity.** For higher-rank resistances, the condition "the two nodes are connected" becomes "the chain is a boundary", which involves the homology of the complex.

### Method: rigour as the main deliverable

The writing followed explicit rules: a result is attributed to a paper only if the statement has been located in it (theorem or equation number, page); informal restatements keep every hypothesis of the source or say which one is dropped; quoted bounds are translated into one notation; and our own computations are never used as sources. Before submission, a script fails if any claim is still tagged as unverified.

<p class="mt-4" style="opacity: 0.7; font-size: 0.85em;">Full draft, in revision. The repository is not public yet.</p>
