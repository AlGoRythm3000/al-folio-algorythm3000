---
layout: page
title: Tax-fraud estimation (2025/2026)
description: Correcting the selection bias of tax audits with XGBoost, Bayesian optimisation and Shapley values, to estimate the tax gap
img: assets/img/projects/tax-gap/card.png
importance: 4
category: research
related_publications: false
---

**Ministry of the Economy and Finance (DGFiP) &mdash; Department of Tax Studies and Statistics, Tax Fraud Evaluation Section &middot; data scientist intern (Oct 2025 &ndash; Feb 2026)**

<table class="table table-sm text-center">
  <thead>
    <tr><th>F1-score</th><th>Tuning</th><th>Explainability</th><th>Hand-over</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>0.16 &rarr; 0.23</strong></td><td>Bayesian optimisation (Optuna), 5-fold cross-validation</td><td>Shapley values (SHAP), local and global</td><td>34-page technical document for future maintainers</td></tr>
  </tbody>
</table>

## Part 1 &mdash; The project at a glance

### Situation

The Tax Fraud Evaluation Section does not decide which companies to audit: it estimates the _tax gap_, the amount the administration would recover if it could audit every French company under today's conditions. The difficulty is in the data. Fraud is only observed for companies that were audited, and these were not drawn at random: inspectors chose them because they looked riskier. Averaging their adjustments over all companies would grossly overestimate the gap.

### Task

Improve the machine-learning model that estimates each company's probability of being audited. These probabilities are used to reweight the observed adjustments and extrapolate them to all companies. The model also had to be interpretable for the statisticians using it, and maintainable after my internship.

### Action

- **Modelled the probability of audit** with gradient-boosted trees (XGBoost) on administrative company data, after rebalancing the classes with SMOTE, since audited companies are a small minority.
- **Replaced manual tuning with Bayesian optimisation** (Optuna) over nine hyperparameters (number of trees, depth, learning rate, minimum split gain, subsampling of rows and columns, L1/L2 regularisation, minimum child weight), each trial scored by a 5-fold cross-validated F-score under a time budget.
- **Made the model explainable** with Shapley values: per-company explanations of what pushes an estimated probability up or down, and global summaries of which characteristics matter.
- **Wrote a 34-page hand-over document** explaining the whole chain, from the mathematics of gradient boosting to the tuning and explainability tooling, with code templates for the next maintainers.

### Result

- The **F1-score of the model rose from 0.16 to 0.23** with Bayesian hyperparameter optimisation. F1 is used rather than accuracy because audited companies are rare.
- The statisticians can now justify which characteristics of a company weigh in its estimated probability, both for a single company and across the whole population.
- The pipeline and its documentation were handed over to the section for future tax-gap estimates.

<div class="row mt-3">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/projects/tax-gap/pipeline.png" alt="Processing chain: company and audit data, rebalancing, XGBoost, SHAP, grouping, weighted extrapolation" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    Where the model sits in the estimation chain. The highlighted steps are the part I worked on.
</div>

---

## Part 2 &mdash; Deep dive

### Why estimate the probability of an audit

If $$\mathcal{A}$$ is the set of audited companies, $$y_k$$ the adjustment found for company $$k$$ and $$\hat{p}_k$$ its estimated probability of being audited, the total is estimated by weighting each observed adjustment by the inverse of that probability:

$$\widehat{F} = \sum_{k \in \mathcal{A}} \frac{y_k}{\hat{p}_k}.$$

A company that was unlikely to be audited but was audited "stands for" many similar companies that were not, so it receives a large weight; a company that was almost certain to be audited stands mostly for itself. In practice, companies are first grouped into classes of similar audit probability. The quality of the whole estimate therefore rests on the quality of $$\hat{p}_k$$, which is what the model provides.

### Gradient boosting with second-order information

XGBoost builds trees one after the other, each one correcting the errors of the previous ones. At step $$t$$ it chooses the tree $$f_t$$ that minimises a second-order approximation of the loss plus a penalty on the tree's complexity:

$$\mathcal{L}^{(t)} \simeq \sum_i \Big[ g_i\, f_t(x_i) + \tfrac{1}{2} h_i\, f_t(x_i)^2 \Big] + \gamma T + \tfrac{1}{2} \lambda \lVert w \rVert^2,$$

where $$T$$ is the number of leaves and $$w$$ their weights. For the logistic loss, the gradient and the Hessian take a simple form, $$g_i = \hat{p}_i - y_i$$ and $$h_i = \hat{p}_i (1 - \hat{p}_i)$$, which is what makes each split cheap to evaluate. The hyperparameters $$\gamma$$ and $$\lambda$$ appear directly in this objective, which is why they are part of the tuned set.

### Bayesian optimisation

Each evaluation of a set of hyperparameters costs a full 5-fold cross-validation, so a grid search over nine dimensions is out of reach. Bayesian optimisation fits a cheap surrogate of the score from the settings already evaluated, and picks the next setting where an _acquisition function_ balances trying promising regions and exploring uncertain ones.

<div class="row justify-content-sm-center">
    <div class="col-sm-9 mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/tax-gap/toy-bayesian-optimisation.png" alt="Bayesian optimisation on a toy function: surrogate, uncertainty and expected improvement" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    Bayesian optimisation on a toy one-dimensional function (illustration only): the surrogate and its uncertainty (top), and the expected improvement that chooses the next setting to evaluate (bottom).
</div>

### Explaining the model with Shapley values

Shapley values come from cooperative game theory: they share a prediction between the input features by averaging each feature's marginal contribution over all the orders in which features could be added. SHAP computes them efficiently for tree ensembles. The section now uses three views:

- a **waterfall plot** for one company, which shows how each characteristic moves its predicted probability away from the average;
- an **importance ranking** of the characteristics across all companies;
- a **beeswarm plot**, which shows for each characteristic both the size and the direction of its effect depending on its value, and helps spot characteristics that can be dropped.

<p class="text-muted small mt-4">The model serves a statistical estimate, not the selection of companies to audit. No data, variable or result of the administration is shown on this page; the figures are schematic.</p>
