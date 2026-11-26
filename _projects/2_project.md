---
layout: page
title: Tax-gap estimation (gap-year internship, 2025/2026)
description: Machine learning to correct the selection bias of tax audits, behind the first bottom-up estimate of the corporate income tax gap in France
img: assets/img/projects/tax-gap/card.png
importance: 4
category: research
related_publications: false
---

<div style="display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 1rem;">
  <a href="https://www.impots.gouv.fr/" title="Direction générale des Finances publiques (DGFiP)" target="_blank" rel="noopener" style="background: #fff; border-radius: 8px; padding: 6px 12px; display: flex; align-items: center; height: 54px;"><img src="{{ '/assets/img/logos/dgfip.png' | relative_url }}" alt="DGFiP" style="height: 40px; width: auto;"></a>
</div>

**Ministry of the Economy and Finance (DGFiP) &mdash; Department of Tax Studies and Statistics, Tax Fraud Evaluation Section &middot; data scientist intern during my gap year (Oct 2025 &ndash; Feb 2026)**

<a href="https://www.impots.gouv.fr/sites/default/files/media/9_statistiques/0_etudes_et_stats/0_publications/dgfip_analyses/2026/num11_10/dgfip_analyses_11_2026.pdf" class="btn btn-sm z-depth-0" role="button" target="_blank" rel="noopener"><i class="fa-solid fa-file-pdf"></i> Published study</a> <span style="opacity: 0.7; font-size: 0.85em;">the study published by my team, <em>DGFiP Analyses</em> n° 11, October 2026 (in French).</span>

<table class="table table-sm text-center">
  <thead>
    <tr><th>My model work</th><th>Published estimate</th><th>Without bias correction</th><th>Audit model (test set)</th></tr>
  </thead>
  <tbody>
    <tr><td>F1-score <strong>0.16 &rarr; 0.23</strong></td><td>corporate tax gap of <strong>&euro;5.5&ndash;6.3 bn</strong> a year (lower bound)</td><td>&euro;29.2 bn (naive extrapolation)</td><td>recall 57 %, precision 15 %</td></tr>
  </tbody>
</table>

## Part 1 &mdash; The project at a glance

### Situation

The Tax Fraud Evaluation Section estimates the _tax gap_: the tax that should have been paid but was not, because of errors or omissions, deliberate or not. The only direct evidence comes from tax audits, and audits are not drawn at random: the administration targets the companies that look riskiest. Extrapolating the adjustments of audited companies to all companies would therefore grossly overestimate the gap. After a first estimate for VAT, the section was building the first bottom-up estimate for corporate income tax in France.

### Task

Improve the machine-learning model at the heart of the bias correction, which predicts how likely each company is to be audited, and make its predictions interpretable for the statisticians using it.

### Action

- **Modelled the probability of an audit** with gradient-boosted trees (XGBoost), from information available for every company, mostly drawn from VAT returns, after rebalancing the classes with SMOTE since audited companies are a small minority.
- **Tuned the model with Bayesian hyperparameter optimisation** instead of manual search.
- **Explained the model with Shapley values (SHAP)**, to see which characteristics push a company's predicted probability of audit up or down.

### Result

- The **F1-score of the audit model rose from 0.16 to 0.23**. F1 is used rather than accuracy because audited companies are rare.
- The resulting study, published in October 2026, puts the corporate income tax gap at **&euro;5.5 to 6.3 bn a year** over 2015&ndash;2019, 10 to 16 % of the net tax collected, and a lower bound. In the published model, 57 out of 100 actual audits are retrieved and 15 out of 100 predicted audits actually took place, about four times better than chance.
- Ignoring the selection bias would have given &euro;29.2 bn for 2019, against &euro;5.6 bn with the correction: the model is what makes the estimate credible.

<div class="row mt-3">
    <div class="col-sm mt-3 mt-md-0">
        {% include figure.liquid loading="eager" path="assets/img/projects/tax-gap/pipeline.png" alt="Estimation chain: company data and audits, SMOTE, XGBoost, SHAP, 50 homogeneous groups, weighted ratio estimator" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    The estimation chain described in the published study. The highlighted steps are the part I worked on.
</div>

---

## Part 2 &mdash; Deep dive

### How audits are turned into a national estimate

The published method, inspired by techniques for non-response in surveys, runs separately for each year and each audit directorate:

1. The probability that a company is audited is modelled with XGBoost, after rebalancing the training set with SMOTE.
2. Companies are sorted into 50 homogeneous audit groups according to their predicted probability.
3. Within each group $$g$$, an audited company stands for the non-audited ones: with $$N_g$$ companies of which $$n_g$$ were audited, it receives the weight $$w_g = N_g / n_g$$, the inverse of the group's audit rate. A frequently audited group therefore represents few non-audited companies.
4. The gap is estimated by domain (year &times; audit directorate &times; sector) with a ratio estimator, using the declared gross VAT $$x$$ as auxiliary variable. In its standard form, with $$y$$ the adjustments, $$\mathcal{A}_d$$ the audited companies of domain $$d$$ and $$X_d$$ the total VAT declared in the domain:

$$\widehat{Y}_d = \frac{\sum_{k \in \mathcal{A}_d} w_k\, y_k}{\sum_{k \in \mathcal{A}_d} w_k\, x_k}\; X_d.$$

The quality of the whole estimate rests on step 1: if the model ranks companies poorly, the groups mix low-risk and high-risk companies and the weights no longer correct the bias.

### Gradient boosting with second-order information

XGBoost builds trees one after the other, each one correcting the errors of the previous ones. At step $$t$$ it chooses the tree $$f_t$$ that minimises a second-order approximation of the loss plus a penalty on the tree's complexity:

$$\mathcal{L}^{(t)} \simeq \sum_i \Big[ g_i\, f_t(x_i) + \tfrac{1}{2} h_i\, f_t(x_i)^2 \Big] + \gamma T + \tfrac{1}{2} \lambda \lVert w \rVert^2,$$

where $$T$$ is the number of leaves and $$w$$ their weights. For the logistic loss, $$g_i = \hat{p}_i - y_i$$ and $$h_i = \hat{p}_i (1 - \hat{p}_i)$$, which makes each candidate split cheap to evaluate. Regularisation terms such as $$\gamma$$ and $$\lambda$$ appear directly in this objective, and are among the hyperparameters worth tuning.

### Bayesian optimisation

Each evaluation of a set of hyperparameters costs a full cross-validation, so an exhaustive grid search is out of reach. Bayesian optimisation fits a cheap surrogate of the score from the settings already evaluated, and picks the next setting where an _acquisition function_ balances trying promising regions and exploring uncertain ones.

<div class="row justify-content-sm-center">
    <div class="col-sm-9 mt-3 mt-md-0">
        {% include figure.liquid path="assets/img/projects/tax-gap/toy-bayesian-optimisation.png" alt="Bayesian optimisation on a toy function: surrogate, uncertainty and expected improvement" class="img-fluid rounded z-depth-1" zoomable=true %}
    </div>
</div>
<div class="caption">
    Bayesian optimisation on a toy one-dimensional function (illustration only): the surrogate and its uncertainty (top), and the expected improvement that chooses the next setting to evaluate (bottom).
</div>

### Explaining the model with Shapley values

Shapley values come from cooperative game theory: they share a prediction between the input features by averaging each feature's marginal contribution over all the orders in which features could be added. SHAP computes them efficiently for tree ensembles, both for a single company (which characteristics moved its probability away from the average) and across all companies (which characteristics matter, and in which direction).

### Limits stated in the study

- The method corrects the selection bias, not the _detection_ bias: irregularities that inspectors miss are not counted, so the estimate is a lower bound.
- The model only partly reproduces how audits are targeted: few companies are audited, the inspectors' expertise cannot be modelled, and the data are partial.
- The scope is limited to companies filing both a tax return and a VAT return.

<p class="mt-4" style="opacity: 0.7; font-size: 0.85em;">This page relies only on the published study and on my own contribution; no internal data or document of the administration is shown. Allain, Avila, Boulo and Elbaz (2026), &laquo; Manque à gagner en matière d'impôt sur les sociétés : à partir des données de contrôle fiscal 2015-2019, une première estimation à 6 Md€ &raquo;, <em>DGFiP Analyses</em> n° 11.</p>
