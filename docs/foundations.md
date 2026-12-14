# Research foundations and design choices

CAUSALOS separates scientific stages because each establishes a different kind of evidence: an association is an observation, a graph is a hypothesis, identification is a mathematical result conditional on assumptions, an estimator fits an identified quantity, and an experiment provides evidence under a particular intervention. A robustness check can contradict a model; passing it does not prove that all assumptions hold.

## Existing work considered before implementation

| Foundation | Useful established capability | Architectural consequence and boundary |
|---|---|---|
| [DoWhy](https://github.com/py-why/dowhy), [Sharma & Kiciman 2020](https://arxiv.org/abs/2011.04216) | Models assumptions, identifies effects, estimates and refutes | Keep these stages explicit. The application implements a deliberately narrow backdoor workflow, rather than claiming all of DoWhy's identification algorithms. |
| [EconML](https://github.com/py-why/EconML) | Orthogonal/double machine learning and heterogeneous treatment effects | Reuse the established cross-fitting and orthogonal-score approach. No new effect estimator or general heterogeneous-effect claim. |
| [causal-learn](https://github.com/py-why/causal-learn) | Constraint-based and score-based structure learning | Optional stable-PC returns partially oriented hypotheses. Fisher-Z requires appropriate continuous-data assumptions; it cannot establish causal sufficiency or direction from correlation alone. |
| [Causica](https://github.com/microsoft/causica) | Generative structural causal modeling and probabilistic causal inference | Finite structural models make the demo's assumptions and posterior auditable on CPU. This release does not claim neural-SCM scale or reuse Causica's trained models. |
| [BoTorch](https://github.com/meta-pytorch/botorch) | Bayesian acquisition optimization | A small discrete intervention menu can be scored directly with numerical integration. This avoids a heavyweight optimization stack without claiming a replacement for continuous-space Bayesian optimization. |
| [Zhang et al. 2023](https://www.nature.com/articles/s42256-023-00719-0) | Causally informed acquisition for target-mean optimization with known causal graphs | Distinguish outcome optimization from learning among competing graphs. Do not label a finite-model heuristic as a reproduction of CIV/CIV-OW. |
| [GO-CBED, Zhang et al. 2025](https://arxiv.org/abs/2507.07359) | Goal-oriented information gain and sequential causal experimental design | Goal-directed information gain is prior art. Originality here must rest on the specific implemented budgeted policy, its optimization and measured tradeoffs, with no claim to inventing the general idea. |

The narrow statistical scope is intentional: complete finite DAG hypotheses and binary-treatment average effects are easier to audit than automatically estimating every effect on an inferred graph. A partially oriented graph is preserved and estimation abstains. This is conservative: some effects can be identifiable across an equivalence class, but that more general procedure is outside this release.

## Licenses

CAUSALOS code is MIT licensed. Runtime packages remain under their own licenses; no vendored library source is relabeled. See the distribution's installed dependency metadata for transitive license texts and [data provenance](../examples/README.md) for dataset-specific rights and restrictions.

Sources were inspected for this release on 2026-10-25. The linked repositories evolve; reproducible local dependency versions are recorded separately.

## Checking the same observations under different priors

Use the four-model simulation and keep the ordered actions and sample means fixed. Its original prior assigns one quarter to each model. Let `F` and `R` be the resulting posterior masses for the two A–Y directions. The independent B–Z orientation is equally likely within each starting direction. Changing only the initial forward probability to `q` yields

```text
P(A → Y | recorded observations, q) = q F / (q F + (1 − q) R)
```

The 10%, 50% and 90% rows use this odds update. [Bayes factors and marginal likelihood](https://www.pymc.io/projects/examples/en/latest/diagnostics_and_criticism/Bayes_factor.html) describes the connection between prior and posterior odds. In [tests/test_simulation_path.py](../tests/test_simulation_path.py), a separate calculation multiplies the Gaussian observation densities for each model before normalization. The eight-model challenge has a different prior and keeps its own model-risk guard.

The policy still scores future candidate experiments with quadrature. [Pyro’s experimental-design tools](https://docs.pyro.ai/en/stable/contrib.oed.html) and [Foster et al.](https://proceedings.mlr.press/v108/foster20a.html) cover broader design problems. The sensitivity display asks a narrower retrospective question. A policy run with another prior might have chosen different actions. No new policy benchmark was run.

To continue, rewind or export a simulated path, CausalOS reconstructs the submitted actions in order using the configured simulator or recorded observation bank. A disagreement with the observations, cost, posterior or claim stops the operation. Repeating the same action after rewind uses the same sample for that repeat index. Rewinding revises a simulation, never a real study record. The consistency check cannot authenticate the author, distinguish observationally identical histories or certify the assumed family.

Gaussian updates shift residual scores before adding prior weights and apply [normalized softmax](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.softmax.html). Exactly excluded hypotheses remain excluded. An observation beyond the numerical range raises an error. The implementation uses finite precision, so extremely small posterior weights can still round to zero.
