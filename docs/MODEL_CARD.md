# Model card: fixed-split regression release lab

**Intended use:** demonstrate basic numerical regression, validation-based release gates, MLflow provenance and rollback on a laptop. **Excluded:** screening, diagnosis, care decisions, individual outcome estimates or real-world clinical service.

**Inputs and outputs.** Training starts from the built-in dataset's ten unscaled columns. The trainer applies a StandardScaler fitted *only on the training rows*. The API deliberately accepts already standardized **synthetic, dimensionless** vectors of ten components in [-8,8]; it has no raw-data conversion endpoint. The return value is a scalar in the benchmark target's units, not a probability.

**Versions.** v1 constant mean; v2 Ridge alpha=10; v3 RandomForestRegressor, min_samples_leaf=4 and random_state=41 (48 trees demo / 256 full). Each local run produces its own MLflow ID. Serving uses trusted local numeric JSON arrays and checks equality to scikit-learn predictions on all 89 validation rows. Models and raw data are not distributed.

**Evaluation.** 442 records, nonstratified seeded 264/89/89 split. Lowest validation mean absolute error wins; ties select lowest version. The gate additionally requires ≥1.0 validation improvement over the active version. Only the selected model is evaluated on the held-out test rows. Demo: forest 46.173 validation, 48.980 test; full: forest 47.001 validation, 49.108 test. See the [machine-readable reports](../benchmarks/). Final scores are aggregated, and predictions on the illustrative probe are not an evaluation metric.

**Limitations.** Fixed single split, small sample, no confidence intervals, no subgroup/fairness evaluation, no out-of-distribution validity, no clinical interpretation. A validation gain and a rollback test demonstrate different properties: predictive error vs deployment correctness. Neither makes a model production ready. The operational registry implements a single previous pointer. For external use add a security review, authorization, backups, durable object storage and independent monitoring.
