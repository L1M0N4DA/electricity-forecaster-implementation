# Methodology register and provenance

Every methodology claim is tagged in code/report metadata as one of:

- **[AEMO]** Publicly described in the supplied August 2026 AEMO *Forecasting Approach – Electricity Demand Forecasting Methodology*.
- **[DATA]** Directly specified by the synthetic dataset specification or existing generator source/schema.
- **[ADAPT]** A transparent implementation choice required because AEMO does not publish an executable specification, or because the local data differs.
- **[EXT]** External forecasting literature or library documentation.

## Track A — long-term planning adaptation

### Historical modelling

- **[AEMO]** AEMO separates LIL from the non-LIL half-hourly model, explores weather/calendar drivers, compares LASSO, gradient boosting, decision trees and random forests, checks residuals and out-of-sample performance, and validates simulated extrema.
- **[ADAPT]** This implementation aggregates RESIDENTIAL + COMMERCIAL + OTHER as the non-LIL target and fits one regional model on the available synthetic half-hourly rows. Candidate models are regularised Ridge, LASSO, histogram gradient boosting and random forest. Model choice uses expanding-window rolling validation on the development period; the final contiguous 20% holdout is scored once after selection and is excluded from production residual bootstrapping.
- **[DATA]** LIL is built at `industrial_site_id` grain. Existing sites with full source-year profiles use daily whole-profile shuffling and site annual energy targets. Prospective sites without historical profiles are reported unsupported rather than being assigned fabricated traces.
- **[ADAPT]** The available climate future is monthly. Monthly temperature anomalies are applied to the calendar-mapped historical weather profile while retaining its within-month half-hour variability. This is not AEMO's climate distribution adjustment / temperature quantile matching.

### Simulation and POE

- **[AEMO]** The public method block-bootstraps historical weather, tests day shifts from -3 to +3, adds 25 or more distinct residual traces, extracts seasonal minima/maxima, then maps the 90th, 50th and 10th simulation percentiles to 10%, 50% and 90% POE respectively. AEMO's 4,200 example is 24 reference years × 7 shifts × 25 residuals.
- **[DATA]** The documented archive has only five historical weather years, so the maximum full cross is 5 × 7 × 25 = 875 simulations per scenario-year if all five are complete. The code counts available complete years rather than padding to 24 and records actual simulation design. It does not claim 4,200 simulations.
- **[ADAPT]** Residuals are sampled in contiguous seven-day blocks from expanding-window out-of-fold residuals; the final holdout is excluded. Each path is deterministically seeded and separately identified. A separate base-year simulation crosses every complete reference weather year, seven day shifts and at least 25 residual traces, adds site-level LIL and supported operational components, and writes base-year POE distributions. For each future structural scenario and forecast year, 10/50/90 POE targets are estimated from simulated seasonal extrema. Structural scenarios LOW/CENTRAL/HIGH remain distinct from probabilistic POE levels.

### Trace construction and reconciliation

- **[AEMO]** Section 6 separates trace construction into Pass 1 (unreconciled operational trace from an underlying trace plus components), Pass 2 (constrained scaling to annual energy and summer/winter peak/minimum targets), and Pass 3 (electrification after Pass 2). Appendix A7 illustrates negative-demand offset, mutually exclusive high-summer/high-winter/low/other categories, scaling ratios and remaining-energy allocation.
- **[ADAPT]** `reconcile_trace_a7` implements an auditable configurable version of the public worked-example logic. The high-day count and low-interval count are configuration parameters; the PDF's `n=7` and `p=120` are example settings, not universal constants. The implementation offsets nonpositive input traces by a positive constant, adjusts MW and energy targets consistently, builds disjoint masks and allocates residual energy to `other`. It explicitly reports infeasible or non-converged cases.
- **[ADAPT]** `reconcile_trace_optimised` is a distinct SciPy SLSQP constrained optimisation with a log-multiplier penalty and explicit equality constraints. The objective, bounds and solver tolerance are disclosed; they are not claimed to be AEMO's unpublished optimisation formulation.
- **[DATA]** The current generator's annual scenario target already incorporates aggregate electrification and EV-related demand growth, but does not provide separate residential/business electrification energy targets and gas profiles. The code therefore avoids adding these a second time and marks separate Pass 3 unexecuted. `allocate_electrification` is provided for future verified annual targets; business uses a flat trace, residential requires a separate gas/profile proxy.
- **[DATA]** Historical PV normalized output, battery grid charge/discharge and small embedded generation are used only where their documented source fields exist. The generic small embedded generation series is not relabelled PVNSG or ONSG. Hydrogen and dispatch-controlled assets remain unsupported.

## Track B — operational 48/96 interval forecast

- **[ADAPT]** Two separate direct multi-output estimators are compared: regularised Ridge and random forest. A future timestamp's calendar fields are known at issue time; all load lags and rolling statistics end at the issue timestamp. No actual future weather, outages, generation, DER operation or demand-derived accounting fields enter the model.
- **[ADAPT]** Baselines are persistence, previous-day seasonal naïve, previous-week seasonal naïve and a training-only median half-hour-of-week profile.
- **[EXT]** Validation uses an expanding-window / rolling-origin design, with contiguous validation blocks and a horizon-sized purge so a training label window cannot overlap the first validation target. A final contiguous holdout is reserved and evaluated once after model selection. This is stricter for time-series evaluation than a random K-fold split; see the sources in `research_references.md`.
- **[ADAPT]** Primary output has exactly H rows, H ∈ {48, 96}, unique consecutive UTC timestamps beginning 30 minutes after the origin, and explicit target boundary and units. H=48 and H=96 are trained independently.
- **[EXT]** Metrics include MAE, RMSE, bias, WAPE, MASE where a seasonal scale exists, lead-wise errors, lead bands and peak-period MAE. Point metrics do not imply calibrated prediction intervals; probabilistic forecasts require calibration and a later extension.

## Statistical reconciliation is not forecast reconciliation

The long-term Pass 2 trace growth is a constrained time-series scaling task. It is not the same as hierarchical forecast reconciliation (e.g. MinT) for ensuring additive coherence among forecasts at multiple aggregation levels. No hierarchy is invented here; when a hierarchy is supplied, the two concepts must be tested separately.
