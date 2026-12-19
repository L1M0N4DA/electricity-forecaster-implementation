# Model card — short-term operational demand

## Intended use

Forecast one regional operational-demand series at 30-minute resolution for H=48 or H=96 after an observed UTC origin. H=48 and H=96 are separately trained models.

## Target

Default: `operational_demand_half_hourly.operational_demand_sent_out_mw` (MW), labelled dataset sent-out proxy because the synthetic generator includes auxiliary load in this identity. The as-generated field is an independent optional target.

## Features

Historical target lags and trailing statistics ending at or before issue time, plus deterministic future calendar terms in the configured timezone. No realized future weather, outage, DER, generation or target-derived accounting feature is allowed. Calendar profile baseline uses only rows before its issue time.

## Estimators and selection

Direct multi-output Ridge and random forest are compared against persistence, previous-day, previous-week and calendar-profile baselines. Selection uses rolling expanding folds. The target-horizon purge prevents a training label window crossing into validation. A final chronological holdout is reserved and scored once.

## Limitations

No archived forecast weather vintage is documented, so this model does not use future weather. The source archive is not committed in the repository; no empirical result is currently available. Prediction intervals are not claimed. A single regional series is assumed; multi-region support requires an explicit series identifier and independent/group-aware evaluation.

## Required disclosures

Record target boundary, MW units, UTC origin, local feature timezone, horizon, training cutoff, data and config SHA-256, feature registry, selected estimator, fold and holdout metrics, and source archive fingerprint with every production model.
