# Data contract and source inventory

## Evidence and scope

- **[DATA]** Existing repository `synthetic_grid/io.py`, generator code, `docs/DATABASE_SCHEMA.md` and `docs/EQUATIONS.md` define the expected logical tables, generated fields and synthetic accounting rules.
- **[DATA]** The supplied dataset specification describes 34 logical tables, five historical calendar years and annual/monthly scenario projections for 2026–2045. It explicitly notes that the row-level archive was not available at specification time; real row counts and field-level quality cannot be confirmed until files are inspected.
- **[AEMO]** The supplied AEMO methodology is a public planning-method reference. It is not the source of the synthetic generator's local values or market boundary.

## Expected logical tables (34)

| Domain | Logical tables |
|---|---|
| Reference / topology | `geography_hierarchy`, `feeders`, `substations`, `customer_master`, `customer_classifications`, `industrial_sites`, `distribution_network_assets` |
| Historical customer / industrial | `connections_monthly`, `industrial_site_interval_demand`, `industrial_site_annual_consumption`, `business_mass_market_monthly`, `residential_daily_per_connection`, `consumption_annual_category`, `consumption_zone_segment_half_hourly`, `smart_meter_intervals` |
| Historical climate | `weather_half_hourly`, `weather_daily` |
| Historical DER / network | `pv_capacity_annual`, `pv_generation_half_hourly`, `battery_assets_annual`, `battery_operation_half_hourly`, `ev_fleet_annual`, `ev_charging_half_hourly`, `small_embedded_generation_half_hourly`, `network_outages`, `network_quality_annual`, `network_loss_factors`, `demand_accounting_ledger_half_hourly`, `operational_demand_half_hourly` |
| Scenario / forecast | `industrial_project_pipeline`, `industrial_site_scenario_projections`, `scenario_annual_projections`, `climate_projections_monthly` |

The original generator additionally writes 34 logical tables to nested `reference/`, `historical/` and `forecast/` folders. The runtime manifest records exactly which files were discovered; it does not invent or fabricate missing tables.

## Time, grain and units

- Canonical interval join key: `interval_start_utc`, parsed as UTC.
- Expected historical interval duration: 30 minutes. Unique interval timestamps must be exactly 30 minutes apart where a continuous interval series is expected. Missing intervals are reported; they are not interpolated, forward-filled or synthesized.
- The documented default historical period is 2021-01-01 inclusive to 2026-01-01 exclusive: 87,648 half-hour intervals (2024 has 17,568 because it is a leap year; the other complete calendar years have 17,520). These are dataset-specification expectations, not asserted observed row counts.
- Forecast scenario annual rows are keyed by `scenario` and `forecast_year`; climate scenario projections by `scenario`, `forecast_year`, `month`, and `zone_id`; industrial projections by `scenario`, `forecast_year`, and `industrial_site_id`.
- MW is average power over the interval. MWh is energy during that interval. GWh is annual or sector energy. For an interval duration of 0.5 h: `MW = MWh / 0.5`; `MWh = MW * 0.5`; `MWh = kWh / 1,000`.
- UTC is used for model indexing and joins. Calendar features are generated in the configured timezone (`UTC` by default). Daylight-saving transitions must not be fixed by fabricating or removing UTC intervals.

## Target registry

| Use | Source | Field | Unit | Boundary / treatment |
|---|---|---|---|---|
| Short-term default | `operational_demand_half_hourly` | `operational_demand_sent_out_mw` | MW | [DATA] Dataset sent-out proxy; disclose auxiliary-load mismatch with AEMO OPSO. |
| Short-term alternative | `operational_demand_half_hourly` | `operational_demand_as_generated_mw` | MW | [DATA] Separate target/model; never blend with sent-out results. |
| Long-term underlying non-LIL | `consumption_zone_segment_half_hourly` | sum of `underlying_demand_mw` for RESIDENTIAL + COMMERCIAL + OTHER | MW | [DATA] Excludes INDUSTRIAL segment; LIL is separate. |
| Long-term LIL | `industrial_site_interval_demand` | `underlying_demand_mw` per `industrial_site_id` | MW | [DATA] Build by site and add exactly once. |
| Optional comparison | `consumption_zone_segment_half_hourly` | `grid_meter_import_mw` | MW | [DATA] Grid meter import; distinct from underlying and operational demand. |

The code does not add the zone-level INDUSTRIAL segment after adding site-level LIL. A separate reconciliation check should compare the two representations rather than sum them.

## Operational accounting

The generator's ledger defines:

```text
operational_demand_sent_out_mwh
  = grid_meter_import_mwh
  + network_losses_mwh
  + auxiliary_load_mwh
  - small_embedded_generation_mwh

operational_demand_as_generated_mwh
  = operational_demand_sent_out_mwh / (1 - transmission_loss_factor)
```

This is the synthetic dataset's boundary. **AEMO Section 1.6** defines sent-out generation excluding generator auxiliary load and as-generated generation including it. Accordingly, the default forecast is called a dataset sent-out proxy until the boundary is reconciled. The observed ledger identity is audited at runtime.

## Feature availability policy

Every operational feature must have a source, unit, role, availability class, point-in-time rule, transformation, target-boundary relation and enabled-by-default flag. Classes:

- `KNOWN`: future calendar or a genuinely available input at issue time.
- `PAST`: historical observations at or before the forecast origin.
- `DERIVED`: derived strictly from `KNOWN` / `PAST` values and fitted within each training fold.
- `SCENARIO`: a structural annual/monthly planning assumption; not a short-term realized covariate.
- `CONDITIONAL`: only permitted when a forecast vintage or archived issue-time value is supplied.

Actual future weather, outage, generation, DER operation, demand and any target-derived accounting fields are prohibited as short-term predictors. Since the documented archive does not include archived future weather forecast vintages, the short-term model uses only past load and known future calendar features. A weather ablation is not run using realized future weather.

## Known scope gaps / unsupported inputs

The available design documents do not provide independent calibrated market geography, local timezone or holiday calendar; separate PVNSG/ONSG technology splits; an external dispatch model; hydrogen dispatch; market-price-conditioned VPP/V2G dispatch; daily residential/business gas profiles; or separate future residential/business electrification energy targets. The implementation therefore does not infer these from unrelated columns. It records missing or unsupported components in reports.
