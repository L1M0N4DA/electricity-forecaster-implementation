# Model card — long-term scenario traces

## Intended use

Planning sensitivity traces with structural LOW/CENTRAL/HIGH annual scenarios crossed with probabilistic POE levels. This is an AEMO-inspired adaptation of public methodology, not a reproduction of AEMO operational forecasting, market dispatch or unpublished models.

## Training target and components

Non-LIL underlying demand is RESIDENTIAL + COMMERCIAL + OTHER by interval. LIL is modelled by industrial site from dedicated interval and scenario projection tables, and is added once. PV, battery grid charge/discharge, small embedded generation, losses and auxiliary load are separate signed terms where source fields support them.

## Uncertainty and POE

The code uses complete available historical weather years, configured day shifts and at least 25 contiguous-block residual paths per weather-year/shift combination. Five complete historical weather years imply at most 875 combinations. It does not fabricate 24 weather years or claim the 4,200 example simulation count. POE mapping is P90→10% POE, P50→50%, P10→90%.

## Reconciliation

The A7 scaling implementation is a configurable reference adaptation. The SLSQP optimizer is a separate adaptation with a disclosed objective and constraints. Both return their convergence state and residuals. An infeasible target set must remain visible as infeasible.

## Limitations

Monthly climate anomalies are not a full AEMO climate-distribution adjustment. The synthetic archive does not provide separate hydrogen dispatch, PVNSG/ONSG splits, gas profiles, separate residential/business electrification energy targets, or market dispatch/VPP operations. Separate electrification Pass 3 is therefore not executed unless annual sector targets and appropriate allocation profiles are supplied. Dataset sent-out has an auxiliary-load boundary mismatch relative to AEMO.
