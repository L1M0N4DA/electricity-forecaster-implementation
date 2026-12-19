# Research and implementation references

These sources support design choices beyond the supplied AEMO and dataset documents. They do not replace the two supplied sources' definitions or the data's actual feature availability.

1. A. Hyndman, “Time Series Cross-Validation,” *Forecasting: Principles and Practice*, online edition. Rolling forecasting origin uses only observations before each origin and evaluates multi-step forecasts across multiple test horizons. https://otexts.com/fpp3/tscv.html
2. Scikit-learn, `TimeSeriesSplit` documentation. Expanding time-ordered splits and the `gap` parameter are useful for purging adjacent supervised windows. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html
3. C. Bergmeir, R. J. Hyndman and B. Koo (2018), “A note on the validity of cross-validation for evaluating autoregressive time series prediction,” *Computational Statistics & Data Analysis*, 120, 70–83. https://doi.org/10.1016/j.csda.2017.11.003
4. T. Hong and S. Fan (2016), “Probabilistic electric load forecasting: A tutorial review,” *International Journal of Forecasting*, 32(3), 914–938. https://doi.org/10.1016/j.ijforecast.2015.11.011
5. SciPy `minimize` documentation, including the SLSQP method, bounds, equality/inequality constraints and solver options. https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html
6. R. A. Wickramasuriya, G. Athanasopoulos and R. J. Hyndman (2019), “Optimal forecast reconciliation for hierarchical and grouped time series through trace minimization,” *Journal of the American Statistical Association*, 114(526), 804–819. https://doi.org/10.1080/01621459.2018.1448825

## Why these are used

- Rolling-origin validation and a target-horizon purge protect against temporal leakage and evaluate the actual multi-step use case.
- Probabilistic load forecasting literature motivates the separate treatment of stochastic weather/residual uncertainty and explicit calibration caveats.
- SLSQP documentation grounds the solver API; the objective and scaling formulation in this project remain explicitly labelled [ADAPT].
- MinT is included to clarify that additive hierarchical forecast reconciliation is not interchangeable with half-hour trace scaling.
