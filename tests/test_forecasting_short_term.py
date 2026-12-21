import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from electricity_forecasting.cli import _feature_importance
from electricity_forecasting.config import load_config
from electricity_forecasting.evaluation import rolling_origin_backtest
from electricity_forecasting.short_term import forecast_short_term, train_short_term


def test_feature_importance_handles_multioutput_coefficients():
    features = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [2, 1]], dtype=float)
    targets = np.column_stack([
        2 * features[:, 0] + features[:, 1],
        -4 * features[:, 0] + 2 * features[:, 1],
    ])
    model = Ridge(alpha=0.01).fit(features, targets)

    importance = _feature_importance(model, ["first", "second"])

    expected = np.mean(np.abs(model.coef_), axis=0)
    observed = importance.set_index("feature").importance
    np.testing.assert_allclose(observed.loc[["first", "second"]], expected)


@pytest.mark.parametrize("horizon", [48, 96])
def test_direct_short_term_train_backtest_and_inference(tmp_path, horizon):
    n = 5200
    index = pd.date_range("2024-01-01", periods=n, freq="30min", tz="UTC")
    t = np.arange(n)
    rng = np.random.default_rng(42)
    daily = 12 * np.sin(2 * np.pi * t / 48 - 0.8)
    weekly = 3 * np.sin(2 * np.pi * t / (48 * 7))
    target = 200 + daily + weekly + rng.normal(0, 0.5, n)
    frame = pd.DataFrame({"interval_start_utc": index, "operational_demand_sent_out_mw": target})
    config = load_config(None, overrides={"short_term": {
        "sample_stride": 24, "max_train_samples": 120, "validation_folds": 3,
        "final_holdout_fraction": 0.2, "random_forest_estimators": 12,
        "random_forest_min_samples_leaf": 3,
    }})
    artifact, report = train_short_term(frame, horizon, config, tmp_path)
    assert artifact.horizon == horizon
    assert report["fold_metrics"].fold_id.nunique() >= 2
    assert report["holdout_metrics"]["mae_mw"] >= 0
    prediction = forecast_short_term(artifact, frame, index[-1], horizon)
    assert len(prediction.frame) == horizon
    assert prediction.frame.interval_start_utc.iloc[0] == index[-1] + pd.Timedelta(minutes=30)
    assert prediction.frame.interval_start_utc.iloc[-1] == index[-1] + pd.Timedelta(minutes=30 * horizon)
    assert prediction.frame.interval_start_utc.is_unique

    backtest = rolling_origin_backtest(frame, artifact, config, max_origins_per_fold=2)
    assert backtest["fold_count"] >= 2
    assert set(backtest["metrics"].model) >= {artifact.model_name, "persistence", "seasonal_naive_week"}
    model_prediction = backtest["predictions"][backtest["predictions"].model_name == artifact.model_name]
    for row in model_prediction.itertuples(index=False):
        assert pd.Timestamp(row.training_cutoff_utc) < pd.Timestamp(row.interval_start_utc)
