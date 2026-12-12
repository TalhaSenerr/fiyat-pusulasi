"""Problem 2 testleri."""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.regression import (
    ROOT, SEED, TARGET, add_ratios, load_housing, make_regression_preprocessor,
    regression_scores, vif_table,
)


def split():
    train, test = train_test_split(load_housing(), test_size=0.2, random_state=SEED)
    return train, test


def test_ratios_do_not_change_input_and_keep_missing_values():
    frame = pd.DataFrame({'total_rooms': [10.0, 20.0], 'total_bedrooms': [2.0, np.nan],
                          'population': [6.0, 8.0], 'households': [2.0, 4.0]})
    original = frame.copy()
    result = add_ratios(frame)
    pd.testing.assert_frame_equal(frame, original)
    assert result.rooms_per_household.tolist() == [5.0, 5.0]
    assert result.people_per_household.tolist() == [3.0, 2.0]
    assert result.bedrooms_per_room.iloc[0] == 0.2
    assert np.isnan(result.bedrooms_per_room.iloc[1])


def test_vif_is_high_only_for_dependent_columns():
    rng = np.random.default_rng(SEED)
    a, b = rng.normal(size=500), rng.normal(size=500)
    result = vif_table(pd.DataFrame({'a': a, 'b': b, 'sum': a + b + rng.normal(0, 0.01, 500)}))
    assert result['sum'] > 100
    independent = vif_table(pd.DataFrame({'a': a, 'b': b}))
    assert independent.max() < 1.1


def test_preprocessing_learns_only_from_training_data():
    train, test = split()
    X_train = add_ratios(train.drop(columns=TARGET)).head(500)
    preprocessor = make_regression_preprocessor().fit(X_train)
    before = preprocessor.transform(X_train)
    strange = add_ratios(test.drop(columns=TARGET)).head(3).copy()
    strange['median_income'] = 1e9
    strange['ocean_proximity'] = 'BILINMEYEN'
    result = preprocessor.transform(strange)
    assert np.isfinite(result).all()
    names = list(preprocessor.get_feature_names_out())
    category = [i for i, name in enumerate(names) if name.startswith('ocean_proximity_')]
    assert (result[:, category] == 0).all()
    np.testing.assert_array_equal(preprocessor.transform(X_train), before)


def test_scores_on_known_values():
    actual = np.array([100.0, 200.0, 300.0, 400.0])
    perfect = regression_scores(actual, actual, n_features=1)
    assert perfect['rmse'] == 0 and perfect['r2'] == 1 and perfect['adjusted_r2'] == 1
    shifted = regression_scores(actual, actual + 10, n_features=1)
    assert shifted['rmse'] == 10 and shifted['mae'] == 10
    assert shifted['adjusted_r2'] < shifted['r2'] < 1


def test_saved_models_reproduce_reported_metrics():
    result = json.loads((ROOT / 'outputs/regression_results.json').read_text(encoding='utf-8'))
    _, test = split()
    X_test = add_ratios(test.drop(columns=TARGET))
    assert len(result['models']) == 3
    assert result['selected_by_train_cv'] == min(result['models'], key=lambda r: r['cv_rmse'])['model']
    for row in result['models']:
        model = joblib.load(ROOT / f"outputs/models/reg_{row['model']}.joblib")
        features = len(model.named_steps['preprocess'].get_feature_names_out())
        actual = regression_scores(test[TARGET], model.predict(X_test), features)
        for key, value in actual.items():
            np.testing.assert_allclose(value, row[key], rtol=1e-9)
