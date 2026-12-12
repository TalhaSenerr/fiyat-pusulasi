"""Problem 1 testleri: veri sızıntısı var mı, kayıtlı modeller aynı sonucu veriyor mu."""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing import FEATURES, NUMERIC, make_preprocessor
from src.project import ROOT, SEED, load_data, score_predictions


def test_test_outliers_do_not_change_training_preprocessing():
    train, _ = load_data()
    training = train.loc[:99, FEATURES].copy()
    training.loc[0, 'sc_w'] = 0
    pipeline = make_preprocessor().fit(training)
    numeric = pipeline.named_steps['columns'].named_transformers_['numeric']
    medians = numeric.named_steps['impute'].statistics_.copy()
    means = numeric.named_steps['scale'].mean_.copy()
    bounds = numeric.named_steps['outliers'].upper_.copy()
    holdout = training.iloc[:2].copy()
    holdout.loc[:, 'ram'] = 1e12
    holdout.loc[:, 'sc_w'] = 0
    result = pipeline.transform(holdout)
    assert np.isfinite(np.asarray(result)).all()
    np.testing.assert_array_equal(numeric.named_steps['impute'].statistics_, medians)
    np.testing.assert_array_equal(numeric.named_steps['scale'].mean_, means)
    np.testing.assert_array_equal(numeric.named_steps['outliers'].upper_, bounds)
    assert numeric.named_steps['scale'].n_samples_seen_ == len(training)
    position = NUMERIC.index('sc_w')
    expected = training.sc_w.replace(0, np.nan).median()
    assert medians[position] == expected


def test_source_and_disjoint_stratified_split():
    train, unlabelled = load_data()
    source = json.loads((ROOT / 'data/source_verification.json').read_text(encoding='utf-8'))
    for name, expected in source['file_sha256'].items():
        assert hashlib.sha256((ROOT / 'data' / name).read_bytes()).hexdigest() == expected
    manifest = pd.read_csv(ROOT / 'outputs/tables/split_manifest.csv')
    fitted = set(manifest.loc[manifest.split == 'train', 'source_row'])
    held = set(manifest.loc[manifest.split == 'holdout_test', 'source_row'])
    assert not fitted & held
    assert len(fitted) == 1600 and len(held) == 400
    assert train.loc[list(held), 'price_range'].value_counts().to_dict() == {0:100, 1:100, 2:100, 3:100}
    assert 'price_range' not in unlabelled


def test_saved_models_reproduce_reported_metrics_and_shap_is_additive():
    result = json.loads((ROOT / 'outputs/results.json').read_text(encoding='utf-8'))
    train, _ = load_data()
    _, held, _, y = train_test_split(train[FEATURES], train.price_range,
                                    test_size=0.2, stratify=train.price_range, random_state=SEED)
    best = max(result['models'], key=lambda r:r['cv_f1_mean'])['model']
    assert best == result['selected_by_train_cv']
    for row in result['models']:
        model = joblib.load(ROOT / f"outputs/models/{row['model']}.joblib")
        probability = model.predict_proba(held)
        assert probability.shape == (400, 4)
        np.testing.assert_allclose(probability.sum(axis=1), 1)
        actual = score_predictions(y, probability)
        for key, value in actual.items():
            np.testing.assert_allclose(value, row[key], atol=1e-12)
        assert result['explanations'][row['model']]['additivity_max_error'] < 1e-5
        assert result['preprocessing'][row['model']]['scaler_training_rows'] == 1600


def test_pr_auc_and_average_precision_are_not_conflated():
    y = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    probability = np.array([
        [.4,.3,.2,.1], [.4,.3,.2,.1], [.1,.2,.4,.3], [.1,.2,.4,.3],
        [.3,.4,.2,.1], [.1,.4,.3,.2], [.3,.1,.4,.2], [.2,.3,.1,.4],
    ])
    metrics = score_predictions(y, probability)
    assert metrics['pr_auc_ovr_macro'] != metrics['average_precision_macro']
    assert np.isfinite(list(metrics.values())).all()
