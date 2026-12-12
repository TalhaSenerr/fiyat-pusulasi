"""Problem 2: Kaliforniya konut fiyatı tahmini (regresyon).

Sıra: veriyi oku, ayır, ön işle, 3 model eğit, metrikler, SHAP ve permutation.
"""

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score,
)
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, StandardScaler

from .preprocessing import IQRClipper

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
TARGET = 'median_house_value'
CATEGORICAL = ['ocean_proximity']
# Bu sütunlar sağa çarpık, o yüzden logaritmalarını alıyorum.
SKEWED = ['households', 'median_income', 'rooms_per_household', 'people_per_household']
OTHER = ['longitude', 'latitude', 'housing_median_age', 'bedrooms_per_room']
RAW_NUMERIC = ['longitude', 'latitude', 'housing_median_age', 'total_rooms',
               'total_bedrooms', 'population', 'households', 'median_income']
NAMES = {'ridge': 'Ridge Regresyon', 'forest': 'Random Forest', 'mlp': 'Yapay Sinir Ağı (MLP)'}


def load_housing(root=ROOT):
    data = pd.read_csv(root / 'data/housing.csv')
    expected = set(RAW_NUMERIC + CATEGORICAL + [TARGET])
    if set(data.columns) != expected:
        raise ValueError('housing.csv sütunları beklenen şemayla uyuşmuyor.')
    return data


def add_ratios(frame):
    """Toplam oda, yatak odası ve nüfus birbirine çok bağlı, bunları orana çeviriyorum.

    Her satır sadece kendi değerini kullandığı için sızıntı olmuyor.
    """
    result = frame.copy()
    result['rooms_per_household'] = result.total_rooms / result.households
    result['bedrooms_per_room'] = result.total_bedrooms / result.total_rooms
    result['people_per_household'] = result.population / result.households
    return result.drop(columns=['total_rooms', 'total_bedrooms', 'population'])


def vif_table(frame):
    """VIF = 1 / (1 - R²). Bir sütun diğer sütunlardan ne kadar iyi tahmin edilebiliyorsa o kadar büyür."""
    values = {}
    for name in frame.columns:
        others = frame.drop(columns=name)
        r2 = LinearRegression().fit(others, frame[name]).score(others, frame[name])
        values[name] = 1 / max(1 - r2, 1e-12)
    return pd.Series(values)


def make_regression_preprocessor():
    def numeric_steps(use_log):
        steps = [('impute', SimpleImputer(strategy='median'))]
        if use_log:
            steps.append(('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')))
        steps += [('outliers', IQRClipper()), ('scale', RobustScaler())]
        return Pipeline(steps)

    return ColumnTransformer([
        ('skewed', numeric_steps(True), SKEWED),
        ('other', numeric_steps(False), OTHER),
        ('category', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL),
    ], verbose_feature_names_out=False)


def make_pipeline(estimator):
    # Fiyat da çarpık. Model log(fiyat) öğreniyor, tahmin kendiliğinden dolara geri çevriliyor.
    target = Pipeline([
        ('log', FunctionTransformer(np.log, inverse_func=np.exp)),
        ('scale', StandardScaler()),
    ])
    return Pipeline([
        ('preprocess', make_regression_preprocessor()),
        ('model', TransformedTargetRegressor(regressor=estimator, transformer=target)),
    ])


def model_specs():
    return {
        'ridge': (Ridge(), {'model__regressor__alpha': [0.1, 1.0, 10.0]}),
        'forest': (
            RandomForestRegressor(n_estimators=100, max_depth=14, random_state=SEED, n_jobs=-1),
            {'model__regressor__min_samples_leaf': [5, 10, 20]},
        ),
        'mlp': (
            MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True,
                         random_state=SEED),
            {'model__regressor__alpha': [0.001, 0.01, 0.1]},
        ),
    }


def regression_scores(actual, predicted, n_features):
    r2 = r2_score(actual, predicted)
    n = len(actual)
    return {
        'rmse': float(np.sqrt(mean_squared_error(actual, predicted))),
        'mae': float(mean_absolute_error(actual, predicted)),
        'mape': float(100 * mean_absolute_percentage_error(actual, predicted)),
        'r2': float(r2),
        'adjusted_r2': float(1 - (1 - r2) * (n - 1) / (n - n_features - 1)),
    }


def save_current_figure(path):
    plt.savefig(path, dpi=170, bbox_inches='tight')
    plt.close('all')


def bar_chart(series, title, xlabel, path):
    plt.figure(figsize=(8.6, 4.6))
    series.sort_values().tail(10).plot.barh(color='#2563a6')
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel('')
    save_current_figure(path)


def shap_analysis(pipeline, X_train, X_test, key, figures, tables):
    """SHAP değerleri log-fiyat üzerinden. Pozitif katkı tahmini yükseltiyor."""
    preprocessor = pipeline.named_steps['preprocess']
    names = list(preprocessor.get_feature_names_out())
    training = pd.DataFrame(preprocessor.transform(X_train), columns=names)
    explained = pd.DataFrame(preprocessor.transform(X_test), columns=names).sample(
        n=min(200, len(X_test)), random_state=SEED)
    model = pipeline.named_steps['model'].regressor_
    background = shap.maskers.Independent(training.sample(100, random_state=SEED), max_samples=100)
    if key == 'ridge':
        result = shap.LinearExplainer(model, background)(explained)
    elif key == 'forest':
        result = shap.TreeExplainer(model)(explained)
    else:
        predict = lambda x: model.predict(np.asarray(x))
        explainer = shap.PermutationExplainer(predict, background, seed=SEED)
        result = explainer(explained, max_evals=500, silent=True)
    values = np.asarray(result.values)
    total = values.sum(axis=1) + np.ravel(result.base_values)
    error = float(np.max(np.abs(total - model.predict(np.asarray(explained)))))
    if error > 1e-5:
        raise ValueError(f'SHAP toplamsallık kontrolü başarısız: {error}')
    ranking = pd.Series(np.abs(values).mean(axis=0), index=names).sort_values(ascending=False)
    ranking.rename('mean_abs_shap').to_csv(tables / f'reg_shap_{key}.csv', index_label='feature')
    bar_chart(ranking, f'{NAMES[key]} - SHAP önem', 'Ortalama |SHAP|',
              figures / f'reg_shap_global_{key}.png')
    shap.summary_plot(values, explained, max_display=10, show=False, plot_size=(8.6, 4.8),
                      rng=np.random.default_rng(SEED))
    plt.title(f'{NAMES[key]} - SHAP özet')
    plt.xlabel('SHAP değeri (log-fiyat tahminine katkı)')
    save_current_figure(figures / f'reg_shap_summary_{key}.png')
    return ranking.head(3).index.tolist()


def run_regression(root=ROOT):
    root = Path(root)
    out = root / 'outputs'
    figures, tables, models = (out / name for name in ['figures', 'tables', 'models'])
    for folder in [figures, tables, models]:
        folder.mkdir(parents=True, exist_ok=True)
    data = load_housing(root)

    # 1) Önce veriyi ayırıyorum: %80 eğitim, %20 test.
    train, test = train_test_split(data, test_size=0.2, random_state=SEED)
    X_train, X_test = (add_ratios(part.drop(columns=TARGET)) for part in [train, test])
    y_train, y_test = train[TARGET], test[TARGET]

    # 2) VIF ile çoklu doğrusallık kontrolü (sadece eğitim verisinde).
    vif_before = vif_table(train[RAW_NUMERIC].fillna(train[RAW_NUMERIC].median()))
    vif_after = vif_table(X_train[SKEWED + OTHER].fillna(X_train[SKEWED + OTHER].median()))
    pd.concat([vif_before.rename('once'), vif_after.rename('sonra')], axis=1).to_csv(
        tables / 'reg_vif.csv', index_label='feature')

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].hist(y_train, bins=50, color='#2563a6')
    axes[0].set(title='Konut fiyatı (eğitim)', xlabel='Dolar', ylabel='Bölge sayısı')
    axes[1].hist(np.log(y_train), bins=50, color='#359574')
    axes[1].set(title='Logaritması alınmış hali', xlabel='log(fiyat)')
    fig.tight_layout()
    save_current_figure(figures / 'reg_overview.png')

    # 3) Her model için 5 katlı çapraz doğrulama, RMSE en düşük olanı seçiyorum.
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    rows, predictions, top_shap, top_permutation = [], {}, {}, {}
    for key, (estimator, grid) in model_specs().items():
        print(f'[Regresyon] {NAMES[key]}: eğitim ve analiz', flush=True)
        search = GridSearchCV(make_pipeline(estimator), grid, cv=cv,
                              scoring='neg_root_mean_squared_error', error_score='raise')
        search.fit(X_train, y_train)
        pipeline = search.best_estimator_
        joblib.dump(pipeline, models / f'reg_{key}.joblib', compress=3)
        predicted = pipeline.predict(X_test)
        predictions[key] = predicted
        n_features = len(pipeline.named_steps['preprocess'].get_feature_names_out())
        rows.append({'model': key, 'name': NAMES[key], 'best_params': search.best_params_,
                     'cv_rmse': float(-search.best_score_),
                     **regression_scores(y_test, predicted, n_features)})

        # 4) Model neye bakıyor: Permutation Importance ve SHAP.
        permutation = permutation_importance(
            pipeline, X_test, y_test, scoring='neg_root_mean_squared_error',
            n_repeats=5, random_state=SEED)
        importance = pd.Series(permutation.importances_mean, index=X_test.columns)
        importance.sort_values(ascending=False).rename('rmse_increase').to_csv(
            tables / f'reg_permutation_{key}.csv', index_label='feature')
        bar_chart(importance, f'{NAMES[key]} - Permutation Importance',
                  'Sütun karıştırılınca RMSE artışı (dolar)', figures / f'reg_permutation_{key}.png')
        top_permutation[key] = importance.sort_values(ascending=False).head(3).index.tolist()
        top_shap[key] = shap_analysis(pipeline, X_train, X_test, key, figures, tables)

    winner = min(rows, key=lambda row: row['cv_rmse'])['model']
    pd.DataFrame(rows).to_csv(tables / 'reg_model_comparison.csv', index=False)

    # 5) Hata analizi: gerçek-tahmin grafiği ve fiyat dilimine göre ortalama hata.
    table = pd.DataFrame({'actual': y_test, **predictions})
    table.to_csv(tables / 'reg_predictions.csv', index_label='source_row')
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharex=True, sharey=True)
    for ax, key in zip(axes, predictions):
        ax.scatter(y_test, predictions[key], s=4, alpha=0.25, color='#2563a6')
        ax.plot([0, 500000], [0, 500000], '--', color='#da7336')
        ax.set(title=NAMES[key], xlabel='Gerçek fiyat', xlim=(0, 520000), ylim=(0, 700000))
    axes[0].set_ylabel('Tahmin')
    fig.tight_layout()
    save_current_figure(figures / 'reg_actual_vs_predicted.png')
    bands = pd.qcut(y_test, 4, labels=['En ucuz %25', 'Orta-alt', 'Orta-üst', 'En pahalı %25'])
    band_error = (table.actual - table[winner]).abs().groupby(bands, observed=True).mean()
    band_error.rename('mae').to_csv(tables / 'reg_errors_by_band.csv', index_label='band')

    summary = {
        'rows': len(data), 'train_rows': len(train), 'test_rows': len(test),
        'missing_bedrooms': int(data.total_bedrooms.isna().sum()),
        'capped_rows': int((data[TARGET] >= 500001).sum()),
        'models': rows, 'selected_by_train_cv': winner,
        'vif_before': vif_before.round(1).to_dict(), 'vif_after': vif_after.round(1).to_dict(),
        'band_mae': band_error.to_dict(),
        'top_shap': top_shap, 'top_permutation': top_permutation,
    }
    (out / 'regression_results.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary
