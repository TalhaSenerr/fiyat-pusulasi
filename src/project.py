"""Telefon fiyat sınıfı tahmini. Veri kontrolü, 3 model, metrikler, SHAP ve permutation."""

import hashlib
import importlib.metadata
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, auc, average_precision_score,
    classification_report, confusion_matrix, f1_score, log_loss,
    precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize

from .preprocessing import (
    BINARY, CLASS_NAMES, FEATURES, NUMERIC, transformed_frame, make_preprocessor,
)

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
MODEL_NAMES = {'logistic': 'Lojistik Regresyon', 'lightgbm': 'LightGBM',
               'mlp': 'Yapay Sinir Ağı (MLP)'}
COLORS = ['#2563a6', '#da7336', '#359574', '#9a5ca0']
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
    'axes.spines.right': False, 'figure.facecolor': 'white', 'savefig.facecolor': 'white',
})


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding='utf-8')


def load_data(root=ROOT):
    train = pd.read_csv(root / 'data/train.csv')
    unlabelled = pd.read_csv(root / 'data/test.csv')
    if set(train.columns) != set(FEATURES + ['price_range']):
        raise ValueError('train.csv sütunları beklenen kaynak şemasıyla uyuşmuyor.')
    if set(unlabelled.columns) != set(FEATURES + ['id']):
        raise ValueError('test.csv sütunları beklenen kaynak şemasıyla uyuşmuyor.')
    if set(train.price_range) != {0, 1, 2, 3}:
        raise ValueError('Beklenen fiyat sınıfları 0, 1, 2, 3.')
    if not all(pd.api.types.is_numeric_dtype(train[c]) for c in train):
        raise ValueError('Bütün sütunların sayısal olması gerekiyor.')
    if not np.isfinite(train[FEATURES].to_numpy(dtype=float)[
            ~np.isnan(train[FEATURES].to_numpy(dtype=float))]).all():
        raise ValueError('Sonsuz değer bulundu.')
    for name in BINARY:
        if not set(train[name].dropna()).issubset({0, 1}):
            raise ValueError(f'{name} ikili kodlaması bozuk.')
    # Aynı satır hem eğitime hem teste düşmesin diye tekrar kontrolü yapıyorum.
    if train.duplicated(subset=FEATURES).any():
        raise ValueError('Tekrarlanan girdi var; önce grup bazlı ayırma gerekir.')
    return train, unlabelled


def score_predictions(y, probabilities):
    prediction = np.asarray(probabilities).argmax(axis=1)
    binary_y = label_binarize(y, classes=[0, 1, 2, 3])
    pr_areas = []
    for k in range(4):
        p, r, _ = precision_recall_curve(binary_y[:, k], probabilities[:, k])
        pr_areas.append(auc(r, p))
    return {
        'accuracy': accuracy_score(y, prediction),
        'precision_macro': precision_score(y, prediction, average='macro', zero_division=0),
        'recall_macro': recall_score(y, prediction, average='macro', zero_division=0),
        'f1_macro': f1_score(y, prediction, average='macro', zero_division=0),
        'roc_auc_ovr_macro': roc_auc_score(y, probabilities, multi_class='ovr', average='macro'),
        'pr_auc_ovr_macro': float(np.mean(pr_areas)),
        'average_precision_macro': average_precision_score(binary_y, probabilities, average='macro'),
        'log_loss': log_loss(y, probabilities, labels=[0, 1, 2, 3]),
    }


def model_specs():
    return {
        'logistic': (
            LogisticRegression(max_iter=10000, solver='lbfgs', random_state=SEED),
            {'model__C': [0.1, 1.0, 10.0, 100.0, 1000.0]},
        ),
        'lightgbm': (
            LGBMClassifier(objective='multiclass', num_class=4, n_estimators=200,
                           learning_rate=0.05, max_depth=-1, min_child_samples=20,
                           random_state=SEED, n_jobs=1, verbosity=-1,
                           deterministic=True, force_col_wise=True),
            {'model__num_leaves': [3, 7, 15, 31]},
        ),
        'mlp': (
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=3000, random_state=SEED),
            {'model__alpha': [0.001, 0.1, 1.0, 3.0, 10.0]},
        ),
    }


def save_figure(path, fig=None):
    fig = fig or plt.gcf()
    fig.savefig(path, dpi=170, bbox_inches='tight')
    plt.close(fig)


def explanation(pipeline, X_train, X_test, key, figures, tables):
    """SHAP hesabı. Katkıların toplamı model çıktısını veriyor mu diye de kontrol ediyorum.

    Lojistik ve LightGBM'de ham sınıf skorunu, MLP'de olasılığı açıklıyor.
    """
    training = transformed_frame(pipeline, X_train)
    explained = transformed_frame(pipeline, X_test)
    model = pipeline.named_steps['model']
    if key == 'logistic':
        background = training.sample(n=min(200, len(training)), random_state=SEED)
        masker = shap.maskers.Independent(background, max_samples=len(background))
        explainer = shap.LinearExplainer(model, masker)
        values = explainer.shap_values(explained)
        bases = np.asarray(explainer.expected_value)
        raw = model.decision_function(explained)
    elif key == 'lightgbm':
        explainer = shap.TreeExplainer(model, model_output='raw')
        values = explainer.shap_values(explained)
        bases = np.asarray(explainer.expected_value)
        raw = model.predict(explained, raw_score=True)
    else:
        def predict(array):
            return model.predict_proba(pd.DataFrame(array, columns=explained.columns))

        background = training.sample(n=100, random_state=SEED)
        masker = shap.maskers.Independent(background, max_samples=len(background))
        explainer = shap.PermutationExplainer(predict, masker, seed=SEED)
        result = explainer(explained, max_evals=500, silent=True)
        values, bases = result.values, result.base_values[0]
        raw = model.predict_proba(explained)
    if isinstance(values, list):
        values = np.stack(values, axis=2)
    values = np.asarray(values)
    expected_shape = (len(X_test), len(FEATURES), 4)
    if values.shape != expected_shape:
        raise ValueError(f'Beklenmeyen SHAP şekli: {values.shape}, {expected_shape}')
    max_error = float(np.max(np.abs(values.sum(axis=1) + bases - raw)))
    if max_error > 1e-5:
        raise ValueError(f'SHAP toplamsallık kontrolü başarısız: {max_error}')
    mean_abs = np.abs(values).mean(axis=(0, 2))
    ranking = pd.DataFrame({'feature': explained.columns, 'mean_abs_shap': mean_abs})
    ranking = ranking.sort_values('mean_abs_shap', ascending=False)
    ranking.to_csv(tables / f'shap_{key}.csv', index=False)
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    subset = ranking.head(10).iloc[::-1]
    ax.barh(subset.feature, subset.mean_abs_shap, color=COLORS[0])
    unit = 'olasılık' if key == 'mlp' else 'ham sınıf skoru'
    ax.set(xlabel=f'Ortalama |SHAP| ({unit})',
           title=f'{MODEL_NAMES[key]} - tüm sınıflarda önem')
    save_figure(figures / f'shap_global_{key}.png', fig)
    for k in range(4):
        shap.summary_plot(values[:, :, k], explained, max_display=10,
                          show=False, plot_size=(8.6, 4.8), rng=np.random.default_rng(SEED))
        plt.title(f'{MODEL_NAMES[key]} - {CLASS_NAMES[k]} sınıfı ({k})')
        plt.xlabel(f'SHAP değeri ({unit} katkısı)')
        save_figure(figures / f'shap_summary_{key}_class_{k}.png')
    return {'top_features': ranking.head(5).feature.tolist(),
            'additivity_max_error': max_error,
            'n_explained': len(explained),
            'output_space': 'probability' if key == 'mlp' else 'raw_class_score',
            'background': {'logistic': '200 training rows / linear',
                           'lightgbm': 'tree_path_dependent / training leaf counts',
                           'mlp': '100 training rows / permutation'}[key]}


def run_project(root=ROOT):
    np.random.seed(SEED)
    root = Path(root)
    out = root / 'outputs'
    figures, tables, models = (out / name for name in ['figures', 'tables', 'models'])
    for folder in [figures, tables, models]:
        folder.mkdir(parents=True, exist_ok=True)
    train, unlabelled = load_data(root)
    X, y = train[FEATURES], train.price_range
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    pd.DataFrame({'source_row': train.index, 'split': np.where(
        train.index.isin(X_test.index), 'holdout_test', 'train')}).to_csv(
            tables / 'split_manifest.csv', index=False)
    source = json.loads((root / 'data/source_verification.json').read_text(encoding='utf-8'))
    # CSV sonradan değiştiyse hata versin diye dosya özetlerini karşılaştırıyorum.
    for name, expected in source['file_sha256'].items():
        actual = hashlib.sha256((root / 'data' / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'{name} kaynak doğrulamasından sonra değişmiş.')
    stats = {
        'rows_labelled': len(train), 'rows_unlabelled': len(unlabelled),
        'features': len(FEATURES), 'class_counts': y.value_counts().sort_index().to_dict(),
        'missing_cells_raw': int(train.isna().sum().sum()),
        'duplicates': int(train.duplicated().sum()),
        'invalid_zero_counts': {name: int((train[name] <= 0).sum())
                                for name in ['px_height', 'sc_w']},
        'train_rows': len(X_train), 'holdout_rows': len(X_test),
        'train_class_counts': y_train.value_counts().sort_index().to_dict(),
        'holdout_class_counts': y_test.value_counts().sort_index().to_dict(),
        'random_state': SEED, 'source': source['page'],
    }
    train.describe().T.to_csv(tables / 'data_summary.csv')
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].bar(CLASS_NAMES, y.value_counts().sort_index(), color=COLORS)
    axes[0].set(title='Fiyat sınıfları dengeli', ylabel='Telefon sayısı')
    axes[1].boxplot([train.loc[y == k, 'ram'] for k in range(4)], tick_labels=CLASS_NAMES)
    axes[1].set(title='Fiyat sınıfına göre RAM', ylabel='RAM (MB)')
    fig.tight_layout()
    save_figure(figures / 'data_overview.png', fig)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fits, searches, cv_rows = {}, {}, []
    # Modeli sadece eğitim verisindeki CV sonucuna göre seçiyorum, teste bakmıyorum.
    for key, (estimator, grid) in model_specs().items():
        print(f'[Eğitim] {MODEL_NAMES[key]}: 5 katlı CV', flush=True)
        pipeline = Pipeline([('preprocess', make_preprocessor()), ('model', estimator)])
        search = GridSearchCV(pipeline, grid, scoring='f1_macro', cv=cv,
                              n_jobs=1, refit=True, error_score='raise', return_train_score=True)
        started = time.perf_counter()
        search.fit(X_train, y_train)
        elapsed = time.perf_counter() - started
        searches[key], fits[key] = search, search.best_estimator_
        pd.DataFrame(search.cv_results_).to_csv(tables / f'cv_{key}.csv', index=False)
        best = search.best_index_
        cv_rows.append({'model': key, 'name': MODEL_NAMES[key],
                        'cv_f1_mean': float(search.best_score_),
                        'cv_f1_std': float(search.cv_results_['std_test_score'][best]),
                        'best_params': search.best_params_, 'fit_seconds': elapsed})
        joblib.dump(search.best_estimator_, models / f'{key}.joblib')
    winner = max(cv_rows, key=lambda row: row['cv_f1_mean'])['model']
    all_scores, explanation_info, permutation_info, preprocessing_info = [], {}, {}, {}
    probabilities_by_model = {}
    for row in cv_rows:
        key = row['model']
        pipeline = fits[key]
        print(f'[Analiz] {MODEL_NAMES[key]}: test, permutation ve SHAP', flush=True)
        probabilities = pipeline.predict_proba(X_test)
        probabilities_by_model[key] = probabilities
        predicted = probabilities.argmax(axis=1)
        scores = score_predictions(y_test, probabilities)
        all_scores.append({**row, **scores})
        report = classification_report(y_test, predicted, labels=[0, 1, 2, 3],
                                       target_names=CLASS_NAMES, output_dict=True, zero_division=0)
        write_json(tables / f'classification_{key}.json', report)
        prediction_table = X_test.copy()
        prediction_table.insert(0, 'source_row', X_test.index)
        prediction_table['actual'] = y_test
        prediction_table['predicted'] = predicted
        prediction_table['correct'] = y_test.to_numpy() == predicted
        for k in range(4):
            prediction_table[f'probability_{k}'] = probabilities[:, k]
        prediction_table.to_csv(tables / f'holdout_predictions_{key}.csv', index=False)
        prediction_table.loc[~prediction_table.correct].to_csv(tables / f'errors_{key}.csv', index=False)
        matrix = confusion_matrix(y_test, predicted, labels=[0, 1, 2, 3])
        fig, ax = plt.subplots(figsize=(5.5, 4.6))
        ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES).plot(
            ax=ax, cmap='Blues', colorbar=False)
        ax.set(title=f'{MODEL_NAMES[key]} - test ({len(y_test)} telefon)',
               xlabel='Tahmin edilen sınıf', ylabel='Gerçek sınıf')
        save_figure(figures / f'confusion_{key}.png', fig)
        permutation = permutation_importance(pipeline, X_test, y_test, n_repeats=10,
                                              random_state=SEED, scoring='f1_macro', n_jobs=1)
        importance = pd.DataFrame({'feature': FEATURES, 'f1_drop_mean': permutation.importances_mean,
                                   'f1_drop_std': permutation.importances_std})
        importance = importance.sort_values('f1_drop_mean', ascending=False)
        importance.to_csv(tables / f'permutation_{key}.csv', index=False)
        subset = importance.head(10).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8.6, 4.8))
        ax.barh(subset.feature, subset.f1_drop_mean, xerr=subset.f1_drop_std,
                color=COLORS[2], capsize=3)
        ax.axvline(0, color='#777777', linewidth=0.7)
        ax.set(title=f'{MODEL_NAMES[key]} - Permutation Importance',
               xlabel='Sütun karıştırılınca macro F1 düşüşü (10 tekrar; ±1 std)')
        save_figure(figures / f'permutation_{key}.png', fig)
        permutation_info[key] = importance.head(5).feature.tolist()
        explanation_info[key] = explanation(pipeline, X_train, X_test, key, figures, tables)
        columns = pipeline.named_steps['preprocess'].named_steps['columns']
        numeric = columns.named_transformers_['numeric']
        domain = pipeline.named_steps['preprocess'].named_steps['domain'].transform(X_train)
        imputed = numeric.named_steps['impute'].transform(domain[NUMERIC])
        clipped = numeric.named_steps['outliers'].transform(imputed)
        preprocessing_info[key] = {
            'train_imputation_cells': int(domain.isna().sum().sum()),
            'train_clipped_cells': int((np.asarray(imputed) != np.asarray(clipped)).sum()),
            'numeric_medians': dict(zip(NUMERIC, numeric.named_steps['impute'].statistics_.tolist())),
            'scaler_training_rows': int(numeric.named_steps['scale'].n_samples_seen_),
        }
    scores = pd.DataFrame(all_scores)
    scores.to_csv(tables / 'model_comparison.csv', index=False)
    binary_y = label_binarize(y_test, classes=[0, 1, 2, 3])
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.2))
    axes = axes.ravel()
    axes[3].axis('off')  # 3 model var, 4. kutu boş kalıyor
    for ax, (key, probability) in zip(axes, probabilities_by_model.items()):
        for k in range(4):
            fpr, tpr, _ = roc_curve(binary_y[:, k], probability[:, k])
            ax.plot(fpr, tpr, color=COLORS[k], label=f'{CLASS_NAMES[k]} AUC={auc(fpr,tpr):.3f}')
        ax.plot([0, 1], [0, 1], '--', color='#aaaaaa')
        ax.set(title=MODEL_NAMES[key], xlabel='Yanlış pozitif oranı', ylabel='Doğru pozitif oranı')
        ax.legend(fontsize=8, loc='lower right')
    fig.tight_layout()
    save_figure(figures / 'roc_curves.png', fig)
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.2))
    axes = axes.ravel()
    axes[3].axis('off')
    for ax, (key, probability) in zip(axes, probabilities_by_model.items()):
        for k in range(4):
            precision, recall, _ = precision_recall_curve(binary_y[:, k], probability[:, k])
            ax.plot(recall, precision, color=COLORS[k], label=CLASS_NAMES[k])
        ax.axhline(0.25, linestyle='--', color='#aaaaaa', label='Sınıf oranı: 0.25')
        ax.set(title=MODEL_NAMES[key], xlabel='Recall', ylabel='Precision', ylim=(0, 1.04))
        ax.legend(fontsize=8, loc='lower left')
    fig.tight_layout()
    save_figure(figures / 'pr_curves.png', fig)
    # Kaggle'ın test.csv dosyasında cevap yok, o yüzden sadece tahmin üretiyorum.
    unlabelled_prob = fits[winner].predict_proba(unlabelled[FEATURES])
    unlabelled_predictions = pd.DataFrame({'id': unlabelled.id,
                                           'price_range': unlabelled_prob.argmax(axis=1)})
    for k in range(4):
        unlabelled_predictions[f'probability_{k}'] = unlabelled_prob[:, k]
    unlabelled_predictions.to_csv(tables / 'kaggle_unlabelled_predictions.csv', index=False)
    summary = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'data': stats, 'models': all_scores, 'selected_by_train_cv': winner,
        'explanations': explanation_info, 'permutation_top': permutation_info,
        'preprocessing': preprocessing_info,
        'versions': {p: importlib.metadata.version(p) for p in
                     ['numpy', 'pandas', 'scikit-learn', 'lightgbm', 'shap', 'matplotlib', 'reportlab']},
        'python': platform.python_version(),
        'notes': [
            'PR-AUC: her sınıf için OvR precision-recall eğrisinin trapez alanı; macro ortalama.',
            'Average Precision ayrıca raporlanır; trapez PR-AUC ile aynı metrik değildir.',
            'Önem grafikleri test kümesinde post-hoc analizdir; model seçimine geri beslenmez.',
            'SMOTE uygulanmadı: her eğitim sınıfında 400 örnek var.',
            'İkili sütunlar 0/1 olarak kodlu; yeniden One-Hot kodlama gerekmiyor.',
            'Verinin gerçek piyasa örneklemi veya sentetik oluşu kaynak API ile doğrulanamadı.',
        ],
    }
    write_json(out / 'results.json', summary)
    print(scores[['name', 'cv_f1_mean', 'accuracy', 'f1_macro', 'log_loss']].to_string(index=False), flush=True)
    return summary
