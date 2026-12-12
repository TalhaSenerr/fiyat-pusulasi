"""Problem 1 ön işlemesi. Hepsi Pipeline içinde, yani kurallar sadece eğitim verisinden öğreniliyor."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

FEATURES = [
    'battery_power', 'blue', 'clock_speed', 'dual_sim', 'fc', 'four_g',
    'int_memory', 'm_dep', 'mobile_wt', 'n_cores', 'pc', 'px_height',
    'px_width', 'ram', 'sc_h', 'sc_w', 'talk_time', 'three_g',
    'touch_screen', 'wifi',
]
BINARY = ['blue', 'dual_sim', 'four_g', 'three_g', 'touch_screen', 'wifi']
NUMERIC = [name for name in FEATURES if name not in BINARY]
CLASS_NAMES = ['Düşük', 'Orta', 'Yüksek', 'Çok yüksek']


class InvalidMeasurements(TransformerMixin, BaseEstimator):
    """Ekran ölçüsü 0 olamayacağı için bu değerleri eksik sayıyorum.

    Kamerada (fc/pc) 0 "kamera yok" demek olabilir, onlara dokunmuyorum.
    Veri kaynağında böyle bir açıklama yok, bu benim varsayımım.
    """

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self)
        result = X.loc[:, self.feature_names_in_].copy()
        for name in ['px_height', 'sc_w']:
            result.loc[result[name] <= 0, name] = np.nan
        return result

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        return self.feature_names_in_


class IQRClipper(TransformerMixin, BaseEstimator):
    """Aykırı değerleri Q1-3*IQR ve Q3+3*IQR sınırına çekiyorum.

    Satır silmiyorum. Sınırlar eğitim verisinden geliyor. IQR 0 ise sütuna dokunmuyorum.
    """

    def __init__(self, factor=3.0):
        self.factor = factor

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=float)
        if hasattr(X, 'columns'):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        q1, q3 = np.quantile(values, [0.25, 0.75], axis=0)
        iqr = q3 - q1
        self.lower_ = np.where(iqr > 0, q1 - self.factor * iqr, -np.inf)
        self.upper_ = np.where(iqr > 0, q3 + self.factor * iqr, np.inf)
        self.n_features_in_ = values.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self)
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        return np.asarray(input_features if input_features is not None else
                          getattr(self, 'feature_names_in_',
                                  [f'x{i}' for i in range(self.n_features_in_)]), dtype=object)


def make_preprocessor():
    numeric = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('outliers', IQRClipper(factor=3.0)),
        ('scale', StandardScaler()),
    ])
    binary = Pipeline([('impute', SimpleImputer(strategy='most_frequent'))])
    columns = ColumnTransformer([
        ('numeric', numeric, NUMERIC), ('binary', binary, BINARY),
    ], verbose_feature_names_out=False)
    return Pipeline([('domain', InvalidMeasurements()), ('columns', columns)]).set_output(transform='pandas')


def transformed_frame(pipeline, X):
    preprocessor = pipeline.named_steps['preprocess']
    return pd.DataFrame(preprocessor.transform(X), index=X.index,
                        columns=preprocessor.get_feature_names_out())
