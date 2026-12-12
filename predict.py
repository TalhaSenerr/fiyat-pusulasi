"""Kaydettiğim modelle yeni telefonların fiyat sınıfını tahmin eder."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.preprocessing import FEATURES
from src.project import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'data/test.csv')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/tables/yeni_tahminler.csv')
    parser.add_argument('--model', choices=['logistic', 'lightgbm', 'mlp'])
    args = parser.parse_args()
    selected = args.model or json.loads((ROOT / 'outputs/results.json').read_text(
        encoding='utf-8'))['selected_by_train_cv']
    data = pd.read_csv(args.input)
    missing = set(FEATURES) - set(data.columns)
    if missing:
        parser.error(f'Eksik özellik sütunları: {sorted(missing)}')
    if args.input.resolve() == args.output.resolve():
        parser.error('Girdi dosyasının üzerine yazılamaz.')
    pipeline = joblib.load(ROOT / f'outputs/models/{selected}.joblib')
    probability = pipeline.predict_proba(data[FEATURES])
    output = pd.DataFrame({'price_range': probability.argmax(axis=1)})
    if 'id' in data:
        output.insert(0, 'id', data.id)
    for k in range(4):
        output[f'probability_{k}'] = probability[:, k]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(f'{len(output)} tahmin kaydedildi: {args.output}')


if __name__ == '__main__':
    main()
