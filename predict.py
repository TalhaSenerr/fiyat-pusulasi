"""Kaydettiğim modelle yeni telefonların fiyat sınıfını tahmin eder."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.preprocessing import FEATURES
from src.project import MODEL_NAMES, ROOT


def predict_file(input_path, output_path, model=None, root=ROOT):
    selected = model or json.loads((root / 'outputs/results.json').read_text(
        encoding='utf-8'))['selected_by_train_cv']
    input_path, output_path = Path(input_path), Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError('Girdi dosyasının üzerine yazılamaz.')
    data = pd.read_csv(input_path)
    missing = set(FEATURES) - set(data.columns)
    if missing:
        raise ValueError(f'Eksik özellik sütunları: {sorted(missing)}')
    pipeline = joblib.load(root / f'outputs/models/{selected}.joblib')
    probability = pipeline.predict_proba(data[FEATURES])
    output = pd.DataFrame({'price_range': probability.argmax(axis=1)})
    if 'id' in data:
        output.insert(0, 'id', data.id)
    for k in range(4):
        output[f'probability_{k}'] = probability[:, k]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'data/test.csv')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/tables/yeni_tahminler.csv')
    parser.add_argument('--model', choices=list(MODEL_NAMES))
    args = parser.parse_args()
    try:
        output = predict_file(args.input, args.output, args.model)
    except ValueError as error:
        parser.error(str(error))
    print(f'{len(output)} tahmin kaydedildi: {args.output}')


if __name__ == '__main__':
    main()
