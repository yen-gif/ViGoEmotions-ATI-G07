"""Export archived probabilities and decisions to text-free, per-sample CSV files."""
import csv
import io
import json
import zipfile
from pathlib import Path
import numpy as np


def write_csv(archive, output):
    with np.load(archive, allow_pickle=False) as data:
        scores, truth = data['probability'], data['y_true']
        decisions = {'pred_fixed': data['pred_fixed'] if 'pred_fixed' in data else scores >= 0.5}
        for name in ('pred_global', 'pred_per_label'):
            if name in data:
                decisions[name] = data[name]
        with output.open('w', newline='', encoding='utf8') as handle:
            writer = csv.writer(handle)
            writer.writerow(['sample_id', 'true_label_vector', 'probability_vector', *decisions, 'label_cardinality'])
            for i, sample in enumerate(data['sample_id']):
                vector = lambda items: json.dumps(items.tolist(), separators=(',', ':'))
                writer.writerow([str(sample), vector(truth[i]), vector(scores[i]),
                                 *(vector(pred[i].astype('uint8')) for pred in decisions.values()), int(truth[i].sum())])
        return data['label_names'].tolist() if 'label_names' in data else None


def main(code):
    results = code / 'results'
    dest = results / 'predictions'
    dest.mkdir(exist_ok=True)
    for study in ('rq1', 'rq3_cpu'):
        for source in sorted((results / study / 'predictions').glob('*.npz')):
            labels = write_csv(source, dest / f'{study}_{source.stem}.csv')
    (dest / 'label_order.json').write_text(json.dumps(labels, indent=2) + '\n')
    write_csv(results / 'cpu_refit' / 'refit_validation.npz', dest / 'linear_refit_validation.csv')
    write_csv(results / 'linear_control' / 'test.npz', dest / 'linear_control_test.csv')
    with zipfile.ZipFile(code / 'midterm' / 'ViGoEmotions_KetQua_Midterm.zip') as archive:
        members = [n for n in archive.namelist() if n.endswith('/validation_probabilities.npz')]
        for member in members:
            model = Path(member).parent.name
            source = io.BytesIO(archive.read(member))
            if model == 'bilstm':
                source = io.BytesIO(archive.read(str(Path(member).parents[1] / 'rq1_validation_predictions.npz')))
            write_csv(source, dest / f'midterm_{model}_validation.csv')


if __name__ == '__main__':
    main(Path(__file__).resolve().parents[1])
