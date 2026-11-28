"""Regrade two fixed edit sizes from archived object costs."""
from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
gallery = here.parents[2] / 'height_profiles/movies/gallery'
keys = ['category', 'object', 'sample']
cost = pd.read_csv(gallery / 'costs.csv')
movie = pd.read_csv(gallery.parent / 'costs.csv').query("panel == 'new'")
weights = pd.read_csv(gallery / 'assignments.csv').rename(columns={'timing_sign_eeg_size': 'schedule_weight'})
rows = cost.merge(movie[keys + ['local', 'swapped']], on=keys, validate='one_to_one')
rows = rows.merge(weights[['category', 'margin', 'schedule_weight']], on='category', validate='many_to_one')
assert len(rows) == len(cost) == 244 and rows.category.nunique() == 61
assert rows.groupby(['category','sample']).size().eq(2).all()
assert (rows[['margin', 'schedule_weight']] != 0).all().all()
np.testing.assert_allclose(rows.hard, np.where(rows.margin > 0, rows.local, rows.swapped))
rows['hard_schedule'] = np.where(rows.schedule_weight > 0, rows.local, rows.swapped)
rows['random_full'] = (rows.local + rows.swapped) / 2
rows['random_scaled'] = (rows.eeg + rows.reversed) / 2
records = []
for sample, group in rows.groupby('sample'):
    for size, arms in [('scaled', ['eeg', 'timing_sign_eeg_size', 'random_scaled']),
                       ('full', ['hard', 'hard_schedule', 'random_full'])]:
        values = group.groupby('category')[arms].mean().to_numpy()
        indices = np.random.default_rng(261145).integers(len(values), size=(10000, len(values)))
        draws = values[indices].mean(axis=1)
        means = values.mean(axis=0)
        for name, i, j in [('EEG vs random',0,2), ('schedule vs random',1,2), ('EEG vs schedule',0,1)]:
            bounds = np.quantile(100*(1-draws[:,i]/draws[:,j]), [.005,.995])
            records.append([sample,size,name,100*(1-means[i]/means[j]),*bounds])
result = pd.DataFrame(records, columns=['sample','size','comparison','percent','lower99','upper99'])
result.to_csv(here/'scores.csv',index=False)
print(result.round(2).to_string(index=False))
