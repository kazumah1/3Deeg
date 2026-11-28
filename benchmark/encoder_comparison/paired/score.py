"""Evaluate frozen pair assignments at the existing decoder's edit sizes."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

def evaluate(submission, folder):
    queries = pd.read_csv(folder / 'queries.csv').set_index('pair')
    picks = pd.read_csv(submission).set_index('pair')
    assert queries.index.is_unique
    if not picks.index.is_unique or set(picks.index) != set(queries.index):
        raise ValueError('Submit every pair exactly once.')
    answer = picks.loc[queries.index, 'picked_movie_a']
    if not ((answer == queries.movie_1) | (answer == queries.movie_2)).all():
        raise ValueError('Select one of the two listed movies for each pair.')
    queries['correct'] = answer == queries.eeg_a
    costs = pd.read_csv(folder / 'grading.csv')
    joined = costs.join(queries[['panel','category','correct']], on='pair', validate='many_to_one')
    draws = np.random.default_rng(291607).integers(61, size=(10000,61))
    result = {}
    for (panel, sample), rows in joined.groupby(['panel','sample']):
        rows = rows.sort_values('category')
        assert len(rows)==61 and rows.category.is_unique
        own = np.where(rows.correct,rows.linked,rows.exchanged)
        reversed_loss = np.where(rows.correct,rows.exchanged,rows.linked)
        stats = {'correct':int(rows.correct.sum()), 'pairs':len(rows)}
        for name, ref in [('baseline',rows.baseline),('unchanged',rows.unchanged),('reversed',reversed_loss)]:
            ref = np.asarray(ref)
            gain = 100*(1-own[draws].mean(1)/ref[draws].mean(1))
            stats[name] = [100*(1-own.mean()/ref.mean()), *np.quantile(gain,[.005,.995])]
        result.setdefault(panel,{})[sample] = stats
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('submission',type=Path)
    print(json.dumps(evaluate(parser.parse_args().submission, Path(__file__).resolve().parent),indent=2))
