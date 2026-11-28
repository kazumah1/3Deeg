"""Reuse the candidate decoder and recalibrate its confidence for each viewer half."""
import contextlib
import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('gallery_pipeline',HERE.parent/'run.py')
pipeline=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)
for label,indices in [('A',list(range(0,10,2))),('B',list(range(1,10,2)))]:
    dest=HERE/label
    dest.mkdir(exist_ok=True)
    with (dest/'results.json').open('w') as stream,contextlib.redirect_stdout(stream):
        pipeline.main(indices,dest)
