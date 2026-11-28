"""generic data loaders for the "loader" entries of a config, e.g.

    "loader": ["hf('tdavidson/hate_speech_offensive', text='tweet', label='class', labels={0: 1, 1: 1, 2: 0})"]

Each returns a list of {'text': str, 'label': class}, with classes as ints or strings, e.g. 0 and 1, or 'sports' and
'politics'. labels maps the dataset's labels to classes; texts with a label missing from it are left out, which
selects classes, e.g. labels={'positive': 1, 'negative': 0} drops 'neutral'. Without labels, the dataset's labels
are the classes.
"""

import json

import pandas as pd


def _rows(texts, labels, mapping):
    data = []
    for text, label in zip(texts, labels):
        text = str(text).rstrip()
        if mapping is not None:
            if label not in mapping:
                continue
            label = mapping[label]
        if isinstance(label, bool) or not isinstance(label, (int, str)):
            raise ValueError(f'label {label!r} is neither an int nor a string, map it with labels={{...}}')
        if text:
            data.append({'text': text, 'label': label})
    return data


def hf(name, split='train', text='text', label='label', labels=None, subset=None, revision=None):
    """a dataset from the hugging face hub (or a local folder), via datasets.load_dataset"""
    from datasets import load_dataset
    ds = load_dataset(name, subset, split=split, revision=revision)
    return _rows(ds[text], ds[label], labels)


def csv(path, text='text', label='label', labels=None, sep=','):
    """a local csv or tsv file (sep='\\t') with a header row"""
    df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)
    if labels is None:  # labels as in the file, numbers as ints
        return _rows(df[text], [int(v) if v.lstrip('-').isdigit() else v for v in df[label]], None)
    return _rows(df[text], df[label], {str(k): v for k, v in labels.items()})


def jsonl(path, text='text', label='label', labels=None):
    """a local file with one json object per line"""
    with open(path, encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return _rows([r[text] for r in rows], [r[label] for r in rows], labels)
