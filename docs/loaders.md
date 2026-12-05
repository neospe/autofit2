# Loaders

A target's `loader` is a list of Python expressions. Each returns a list of `{'text': ..., 'label': ...}`
dictionaries:

```json
"loader": [
  "hf('tdavidson/hate_speech_offensive', text='tweet', label='class', labels={0: 1, 1: 1, 2: 0})",
  "csv('extra.csv')"
]
```

How the loaders' data is split into training and evaluation data is described under
[Configuration](configuration.md#training-and-evaluation-data).

## Built-in loaders

`hf(name, split='train', text='text', label='label', labels=None, subset=None, revision=None)`
:   A dataset from the Hugging Face Hub, or a local dataset folder, loaded with `datasets.load_dataset`.
    `text` and `label` name the columns. Pin a `revision` for reproducible runs.

`csv(path, text='text', label='label', labels=None, sep=',')`
:   A local CSV file with a header row; `sep='\t'` for TSV. Labels that look like numbers are read as ints.

`jsonl(path, text='text', label='label', labels=None)`
:   A local file with one JSON object per line.

All three strip trailing whitespace from texts and leave out empty texts. Labels must be ints or strings.

## Mapping labels

`labels` maps a dataset's labels to classes. It can:

- **name** them: `{0: 'hate', 1: 'offensive', 2: 'neither'}`,
- **merge** them: `{0: 1, 1: 1, 2: 0}` (hate and offensive become 1, neither 0),
- **select** them: texts whose label isn't in the mapping are left out, so `{'negative': 1, 'positive': 0}`
  drops `neutral`.

Without `labels`, the dataset's labels are the classes. A target can have
[more than two classes](classes.md).

## Expressions

A loader is evaluated as a Python expression, with the loaders above and Python's builtins. This filters,
transforms and combines data in place:

```json
"loader": [
  "[r for r in csv('posts.csv', labels={'spam': 1, 'ham': 0}) if len(r['text']) < 280]",
  "[{'text': r['text'].lower(), 'label': r['label']} for r in hf('some/dataset')]",
  "hf('some/dataset') + jsonl('extra.jsonl')"
]
```

The expression sees the loaded rows: `text`, and the label already mapped to its class. For anything that
needs other columns of the dataset, prepare a CSV or JSONL file first.

!!! warning "A config is code"
    Loaders are evaluated with Python's `eval`. Only run configs you trust.

## off-load

With `pip install "autofit2[off-load]"`, the loaders of [off-load](https://off-load.readthedocs.io/) are
available as well, for 43 hate speech and offensive language datasets in 18 languages:

```json
"loader": ["en_hate1()", "el_offense20()", "hasoc2020('de')"]
```

Their data isn't included; see off-load's [usage](https://off-load.readthedocs.io/usage/) for where the files
go. To load from a MongoDB data lake instead, set `DATALAKE_ADDR`.

The datasets' label names (`OFF`, `neither`, `HOF`, ...) are mapped to 0 and 1 with off-load's
[binary mapping](https://off-load.readthedocs.io/labels/). The mapping is applied after the whole expression
is evaluated, so an expression around an off-load loader still sees the dataset's own labels:

```json
"loader": ["[{'text': item['text'], 'label': int(item['label'] == 'HOF')} for item in hasoc2020('de')]"]
```

Labels that aren't in off-load's mapping are left as they are.
