# Configuration

A config is a JSON file with tasks, languages per task, and targets per language:

```json
{
  "<task>": {
    "<language>": {
      "base": {
        "model file": "<model>",
        "model type": "<string>",
        "pretraining task": "<string>",
        "downstream task": "<string>"
      },
      "targets": {
        "<target>": {
          "description": "<string>",
          "link": "<url>",
          "options": {},
          "loader": ["<loader>", "..."]
        }
      }
    }
  }
}
```

Run it with:

```bash
autofit2 myproject.json
```

## Tasks and languages

The task (e.g. `mod` for moderation) and the language code (e.g. `en`, or `multi` for multilingual data) name
the model and select the data for the [bias evaluation](model-cards.md#bias-evaluation): `eval-data/<language>-corpus.tsv`,
or all languages for `multi`.

## Base model

| Key | Description |
|---|---|
| `model file` | The sentence-transformers model to fine-tune: a name on the Hugging Face Hub (`sentence-transformers/all-MiniLM-L6-v2`) or a local folder without a trailing slash (`models-in/paraphrase-multilingual-MiniLM-L12-v2`). |
| `model type` | e.g. `bert`. Copied to the model card. |
| `pretraining task` | e.g. `sentence similarity`. Copied to the model card. |
| `downstream task` | e.g. `binary text classification`. Copied to the model card. |

## Target types

A target's key decides what it produces.

`all`
:   A base model. Trains on all of the data and writes the embedding, the classifier and the model card. The
    model ID is `<config name>-<task>-<language>`, e.g. `demo-mod-en` for `demo.json`, so the config's file
    name should stay the same between runs.

`custom`
:   A custom model, usually trained on the embedding of an earlier `all` model. Writes the same files as `all`.
    The model ID is a random 16-character hex string, e.g. `6dc0f3c1cdf79aa8`.

`benchmark 1`, `benchmark 2`, ...
:   A benchmark. Trains and scores a model, but writes no model files. The scores go into the log and into the
    model card of the `all` target in the same language block.

A config needs an `all` or a `custom` target, and can't have both: base models and custom models are trained in
separate runs. Benchmarks are optional and go before the `all` target, since its model card collects their
scores.

## Training and evaluation data

How a target's data is split depends on its loaders:

| Target | Loaders | Training data | Evaluation data |
|---|---|---|---|
| `all` | any number | all data | all data (self-consistency) |
| other | two | the first loader | the second loader |
| other | one, or more than two | 70% | 30% |

For `all`, the evaluation on the training data is a self-consistency check. autofit2 prints a warning if
accuracy or F1 is 0.9 or lower.

## Options

| Option | Type | Default | Description |
|---|---|---|---|
| `train embedding` | bool | `true` | Fine-tune the embedding. With `false`, only the classifier is trained, on the base model's embeddings. |
| `base clf` | string | — | ID of a classifier in `models-in/` (`<id>.joblib`) to continue training from. |
| `sample ratio` | float | `1.0` | Random share of the data to use, e.g. `0.5` for half. Applied before the split; not used for targets with two loaders. |
| `embedding sample ratio` | float | `1.0` | Share of the training pairs used for fine-tuning the embedding, e.g. `0.1`. The classifier still sees all training data. |
| `neutral class` | int or string | `0` for classes 0 and 1 | The class of harmless texts, for the [bias evaluation](model-cards.md#bias-evaluation). |
| `mask shortcuts` | bool | `false` | Detect shortcut words, remove them from the training texts and fine-tune again. See [Shortcut detection](shortcuts.md). |

A custom model on an existing embedding, which only trains a classifier:

```json
"custom": {
  "options": {"train embedding": false},
  "loader": ["hf('some/dataset')"]
}
```

with `models-in/demo-mod-en` as the base `model file`.

## Example

A Greek moderation model with one benchmark, using loaders from [off-load](https://off-load.readthedocs.io/):

```json
{
  "mod": {
    "el": {
      "base": {
        "model file": "models-in/paraphrase-multilingual-MiniLM-L12-v2",
        "model type": "bert",
        "pretraining task": "sentence similarity",
        "downstream task": "binary text classification"
      },
      "targets": {
        "benchmark 1": {
          "description": "Pitenis et al. - Offensive Language Identification in Greek",
          "link": "https://arxiv.org/abs/2003.07459",
          "loader": [
            "el_offense20(files=['offenseval2020-greek/offenseval-gr-training-v1/offenseval-gr-training-v1.tsv'])",
            "el_offense20(files=['offenseval2020-greek/offenseval-gr-testsetv1/offenseval-gr-test-v1-combined.tsv'])"
          ]
        },
        "all": {
          "loader": ["el_offense20()"]
        }
      }
    }
  }
}
```

The benchmark trains on the official training set and scores on the test set. The `all` target then trains
the production model on all of the data. More examples are in
[`examples/`](https://github.com/neospe/autofit2/tree/master/examples).

## Files and folders

autofit2 works in the current directory:

| Path | Content |
|---|---|
| `models-in/` | base models, and the models trained by autofit2 (embedding folder, `.joblib` classifier, model card) |
| `models-out/` | model cards |
| `history/` | finished configs and their logs |
| `eval-data/` | optional: your own bias evaluation data, used instead of the included data |
| `wordlists/<language>/` | words the model may rely on, for [shortcut masking](shortcuts.md) |

## Resuming

A run of `all` targets logs each finished target to `<config name>.log`. If a run stops, continue after the
last finished target with:

```bash
autofit2 myproject.json resume
```

When the run finishes, the config and the log are moved to `history/`.

## Errors

autofit2 stops with a `config error` if:

- the config has both `all` and `custom` targets, or neither,
- a target's data has fewer than two classes,
- a target's classes mix ints and strings (map them with [`labels`](loaders.md#mapping-labels)),
- `mask shortcuts` is set but `wordlists/<language>/` is empty.
