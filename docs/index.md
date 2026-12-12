# autofit2

**Few-shot text classification with sentence-transformers.**

autofit2 trains text classifiers from a JSON config. It fine-tunes a sentence-transformers embedding with
contrastive learning on pairs of texts, the approach of
[SetFit](https://arxiv.org/abs/2209.11055), and trains a logistic regression on the embeddings. Each run
produces a model card with benchmark scores, a bias evaluation and CO₂ emissions. Trained models can be
exported to ONNX and served from a small container.

Example models: moderation classifiers for 18 languages, trained with autofit2
([collection on Hugging Face](https://huggingface.co/collections/neospe/autofit2-moderation)).

- **Few-shot:** contrastive fine-tuning works with a few dozen labeled examples per class.
- **Multilingual:** any sentence-transformers model can be the base, e.g. multilingual MiniLM or E5.
  Bias evaluation data for 50 languages is included.
- **Shortcut detection:** flags words the model learned to rely on more than the base model did, and can
  retrain without them. See [Shortcut detection](shortcuts.md).
- **Model cards:** benchmarks, self-consistency, emissions and a bias evaluation on neutral sentences for
  every model. See [Model cards](model-cards.md).
- **Serving:** ONNX export checked against the original model, and an HTTP server that batches requests on
  CPU or GPUs. See [Export and serving](serving.md).

## Install

```bash
pip install autofit2
```

autofit2 needs Python 3.11 or newer. It installs three commands: `autofit2` (training),
`autofit2-export` and `autofit2-serve`. Use a virtual environment, or install it as a tool with
[uv](https://docs.astral.sh/uv/):

```bash
uv tool install "autofit2[onnx]"
```

Optional extras:

- `autofit2[onnx]`: export to ONNX and serve (`autofit2-export`, `autofit2-serve`).
- `autofit2[off-load]`: the loaders of [off-load](https://off-load.readthedocs.io/) for 43 hate speech
  and offensive language datasets, usable in configs.

## Quickstart

Train an English moderation model on a 2% sample of the
[Davidson et al.](https://huggingface.co/datasets/tdavidson/hate_speech_offensive) dataset, with one
benchmark:

```bash
curl -O https://raw.githubusercontent.com/neospe/autofit2/master/examples/demo.json
autofit2 demo.json
```

The dataset and the base model (`all-MiniLM-L6-v2`) are downloaded from the Hugging Face Hub on the first
run. It runs on CUDA, Apple silicon (MPS) or CPU, and takes about 12 minutes on an M1.

!!! note "The config is moved"
    After the run, the config is moved to `history/`. Keep a copy if you want to run it again.

The run writes:

| File | Content |
|---|---|
| `history/demo.json`, `history/demo.log` | the config, and accuracy and F1 for each target |
| `models-out/demo-mod-en.json` | the [model card](model-cards.md) |
| `models-in/demo-mod-en/` | the fine-tuned embedding, a sentence-transformers folder |
| `models-in/demo-mod-en.joblib` | the classifier on its embeddings |
| `models-in/demo-mod-en.json` | a copy of the model card |

The fine-tuned embedding in `models-in/` can be the base for further models; see
[custom targets](configuration.md#target-types).

## In a container

```bash
docker build -t autofit2 .
docker run --rm -v "$PWD":/service autofit2 autofit2 demo.json
```

The image is built from a clone of the [repository](https://github.com/neospe/autofit2), with the `onnx` and
`off-load` extras. It runs in the mounted working directory.

## How a run works

For each target in the config, autofit2:

1. loads the data with the target's [loaders](loaders.md) and splits it into training and evaluation data,
2. fine-tunes the base embedding on pairs of training texts: a pair of the same class should be similar,
   a pair of different classes should not,
3. optionally detects shortcut words, removes them from the training texts and fine-tunes again,
4. trains a logistic regression on the embeddings and scores it on the evaluation data,
5. evaluates bias on neutral sentences and writes the model card.

The fine-tuning makes ten pairs per training text (five positive, five negative) and trains for three
epochs with a cosine similarity loss. Batches group pairs of similar length, so short texts aren't padded
to the length of long ones. Background: [Batching contrastive pairs by length](https://neospe.github.io/notes/length-grouped-pairs/).

## Used with

- [off-load](https://off-load.readthedocs.io/): loaders for moderation corpora.
- [autoops](https://github.com/neospe/autoops): runs the serving container on a cluster, with load
  balancing and TLS.
