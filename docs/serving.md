# Export and serving

Trained models are exported to ONNX and served over HTTP by a small server that needs only onnxruntime,
tokenizers and numpy. Background: [Serving a SetFit model without PyTorch](https://neospe.github.io/notes/setfit-without-pytorch/).

```bash
pip install "autofit2[onnx]"
autofit2-export models-in/demo-mod-en onnx/demo-mod-en models-in/demo-mod-en.joblib
MODELS=onnx autofit2-serve
curl -d '{"model id": "demo-mod-en", "queries": ["have a nice day"]}' localhost:8080
```

## Export

```bash
autofit2-export MODEL_DIR OUT_DIR [CLASSIFIER.joblib ...]
autofit2-export --heads OUT_DIR CLASSIFIER.joblib [CLASSIFIER.joblib ...]
```

The first form exports an embedding (a sentence-transformers folder) and its classifiers. The second adds
classifiers to an existing export, e.g. [custom models](classes.md#several-classes-per-text) trained on the
same embedding, without exporting the embedding again.

`OUT_DIR` gets:

| File | Content |
|---|---|
| `model.onnx` | the embedding: inputs `input_ids` and `attention_mask`, output `sentence_embedding` |
| `tokenizer.json` | the tokenizer, truncating to the model's maximum sequence length |
| `heads/<model id>.npz` | each classifier's classes, weight and bias, named after its `.joblib` file |

The export checks its output: the embeddings against sentence-transformers, and the classifiers' scores
against `predict_proba`. It stops if they differ by more than 10⁻⁴.

## Serving

```bash
MODELS=onnx autofit2-serve
```

`MODELS` is a folder of exports, one subfolder per embedding. The server loads every embedding and the
classifiers in their `heads/` folders. Classifiers added later are picked up without a restart.

### Requests

`POST /` with a model ID and up to 1,024 texts:

```bash
curl -d '{"model id": "demo-mod-en", "queries": ["have a nice day", "..."]}' localhost:8080
```

returns one result per text:

- with two classes, the probability of the second class (class 1 for classes 0 and 1): `[0.03, 0.91]`
- with more classes, the probability of each class:
  `[{"hate": 0.02, "offensive": 0.11, "neither": 0.87}, ...]`

`GET /health` lists the models and their classes:

```json
{"models": ["demo-mod-en"], "classes": {"demo-mod-en": [0, 1]}}
```

Errors are returned as `{"error": "..."}` with status 400 (malformed request), 404 (unknown model ID),
413 (request larger than 16 MB) or 500 (inference failed).

### Settings

| Variable | Default | Description |
|---|---|---|
| `MODELS` | `models` | folder of exports |
| `DEVICE` | `cpu` | `cpu` or `cuda` |
| `GPUS` | `0` | GPU IDs for `cuda`, e.g. `0,1`. Every GPU gets a copy of each embedding. |
| `MAX_BATCH` | 8 on CPU, 64 on CUDA | maximum number of texts in one forward pass |
| `MAX_WAIT` | `0` | milliseconds a forward pass waits for more requests; with 0 it takes what queued up during the previous one |
| `MAX_QUERIES` | `1024` | maximum number of texts in one request |
| `PORT` | `8080` | |

Requests to the same embedding are batched, and texts of similar length go into the same forward pass, which
keeps padding small. Batching pays off on GPUs: on two GTX 1080 Ti, two MiniLM models served 2,900 texts per
second to 32 clients, against 1,200 without batching and 220 on an 8-core CPU.

The server sets `ORT_DISABLE_TELEMETRY=1`, since onnxruntime on Linux otherwise connects to Microsoft's
telemetry service.

## Container

In a clone of the [repository](https://github.com/neospe/autofit2):

```bash
docker build -f packaging/Dockerfile.serve -t autofit2-serve .
docker run --rm -p 8080:8080 -v "$PWD/onnx":/models:ro autofit2-serve
```

The image has only the server, onnxruntime, tokenizers and numpy (319 MB). It runs as an unprivileged user,
with `/health` as its health check.

For GPUs (Turing or newer, driver 580 or later):

```bash
docker build -f packaging/Dockerfile.serve --build-arg ONNXRUNTIME="onnxruntime-gpu[cuda,cudnn]" -t autofit2-serve:gpu .
docker run --rm --gpus all -e DEVICE=cuda -e GPUS=0,1 -p 8080:8080 -v "$PWD/onnx":/models:ro autofit2-serve:gpu
```

The GPU image is about 3 GB, mostly CUDA libraries. Older GPUs (Pascal, Volta) and drivers before 580 need
onnxruntime 1.26 with CUDA 12; the build arguments are in `packaging/Dockerfile.serve`.

## Without autofit2

The exported files are plain: an ONNX model, a tokenizer and NumPy arrays. With two classes, the probability
of the second class is `sigmoid(embedding @ weight + bias)`; with more, the probabilities are
`softmax(embedding @ weight.T + bias)`. `serve.py` is a single file that runs with only
onnxruntime, tokenizers and numpy installed (`packaging/requirements-serve.txt`).

## On a cluster

[autoops](https://github.com/neospe/autoops) runs the container on several workers, with load balancing and
TLS:

1. `packaging/Dockerfile.serve` becomes `dockerfiles/autofit2-serve/Dockerfile`, next to
   `src/autofit2/serve.py`.
2. The service goes into the workers' compose file with Traefik labels and `kop.merge-lbs=true`, as in
   autoops' `examples/dockerfiles/worker.yml`.

Every worker that runs the container is then picked up and load balanced, with `/health` as the health check.
