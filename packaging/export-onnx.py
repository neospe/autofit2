#!/usr/bin/env python
"""export a fine-tuned embedding and its classifiers as one onnx model

    python packaging/export-onnx.py MODEL_DIR OUT_DIR HEAD.joblib [HEAD.joblib ...]

MODEL_DIR is a sentence-transformers model folder (e.g. models-out/demo-mod-en), each HEAD.joblib a binary
LogisticRegression trained on its embeddings. The logistic regressions are fused into the graph as one linear layer
with a sigmoid, so a single forward pass scores a text for every head.

OUT_DIR gets:
- model.onnx: inputs input_ids, attention_mask (batch x sequence, int64); outputs scores (batch x heads, probability
  of the positive class per head, as predict_proba(...)[:, 1]) and sentence_embedding (batch x dim)
- tokenizer.json: with truncation to the model's max_seq_length and padding enabled
- heads.json: head names (the joblib file names) in score column order, max_seq_length

Serving only needs onnxruntime, tokenizers and numpy. Exporting needs sentence-transformers >= 3, torch, onnx,
onnxscript, onnxruntime and scikit-learn (see packaging/requirements-onnx.txt).
"""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from joblib import load
from sentence_transformers import SentenceTransformer
from tokenizers import Tokenizer

TOLERANCE = 1e-4  # maximum absolute difference between onnx scores and predict_proba
CHECK_TEXTS = [
    'a short one',
    'this is a somewhat longer sentence, with punctuation, numbers like 42 and an emoji 🙂',
    'Ein deutscher Satz, damit auch andere Sprachen und Umlaute geprüft werden.',
    ' '.join(['very long text'] * 300),  # longer than max_seq_length: checks truncation
]


class Fused(torch.nn.Module):
    """sentence-transformers model (transformer, pooling, normalization) + logistic regressions as a linear layer"""

    def __init__(self, model, weight, bias):
        super().__init__()
        self.model = model
        self.heads = torch.nn.Linear(weight.shape[1], weight.shape[0])
        self.heads.weight.data = torch.tensor(weight, dtype=torch.float32)
        self.heads.bias.data = torch.tensor(bias, dtype=torch.float32)

    def forward(self, input_ids, attention_mask):
        embedding = self.model({'input_ids': input_ids, 'attention_mask': attention_mask})['sentence_embedding']
        return torch.sigmoid(self.heads(embedding)), embedding


def tokenize(tokenizer, texts):
    """model inputs as the serving side builds them: tokenizers + numpy"""
    encodings = tokenizer.encode_batch(texts)
    return {'input_ids': np.array([e.ids for e in encodings], dtype=np.int64),
            'attention_mask': np.array([e.attention_mask for e in encodings], dtype=np.int64)}


def load_heads(paths, dim):
    """stack binary logistic regressions into one weight matrix (heads x dim) and bias vector (heads)"""
    weights, biases = [], []
    for path in paths:
        clf = load(path)
        if len(clf.classes_) != 2 or clf.coef_.shape != (1, dim):
            sys.exit(f'{path}: expected a binary classifier on {dim}-dimensional embeddings')
        weights.append(clf.coef_[0])
        biases.append(clf.intercept_[0])
    return np.stack(weights), np.array(biases)


def export(model_dir, out_dir, head_paths):
    out_dir.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(str(model_dir), device='cpu')
    model.eval()
    dim = getattr(model, 'get_embedding_dimension', model.get_sentence_embedding_dimension)()  # renamed in 6.x
    weight, bias = load_heads(head_paths, dim)
    fused = Fused(model, weight, bias).eval()

    # tokenizer with the model's truncation, padding to the longest text in a batch
    tokenizer = Tokenizer.from_str(model.tokenizer.backend_tokenizer.to_str())
    tokenizer.enable_truncation(model.max_seq_length)
    tokenizer.enable_padding(pad_id=model.tokenizer.pad_token_id, pad_token=model.tokenizer.pad_token)
    tokenizer.save(str(out_dir / 'tokenizer.json'))

    sample = tokenize(tokenizer, CHECK_TEXTS[:2])
    batch, sequence = torch.export.Dim('batch'), torch.export.Dim('sequence', max=model.max_seq_length)
    torch.onnx.export(
        fused, (torch.tensor(sample['input_ids']), torch.tensor(sample['attention_mask'])), str(out_dir / 'model.onnx'),
        input_names=['input_ids', 'attention_mask'], output_names=['scores', 'sentence_embedding'],
        dynamic_shapes={'input_ids': {0: batch, 1: sequence}, 'attention_mask': {0: batch, 1: sequence}},
        opset_version=18, dynamo=True, external_data=False)

    heads = [Path(p).stem for p in head_paths]
    with open(out_dir / 'heads.json', 'w') as f:
        json.dump({'heads': heads, 'max_seq_length': model.max_seq_length}, f, indent=2)

    # check: onnx scores against the sklearn classifiers on the sentence-transformers embeddings
    session = ort.InferenceSession(str(out_dir / 'model.onnx'))
    reference = model.encode(CHECK_TEXTS)
    expected = np.stack([load(p).predict_proba(reference)[:, 1] for p in head_paths], axis=1)
    scores, embeddings = session.run(None, tokenize(tokenizer, CHECK_TEXTS))
    single = session.run(None, tokenize(tokenizer, CHECK_TEXTS[:1]))[0]  # batch of one, shortest text
    diff_scores = float(max(np.abs(scores - expected).max(), np.abs(single - expected[:1]).max()))
    diff_embeddings = float(np.abs(embeddings - reference).max())
    print(f'max difference to predict_proba: {diff_scores:.2e}, to the embeddings: {diff_embeddings:.2e}')
    if diff_scores > TOLERANCE:
        sys.exit(f'onnx scores differ from predict_proba by more than {TOLERANCE}')
    print('exported', len(heads), 'heads to', out_dir)


if __name__ == '__main__':
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    export(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
