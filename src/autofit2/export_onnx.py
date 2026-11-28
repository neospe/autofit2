"""export a fine-tuned embedding as an onnx model, and its classifiers as weight files

    autofit2-export MODEL_DIR OUT_DIR [HEAD.joblib ...]
    autofit2-export --heads OUT_DIR HEAD.joblib [HEAD.joblib ...]

MODEL_DIR is a sentence-transformers model folder (e.g. models-in/demo-mod-en), each HEAD.joblib a
LogisticRegression trained on its embeddings. The second form adds classifiers to an existing export, e.g. custom
models trained on a base embedding, without exporting the embedding again.

OUT_DIR gets:
- model.onnx: inputs input_ids, attention_mask (batch x sequence, int64); output sentence_embedding (batch x dim)
- tokenizer.json: with truncation to the model's max_seq_length and padding to the longest text in a batch
- heads/NAME.npz: classes, weight and bias of each classifier, named after its joblib file. With two classes,
  weight is (dim) and bias a scalar, and the probability of the second class (predict_proba(...)[:, 1], class 1 for
  classes 0 and 1) is sigmoid(embedding @ weight + bias). With more, weight is (classes x dim) and bias (classes),
  and the probabilities are softmax(embedding @ weight.T + bias)

autofit2-serve serves OUT_DIR with onnxruntime, tokenizers and numpy. Exporting needs sentence-transformers >= 3,
torch, onnx, onnxscript, onnxruntime and scikit-learn (pip install autofit2[onnx]).
"""

import os
import sys
from pathlib import Path

# onnxruntime 1.32 on linux connects to microsoft's telemetry service by default (seen on 2026-11-27; the 1.26 gpu
# build has no sender). Only this variable stops it, disable_telemetry_events() does not
os.environ.setdefault('ORT_DISABLE_TELEMETRY', '1')

import numpy as np
import onnxruntime as ort
import torch
from joblib import load
from tokenizers import Tokenizer

TOLERANCE = 1e-4  # maximum absolute difference between onnx and sentence-transformers / predict_proba
CHECK_TEXTS = [
    'a short one',
    'this is a somewhat longer sentence, with punctuation, numbers like 42 and an emoji 🙂',
    'Ein deutscher Satz, damit auch andere Sprachen und Umlaute geprüft werden.',
    ' '.join(['very long text'] * 300),  # longer than max_seq_length: checks truncation
]


class Embedding(torch.nn.Module):
    """sentence-transformers model (transformer, pooling, normalization) with plain tensor inputs"""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model({'input_ids': input_ids, 'attention_mask': attention_mask})['sentence_embedding']


def tokenize(tokenizer, texts):
    """model inputs as the serving side builds them: tokenizers + numpy, padded to the longest text"""
    encodings = tokenizer.encode_batch(texts)
    lengths = [sum(e.attention_mask) for e in encodings]  # without padding, if the tokenizer pads
    ids = np.full((len(texts), max(lengths)), tokenizer.padding['pad_id'], dtype=np.int64)
    mask = np.zeros((len(texts), max(lengths)), dtype=np.int64)
    for i, (e, n) in enumerate(zip(encodings, lengths)):
        ids[i, :n], mask[i, :n] = e.ids[:n], 1
    return {'input_ids': ids, 'attention_mask': mask}


def embed(out_dir, texts):
    """embeddings from the exported model"""
    tokenizer = Tokenizer.from_file(str(out_dir / 'tokenizer.json'))
    session = ort.InferenceSession(str(out_dir / 'model.onnx'), providers=['CPUExecutionProvider'])
    return session.run(None, tokenize(tokenizer, texts))[0]


def export_heads(out_dir, head_paths):
    """save each logistic regression as classes, weight and bias, check against predict_proba"""
    embeddings = embed(out_dir, CHECK_TEXTS)
    (out_dir / 'heads').mkdir(exist_ok=True)
    for path in head_paths:
        clf = load(path)
        rows = 1 if len(clf.classes_) == 2 else len(clf.classes_)
        if clf.coef_.shape != (rows, embeddings.shape[1]):
            sys.exit(f'{path}: expected a classifier on {embeddings.shape[1]}-dimensional embeddings')
        classes = np.array(clf.classes_.tolist())  # ints or strings, no pickled objects
        if rows == 1:
            weight, bias = clf.coef_[0].astype(np.float32), np.float32(clf.intercept_[0])
            scores = 1 / (1 + np.exp(-(embeddings @ weight + bias)))
            reference = clf.predict_proba(embeddings)[:, 1]
        else:
            weight, bias = clf.coef_.astype(np.float32), clf.intercept_.astype(np.float32)
            logits = embeddings @ weight.T + bias
            scores = np.exp(logits - logits.max(1, keepdims=True))
            scores /= scores.sum(1, keepdims=True)
            reference = clf.predict_proba(embeddings)
        diff = float(np.abs(scores - reference).max())
        if diff > TOLERANCE:
            sys.exit(f'{path}: scores differ from predict_proba by {diff:.2e}')
        np.savez(out_dir / 'heads' / (Path(path).stem + '.npz'), classes=classes, weight=weight, bias=bias)
        print(f'{Path(path).stem}: max difference to predict_proba {diff:.2e}')


def export(model_dir, out_dir):
    from sentence_transformers import SentenceTransformer
    out_dir.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(str(model_dir), device='cpu')
    model.eval()

    # tokenizer with the model's truncation and pad token
    tokenizer = Tokenizer.from_str(model.tokenizer.backend_tokenizer.to_str())
    tokenizer.enable_truncation(model.max_seq_length)
    tokenizer.enable_padding(pad_id=model.tokenizer.pad_token_id, pad_token=model.tokenizer.pad_token)
    tokenizer.save(str(out_dir / 'tokenizer.json'))

    sample = tokenize(tokenizer, CHECK_TEXTS[:2])
    batch, sequence = torch.export.Dim('batch'), torch.export.Dim('sequence', max=model.max_seq_length)
    torch.onnx.export(
        Embedding(model).eval(), (torch.tensor(sample['input_ids']), torch.tensor(sample['attention_mask'])),
        str(out_dir / 'model.onnx'), input_names=['input_ids', 'attention_mask'], output_names=['sentence_embedding'],
        dynamic_shapes={'input_ids': {0: batch, 1: sequence}, 'attention_mask': {0: batch, 1: sequence}},
        opset_version=18, dynamo=True, external_data=False)

    # check: onnx embeddings against sentence-transformers, in a batch and alone
    reference = model.encode(CHECK_TEXTS)
    diff = float(max(np.abs(embed(out_dir, CHECK_TEXTS) - reference).max(),
                     np.abs(embed(out_dir, CHECK_TEXTS[:1]) - reference[:1]).max()))
    print(f'max difference to the sentence-transformers embeddings: {diff:.2e}')
    if diff > TOLERANCE:
        sys.exit(f'onnx embeddings differ by more than {TOLERANCE}')


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == '--heads':
        export_heads(Path(sys.argv[2]), sys.argv[3:])
    elif len(sys.argv) >= 3 and not sys.argv[1].startswith('-'):
        export(Path(sys.argv[1]), Path(sys.argv[2]))
        export_heads(Path(sys.argv[2]), sys.argv[3:])
    else:
        sys.exit(__doc__)


if __name__ == '__main__':
    main()
