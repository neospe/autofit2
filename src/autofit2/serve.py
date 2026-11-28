"""serve models exported with autofit2-export over http, on cpu or gpus, batching requests

    MODELS=onnx autofit2-serve    (or python serve.py: this file needs only onnxruntime, tokenizers and numpy)

Environment:
- MODELS: folder of exports, one subfolder per embedding, e.g. onnx with onnx/demo-mod-en (default: models)
- DEVICE: cpu or cuda (default: cpu)
- GPUS: gpu ids for cuda, e.g. 0,1 (default: 0). Every gpu gets a copy of each embedding
- MAX_BATCH: maximum number of texts in one forward pass (default: 8 on cpu, 64 on cuda)
- MAX_WAIT: milliseconds a forward pass waits for more requests (default: 0, i.e. it takes what has queued up while
  the previous one ran)
- MAX_QUERIES: maximum number of texts in one request (default: 1024)
- PORT: (default: 8080)

POST / with {"model id": "demo-mod-en", "queries": ["a text", ...]} returns, for each text, the probability of the
positive class (class 1, or the second of two classes) for models with two classes: [score, ...]; and the probability
of each class for models with more: [{"sports": 0.91, "politics": 0.06, "tech": 0.03}, ...]. GET /health returns
{"models": [...], "classes": {model id: [...]}}. Classifiers copied into a heads folder are picked up without a
restart.
"""

import json
import os
import queue
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# onnxruntime 1.32 on linux connects to microsoft's telemetry service by default (seen on 2026-11-27; the 1.26 gpu
# build has no sender). Only this variable stops it, disable_telemetry_events() does not
os.environ.setdefault('ORT_DISABLE_TELEMETRY', '1')

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODELS = Path(os.environ.get('MODELS', 'models'))
DEVICE = os.environ.get('DEVICE', 'cpu')
GPUS = [int(g) for g in os.environ.get('GPUS', '0').split(',')]
MAX_BATCH = int(os.environ.get('MAX_BATCH', 8 if DEVICE == 'cpu' else 64))  # on cpu, larger batches are slower
POOL = 8 * MAX_BATCH  # texts sorted by length together, then split into forward passes: less padding
MAX_WAIT = float(os.environ.get('MAX_WAIT', 0)) / 1000
MAX_QUERIES = int(os.environ.get('MAX_QUERIES', 1024))
PORT = int(os.environ.get('PORT', 8080))
MAX_BODY = 16 * 2**20  # bytes per request
SCAN_INTERVAL = 1  # seconds between looking for new classifiers

EMBEDDINGS = {}  # embedding name -> Embedding
DEVICE_LOCKS = {}  # device -> lock: one forward pass at a time, models computing side by side slow each other down
HEADS = {}  # model id -> (embedding name, classes, weight, bias)
heads_lock = threading.Lock()
last_scan = 0


class Job:
    """the texts of one request, waiting for their embeddings"""

    def __init__(self, texts):
        self.texts, self.result, self.done = texts, None, threading.Event()


class Embedding:
    """one exported embedding: a queue of jobs, worked off by one thread per device"""

    def __init__(self, path):
        self.jobs = queue.Queue()
        options = ort.SessionOptions()  # idle threads that spin take the cpu from http and tokenizing
        options.add_session_config_entry('session.intra_op.allow_spinning', '0')
        for device in GPUS if DEVICE == 'cuda' else [None]:
            if device is None:
                session = ort.InferenceSession(str(path / 'model.onnx'), options, providers=['CPUExecutionProvider'])
            else:
                session = ort.InferenceSession(str(path / 'model.onnx'), options,
                                               providers=[('CUDAExecutionProvider', {'device_id': device})])
                if session.get_providers()[0] != 'CUDAExecutionProvider':  # onnxruntime falls back to cpu silently
                    sys.exit(f'{path.name}: could not run on gpu {device}')
            tokenizer = Tokenizer.from_file(str(path / 'tokenizer.json'))  # one per thread
            pad_id = tokenizer.padding['pad_id']
            tokenizer.no_padding()
            lock = DEVICE_LOCKS.setdefault(device, threading.Lock())
            self.forward(session, lock, tokenizer, pad_id, ['warm up'])
            threading.Thread(target=self.work, args=(session, lock, tokenizer, pad_id), daemon=True).start()

    @staticmethod
    def forward(session, lock, tokenizer, pad_id, texts):
        """embeddings for texts, in forward passes over texts of similar length, which keeps padding small"""
        encodings = tokenizer.encode_batch(texts)
        lengths = np.array([len(e.ids) for e in encodings])
        order = np.argsort(lengths, kind='stable')
        embeddings = None
        for start in range(0, len(texts), MAX_BATCH):
            rows = order[start:start + MAX_BATCH]
            ids = np.full((len(rows), lengths[rows].max()), pad_id, dtype=np.int64)
            mask = np.zeros_like(ids)
            for row, i in enumerate(rows):
                ids[row, :lengths[i]], mask[row, :lengths[i]] = encodings[i].ids, 1
            with lock:
                output = session.run(None, {'input_ids': ids, 'attention_mask': mask})[0]
            if embeddings is None:
                embeddings = np.empty((len(texts), output.shape[1]), dtype=np.float32)
            embeddings[rows] = output
        return embeddings

    def work(self, session, lock, tokenizer, pad_id):
        while True:
            jobs = [self.jobs.get()]
            count, deadline = len(jobs[0].texts), time.monotonic() + MAX_WAIT
            while count < POOL:  # add requests that are waiting, or arrive until the deadline
                try:
                    jobs.append(self.jobs.get(timeout=max(0, deadline - time.monotonic())))
                except queue.Empty:
                    break
                count += len(jobs[-1].texts)
            try:
                embeddings = self.forward(session, lock, tokenizer, pad_id, [t for job in jobs for t in job.texts])
                start = 0
                for job in jobs:
                    job.result, start = embeddings[start:start + len(job.texts)], start + len(job.texts)
            except Exception as e:  # e.g. out of memory: fail these requests, keep serving
                print('forward pass failed:', e, file=sys.stderr)
                for job in jobs:
                    job.result = e
            for job in jobs:
                job.done.set()


def scan_heads():
    """load classifiers that are new in the heads folders"""
    global last_scan
    with heads_lock:
        if time.monotonic() - last_scan < SCAN_INTERVAL:
            return
        for name in EMBEDDINGS:
            for path in sorted((MODELS / name / 'heads').glob('*.npz')):
                if path.stem in HEADS:
                    if HEADS[path.stem][0] != name:
                        print(f'{path}: model id already used for {HEADS[path.stem][0]}, ignored', file=sys.stderr)
                    continue
                with np.load(path) as head:
                    classes = head['classes'].tolist() if 'classes' in head else [0, 1]  # exports before classes
                    HEADS[path.stem] = (name, classes, head['weight'], head['bias'])
        last_scan = time.monotonic()


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128  # connections waiting to be accepted; the default of 5 resets clients under load


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'  # keep-alive
    disable_nagle_algorithm = True  # headers and body go out as separate writes: don't wait for an ack in between

    def do_GET(self):
        if self.path == '/health':
            self.reply(200, {'models': sorted(HEADS), 'classes': {k: HEADS[k][1] for k in sorted(HEADS)}})
        else:
            self.reply(404, {'error': 'not found'})

    def do_POST(self):
        length = self.headers.get('Content-Length', '0')
        length = int(length) if length.isdigit() else MAX_BODY + 1
        if length > MAX_BODY:
            self.close_connection = True
            return self.reply(413, {'error': f'request larger than {MAX_BODY} bytes'})
        try:
            request = json.loads(self.rfile.read(length))
            model_id, queries = request['model id'], request['queries']
            if not (isinstance(model_id, str) and isinstance(queries, list) and 0 < len(queries) <= MAX_QUERIES
                    and all(isinstance(q, str) for q in queries)):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            return self.reply(400, {'error': f'expected {{"model id": "...", "queries": [up to {MAX_QUERIES} texts]}}'})

        if model_id not in HEADS:
            scan_heads()
        if model_id not in HEADS:
            return self.reply(404, {'error': f'unknown model id {model_id}'})
        name, classes, weight, bias = HEADS[model_id]

        job = Job(queries)
        EMBEDDINGS[name].jobs.put(job)
        job.done.wait()
        if isinstance(job.result, Exception):
            return self.reply(500, {'error': 'inference failed'})
        if weight.ndim == 1:  # two classes
            self.reply(200, np.exp(-np.logaddexp(0, -(job.result @ weight + bias))).tolist())  # sigmoid
        else:
            logits = job.result @ weight.T + bias
            scores = np.exp(logits - logits.max(1, keepdims=True))  # softmax
            scores /= scores.sum(1, keepdims=True)
            keys = [str(c) for c in classes]
            self.reply(200, [dict(zip(keys, row)) for row in scores.tolist()])

    def reply(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):  # no access log
        pass


def main():
    ort.set_default_logger_severity(3)  # errors only: e.g. not the note that shape operations run on the cpu
    if DEVICE == 'cuda':
        if hasattr(ort, 'preload_dlls'):
            ort.preload_dlls()  # cuda and cudnn from the nvidia pip packages
        if 'CUDAExecutionProvider' not in ort.get_available_providers():
            sys.exit('DEVICE=cuda needs onnxruntime-gpu')
    for path in sorted(p.parent for p in MODELS.glob('*/model.onnx')):
        EMBEDDINGS[path.name] = Embedding(path)
    if not EMBEDDINGS:
        sys.exit(f'no exported models in {MODELS}')
    scan_heads()
    print(f'serving {len(HEADS)} models on {len(EMBEDDINGS)} embeddings, {DEVICE}, port {PORT}', flush=True)
    Server(('', PORT), Handler).serve_forever()


if __name__ == '__main__':
    main()
