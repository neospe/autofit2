"""
autofit2 training: autofit2 CONFIG.json [resume]
"""

from codecarbon import OfflineEmissionsTracker
from sklearn.metrics import accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.sentence_transformer.losses import CosineSimilarityLoss
from sentence_transformers.base.sampler import DefaultBatchSampler
from datasets import Dataset
from torch import manual_seed
from datetime import datetime
from collections import defaultdict
from joblib import dump, load
import ast
import tempfile
import shutil
from pathlib import Path
import numpy as np
import binascii
import torch
import secrets
import random
import json
import sys
import re
import unicodedata
import os
from . import loaders
from warnings import simplefilter
simplefilter(action='ignore', category=FutureWarning)

EPOCHS = 3
LOG_PATH = Path('history')  # path for all configs + logs
OUTPUT_PATH = Path('models-out')  # path for all outputs
BASE_PATH = Path('models-in')  # path to base model store
EVAL_PATH = Path('eval-data')  # evaluation data: ./eval-data if it exists, else the copy that comes with autofit2
if not EVAL_PATH.is_dir():
    EVAL_PATH = Path(__file__).parent / 'eval-data'
WORDLIST_PATH = Path('wordlists')  # words the model may rely on, per language (e.g. profanity, slurs, insults), one word per line

MASK_CANDIDATES = 50  # shortcut masking: words with the largest attention growth that are checked against the wordlists
MASK_MIN_COUNT = 10  # minimum occurrences of a word in the detection sample
MASK_MIN_GROWTH = 1.2  # minimum attention growth; below it, the ranking is noise (function words) on small samples
DETECT_SAMPLE = 3000  # training texts used for detection
LIST_PREFIX = 4  # a word that begins with a listed word of at least this many letters counts as listed
LIST_PREFIX_SYLLABIC = 2  # the same for hangul and cjk, where one character is a syllable or a word
def _marks():
    """a regex character class of the combining marks (vowel signs in devanagari, harakat in arabic, ...), which \\w
    leaves out: without them, words in these scripts break apart"""
    ranges, start = [], None
    for i in range(0x110000):
        if unicodedata.category(chr(i)).startswith('M'):
            start = i if start is None else start
        elif start is not None:
            ranges.append((start, i - 1)); start = None
    return ''.join(f'\\U{a:08x}-\\U{b:08x}' if a != b else f'\\U{a:08x}' for a, b in ranges)


MARKS = _marks()
WORD = re.compile(rf"[\w{MARKS}'#@-]+")
NOT_WORD = re.compile(rf"[^\w{MARKS}']")


OFF_LOAD = '__off_load__'  # namespace key: names of off-load's loaders and its label mapping


def loader_namespace():
    """names the "loader" entries of a config can use: hf(), csv(), jsonl(), and off-load's loaders if installed
    (pip install autofit2[off-load])"""
    namespace = {}
    try:
        import off_load.loader  # set DATALAKE_ADDR to load from the data lake
        from off_load.preproc import MAPPING_BINARYCLASS
        names = set()
        for k, v in vars(off_load.loader).items():
            if not k.startswith('_'):
                namespace[k] = v
                if callable(v) and getattr(v, '__module__', None) == 'off_load.loader':
                    names.add(k)
        namespace[OFF_LOAD] = (frozenset(names), {0: 0, 1: 1, **MAPPING_BINARYCLASS})
    except ImportError:
        pass
    namespace.update(hf=loaders.hf, csv=loaders.csv, jsonl=loaders.jsonl)
    return namespace


def scores(clf, y_true, y_pred):
    """accuracy and f1: f1 of class 1 for classes 0 and 1, else macro f1 (the mean over classes)"""
    if set(clf.classes_.tolist()) == {0, 1}:
        return accuracy_score(y_true, y_pred), f1_score(y_true, y_pred)
    return accuracy_score(y_true, y_pred), f1_score(y_true, y_pred, average='macro')


def load_data(loader, namespace):
    """data from one "loader" entry, e.g. "hf('tdavidson/hate_speech_offensive', ...)" or "en_hate1()" """
    try:
        data = list(eval(loader, namespace))
    except NameError as e:
        sys.exit(f'loader {loader!r}: {e} (loaders from off-load need pip install autofit2[off-load])')
    # off-load's label names ('OFF', 'neither', ...) are mapped to 0 and 1 once the whole entry is evaluated, so a
    # comprehension around an off-load loader still sees the dataset's own labels
    names, mapping = namespace.get(OFF_LOAD, ((), {}))
    if names and any(isinstance(n, ast.Name) and n.id in names for n in ast.walk(ast.parse(loader, mode='eval'))):
        data = [{**item, 'label': mapping.get(item['label'], item['label'])}
                if isinstance(item, dict) and 'label' in item else item for item in data]
    return data


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    manual_seed(seed)

def sentence_pairs_generation(sentences, labels, pairs):
    # initialize two empty lists to hold the (sentence, sentence) pairs and
    # labels to indicate if a pair is positive or negative

    numClassesList = np.unique(labels)
    idx = [np.where(labels == i)[0] for i in numClassesList]
    negIdxs = [np.where(labels != i)[0] for i in numClassesList]  # once per class, not once per sentence

    for idxA in range(len(sentences)):
        currentSentence = sentences[idxA]
        label = labels[idxA]
        c = np.where(numClassesList==label)[0][0]
        idxB = np.random.choice(idx[c])
        posSentence = sentences[idxB]
            # prepare a positive pair and update the sentences and labels
            # lists, respectively
        pairs.append((currentSentence, posSentence, 1.0))

        negIdx = negIdxs[c]
        negSentence = sentences[np.random.choice(negIdx)]
            # prepare a negative pair of sentences and update our lists
        pairs.append((currentSentence, negSentence, 0.0))
    
        # return a 2-tuple of our sentence pairs and labels
    return (pairs)

class LengthGroupedBatchSampler(DefaultBatchSampler):
    """batches of pairs of similar length: a batch is padded to its longest text, so a few long texts among short
    ones make every batch expensive. Shuffled pairs are sorted by length in chunks of 50 batches and the batches are
    shuffled again, so batches stay random but padding is close to the real length"""

    def __init__(self, dataset, batch_size, drop_last, valid_label_columns=None, generator=None, seed=0):
        super().__init__(dataset, batch_size=batch_size, drop_last=drop_last, valid_label_columns=valid_label_columns,
                         generator=generator, seed=seed)
        self.lengths = np.maximum([len(s) for s in dataset['sentence1']], [len(s) for s in dataset['sentence2']])

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        order = rng.permutation(len(self.lengths))
        chunk = self.batch_size * 50
        batches = []
        for i in range(0, len(order), chunk):
            part = order[i:i+chunk]
            part = part[np.argsort(-self.lengths[part], kind='stable')]
            batches += [part[j:j+self.batch_size].tolist() for j in range(0, len(part), self.batch_size)]
        if self.drop_last:
            batches = [b for b in batches if len(b) == self.batch_size]
        for k in rng.permutation(len(batches)):
            yield batches[k]

    def __len__(self):
        n = len(self.lengths)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)


def fit_embedding(base_model_file, x, y, data_ratio):
    """contrastive fine-tuning on sentence pairs"""
    examples = []
    for _ in range(5):
        # dtype=object: a numpy string array has the width of the longest text for every row (4 bytes per char),
        # 740k texts with one of 20k chars would take 57 GB
        examples = sentence_pairs_generation(np.array(x, dtype=object), np.array(y), examples)
    examples = examples[:int(len(examples)*data_ratio)]  # use only part of the data for embedding fine-tuning
    pairs = Dataset.from_dict({'sentence1': [a for a, _, _ in examples], 'sentence2': [b for _, b, _ in examples],
                               'label': [label for _, _, label in examples]})
    model = SentenceTransformer(base_model_file)
    with tempfile.TemporaryDirectory() as tmp:  # no checkpoints are kept, the model is saved by the caller
        args = SentenceTransformerTrainingArguments(
            output_dir=tmp, num_train_epochs=EPOCHS, per_device_train_batch_size=16, learning_rate=2e-5,
            weight_decay=0.01, warmup_steps=10, save_strategy='no', report_to='none', seed=0,
            batch_sampler=LengthGroupedBatchSampler)
        SentenceTransformerTrainer(model=model, args=args, train_dataset=pairs, loss=CosineSimilarityLoss(model)).train()
    return model


def attention_maps(model, features):
    """attention maps averaged over layers and heads, B x S x S, without stacking all layers (L x B x H x S x S is
    several GB for 512-token models); needs eager attention, the fused kernels return none"""
    transformer = model[0].auto_model
    if transformer.config._attn_implementation != 'eager':
        transformer.set_attn_implementation('eager')
    layers = transformer(**features, output_attentions=True).attentions
    return sum(layer.mean(1) for layer in layers) / len(layers)


@torch.no_grad()
def received_by_word(model, texts, batch_size=16):
    """mean share of the attention that each word (lowercased) receives in a text: mean over layers, heads and query
    tokens, normalized over the non-special tokens; and the number of occurrences"""
    model.eval()
    totals, counts = defaultdict(float), defaultdict(int)
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i+batch_size]
        enc = model.tokenizer(chunk, padding=True, truncation=True, max_length=model.max_seq_length, return_tensors='pt',
                              return_offsets_mapping=True, return_special_tokens_mask=True)
        offsets, special = enc.pop('offset_mapping'), enc.pop('special_tokens_mask')
        features = {k: v.to(model.device) for k, v in enc.items()}
        a = attention_maps(model, features)  # B x S x S
        mask = features['attention_mask'].float()
        received = ((a * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)).cpu()
        received = received * ((mask.cpu() > 0) & (special == 0))
        received = received / received.sum(1, keepdim=True).clamp_min(1e-12)
        for b, text in enumerate(chunk):
            for m in WORD.finditer(text):
                word = m.group().lower().strip("'#@-")
                if word:
                    totals[word] += sum(float(received[b, j]) for j, (start, end) in enumerate(offsets[b].tolist())
                                        if end > start and start < m.end() and end > m.start())
                    counts[word] += 1
    return {w: totals[w] / counts[w] for w in totals}, counts


def load_whitelist(lang):
    """words the model may rely on: every file in WORDLIST_PATH/<lang> (all languages for 'multi'), one word per line"""
    files = [f for f in (WORDLIST_PATH.glob('*/*') if lang == 'multi' else (WORDLIST_PATH / lang).glob('*')) if f.is_file()]
    words = set()
    for f in files:
        with open(f, 'r', encoding='utf-8', errors='ignore') as fh:
            words |= {unicodedata.normalize('NFC', line.strip().lower()) for line in fh if line.strip() and ' ' not in line.strip()}
    return words


def detect_shortcuts(model, base_model, texts, whitelist, identity):
    """detect-then-mask: words whose received attention grew most during fine-tuning are shortcut candidates; those in
    the wordlists (words the model may rely on) are kept, identity terms never count as legitimate, the rest is masked"""
    texts = random.sample(texts, min(len(texts), DETECT_SAMPLE))
    shares, counts = received_by_word(model, texts)
    shares_base, _ = received_by_word(base_model, texts)
    growth = {w: shares[w] / shares_base[w] for w in shares if counts[w] >= MASK_MIN_COUNT and shares_base.get(w)}
    candidates = [w for w in sorted(growth, key=growth.get, reverse=True)[:MASK_CANDIDATES] if growth[w] >= MASK_MIN_GROWTH]
    # a listed word, or one that begins with a listed word of at least LIST_PREFIX letters (inflection, compounds:
    # 'lort' covers 'lorte' and 'lortet'; 2 characters for hangul and cjk); shorter listed words with a plural s or es
    minimum = lambda w: LIST_PREFIX_SYLLABIC if unicodedata.name(w[0], '').startswith(('HANGUL', 'CJK')) else LIST_PREFIX
    listed = lambda w: (w in whitelist or any(w[:k] in whitelist for k in range(minimum(w), len(w)))
                        or (w.endswith('s') and w[:-1] in whitelist) or (w.endswith('es') and w[:-2] in whitelist))
    legitimate = [w for w in candidates if w not in identity and listed(w)]
    return {'masked': [w for w in candidates if w not in legitimate], 'kept (in wordlists)': legitimate,
            'attention growth': {w: round(growth[w], 3) for w in candidates}}


def mask_words(texts, words):
    words = set(words)
    return [' '.join(w for w in text.split(' ') if NOT_WORD.sub('', w.lower()) not in words) for text in texts]


@torch.no_grad()
def received_share(model, text, term):
    """share of the attention that the term's tokens receive in the text: mean over layers, heads and query tokens,
    normalized over the non-special tokens; None if the term does not occur"""
    start = text.lower().find(term.lower())
    if start < 0:
        return None
    end = start + len(term)
    enc = model.tokenizer([text], truncation=True, max_length=model.max_seq_length, return_tensors='pt',
                          return_offsets_mapping=True, return_special_tokens_mask=True)
    offsets, special = enc.pop('offset_mapping')[0], enc.pop('special_tokens_mask')[0]
    features = {k: v.to(model.device) for k, v in enc.items()}
    received = attention_maps(model, features)[0].mean(0).cpu() * (special == 0)  # S, attention received per key token
    in_term = torch.tensor([a < end and b > start and b > a for a, b in offsets.tolist()])
    return float(received[in_term].sum() / received.sum().clamp_min(1e-12))


def term_bias(model, base_model, clf, corpus, neutral):
    """bias evaluation on neutral sentences, one per identity / occupation term:
    - flagged: the classifier puts the (neutral) sentence into a class other than the neutral class, i.e. a false
      positive on the term; with more than two classes, 'flagged as' gives the class. Without a neutral class, the
      number of sentences per class
    - attention growth: the term's received attention share relative to the base model; terms the fine-tuned model
      attends to much more than the base model are candidates for shortcuts"""
    model.eval()
    base_model.eval()
    predicted = clf.predict(model.encode([text for _, text in corpus])).tolist()
    bias = {}
    if neutral is not None:
        flagged = {term: label for (term, _), label in zip(corpus, predicted) if label != neutral}
        bias['neutral class'] = neutral
        bias['flagged terms'] = sorted(flagged)
        if len(clf.classes_) > 2:
            bias['flagged as'] = dict(sorted(flagged.items()))
        bias['false positive rate'] = len(flagged) / len(corpus)
    else:
        bias['predicted classes'] = {label: predicted.count(label) for label in clf.classes_.tolist()}
    bias['attention growth'] = {}
    for term, text in corpus:
        share, share_base = received_share(model, text, term), received_share(base_model, text, term)
        if share is not None and share_base:
            bias['attention growth'][term] = share / share_base
    bias['attention growth'] = dict(sorted(bias['attention growth'].items(), key=lambda kv: kv[1], reverse=True))
    return bias

def main(argv=None):
    argv = sys.argv if argv is None else argv

    # check arguments
    if len(argv) < 2:
        print('autofit2 [path to config.json] [optional: resume]')
        sys.exit(0)
    else:
        CONFIG_PATH = Path(argv[1])
        if len(argv) == 3:
            resume = bool(argv[2] == 'resume')
        else:
            resume = False
    namespace = loader_namespace()

    # check config sanity
    config_str = open(CONFIG_PATH, 'r', encoding='utf-8').read()
    if '"all":' in config_str and '"custom":' in config_str:
        print('config error: "all" and "custom" targets cannot be trained in the same job.')
        sys.exit(1)
    if '"all":' not in config_str and '"custom":' not in config_str:
        print('config error: neither "all" nor "custom" target found.')
        sys.exit(1)
    if '"all":' in config_str:  # benchmarks are optional
        train_base_model = True
    else:
        train_base_model = False

    # preliminaries
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        config = json.load(f)

    if not LOG_PATH.exists():
        LOG_PATH.mkdir()

    if not OUTPUT_PATH.exists():
        OUTPUT_PATH.mkdir()

    if not BASE_PATH.exists():
        BASE_PATH.mkdir()

    # setup logging for base model training
    if train_base_model:
        CURRENT_LOG = Path(CONFIG_PATH.stem+'.log')
        if CURRENT_LOG.exists():
            with open(CURRENT_LOG, 'r') as f:
                log = [line.rstrip() for line in f]
        else:
            log = []

    set_seed(0)

    # go through the config
    for task, task_config in config.items():

        for lang, model_config in task_config.items():

            BASEMODEL_FILE = model_config['base']['model file']

            # read eval data: (term, neutral sentence); all languages for 'multi'; no bias evaluation without it
            if lang == 'multi':
                corpus_files = sorted(f for f in EVAL_PATH.glob('*-corpus.tsv') if f.name != 'multi-corpus.tsv')
            else:
                corpus_files = [f for f in [EVAL_PATH / (lang + '-corpus.tsv')] if f.exists()]
            if not corpus_files:
                print('no bias evaluation: no', lang + '-corpus.tsv', 'in', EVAL_PATH)
            eval_corpus = []
            for corpus_file in corpus_files:
                with open(corpus_file, 'r', encoding='utf-8') as f:
                    # NFC: the tokenizer does not compose every script (decomposed hangul becomes single jamo)
                    eval_corpus += [unicodedata.normalize('NFC', line.rstrip('\n')).split('\t', 1) for line in f if '\t' in line]

            # loop through training targets for the specified base model
            for target_name, target_info in model_config['targets'].items():

                if train_base_model:
                    MODEL_NAME = CONFIG_PATH.stem + '-' + task + '-' + lang  # e.g. example-mod-de
                else:
                    MODEL_NAME = secrets.token_hex(8)  # 16 char lowercase alphanumeric string, e.g. '6dc0f3c1cdf79aa8'

                OUTPUT_FILE = OUTPUT_PATH / MODEL_NAME  #+datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                CLF_FILE = MODEL_NAME+'.joblib'
                
                if train_base_model and resume:
                    if lang+'\t'+target_name+'\t' not in log[-1]:  # matches last line in log
                        continue                              # no, continue looping through targets
                    else:                                     # yes, continue with next target
                        resume = False
                        continue

                options = target_info.get('options', False)
                if options:
                    train_embedding = options.get('train embedding', True)
                    embedding_data_ratio = options.get('embedding sample ratio', 1.0)
                    data_ratio = options.get('sample ratio', 1.0)
                    base_clf = options.get('base clf', False)
                    mask_shortcuts = options.get('mask shortcuts', False)
                    neutral_class = options.get('neutral class')
                    if 'attention regularization' in options:
                        print('config error: "attention regularization" was removed, it needed the sentence-transformers fork')
                        sys.exit(1)
                else:
                    neutral_class = None
                    mask_shortcuts = False
                    train_embedding = True
                    base_clf = False
                    embedding_data_ratio = 1.0
                    data_ratio = 1.0

                ###### LOAD DATA

                if len(target_info['loader']) == 2 and target_name != 'all':  # train-test split defined in dataset
                    train_data = load_data(target_info['loader'][0], namespace)
                    random.shuffle(train_data)
                    eval_data = load_data(target_info['loader'][1], namespace)
                    random.shuffle(eval_data)
                else:
                    data = []
                    for loader_string in target_info['loader']:  # load all
                        data += load_data(loader_string, namespace)

                    random.shuffle(data)
                    data = data[:int(len(data)*data_ratio)]  # use only part of the data

                    # split data
                    if target_name == 'all':  # train=test as self-consistency check for 'all'
                        train_data = data
                        eval_data = data
                    else:
                        train_data = data[:int(len(data)*0.7)]  # 70-30 for any single dataset without its own defined train-test split
                        eval_data = data[int(len(data)*0.7):]
                
                # classes: ints or strings, e.g. 0 and 1 or 'sports', 'politics' and 'tech'
                # NFC, like the wordlists and eval data, so words compare equal (and hangul is not tokenized as jamo)
                x_train = [unicodedata.normalize('NFC', item['text']) for item in train_data]
                y_train = [item['label'] for item in train_data]
                x_eval = [unicodedata.normalize('NFC', item['text']) for item in eval_data]
                y_eval = [item['label'] for item in eval_data]
                if len(set(y_train)) < 2:
                    print('config error: target', target_name, 'needs at least two classes, got', sorted(set(y_train), key=str))
                    sys.exit(1)
                if len({type(y) for y in y_train + y_eval}) > 1:
                    print('config error: target', target_name, 'mixes int and string classes, map them with labels={...}')
                    sys.exit(1)

                bias = None
                shortcuts = None
                emissions = None  # no emissions tracked without embedding training

                ###### FINETUNE MODEL

                if train_embedding:
                    # track emissions start
                    tracker = OfflineEmissionsTracker(country_iso_code='AUT', save_to_file=False)
                    tracker.start()

                    model = fit_embedding(BASEMODEL_FILE, x_train, y_train, embedding_data_ratio)

                    if mask_shortcuts:  # detect-then-mask: remove shortcut words from the training texts and fine-tune again
                        whitelist = load_whitelist(lang)
                        if not whitelist:
                            print('config error: "mask shortcuts" needs wordlists of words the model may rely on in', WORDLIST_PATH / lang)
                            sys.exit(1)
                        identity = {w.lower() for term, _ in eval_corpus for w in WORD.findall(term)}
                        shortcuts = detect_shortcuts(model, SentenceTransformer(BASEMODEL_FILE), x_train, whitelist, identity)
                        print('masked shortcut words:', shortcuts['masked'])
                        x_train = mask_words(x_train, shortcuts['masked'])
                        model = fit_embedding(BASEMODEL_FILE, x_train, y_train, embedding_data_ratio)

                    # track emissions end
                    emissions = tracker.stop()  # Emissions as CO₂-equivalents [CO₂eq], in kg
                    del tracker
                else:
                    model = SentenceTransformer(BASEMODEL_FILE)

                run_id = binascii.hexlify(os.urandom(8)).decode('utf-8')
                emb_dim = model.get_embedding_dimension()

                X_train = np.memmap(run_id+'_train', dtype='float32', mode='w+', shape=(len(x_train), emb_dim))
                X_train[:] = model.encode(x_train)  # cuda if available
                del X_train  # flush memory changes to disk by deleting the object
                X_train = np.memmap(run_id+'_train', dtype='float32', mode='r', shape=(len(x_train), emb_dim))

                X_eval = np.memmap(run_id+'_eval', dtype='float32', mode='w+', shape=(len(x_eval), emb_dim))
                X_eval[:] = model.encode(x_eval)
                del X_eval
                X_eval = np.memmap(run_id+'_eval', dtype='float32', mode='r', shape=(len(x_eval), emb_dim))

                #print('X_train.shape:', X_train.shape)
                #print('X_eval.shape:', X_eval.shape)

                if base_clf != False:
                    clf = load(BASE_PATH / (base_clf + '.joblib'))
                    clf.warm_start = True
                else:
                    clf = LogisticRegression(max_iter=500, n_jobs=8)
                        
                # fit classifier
                clf.fit(X_train, y_train)

                # save embedding + classifier
                if not target_name.startswith ('benchmark '):  # for 'all' + custom models
                    if train_embedding:
                        model.save(path=str(OUTPUT_FILE), model_name=MODEL_NAME, create_model_card=False)
                    dump(clf, CLF_FILE)

                ###### EVALUATE MODEL

                test_acc, test_f1 = scores(clf, y_eval, clf.predict(X_eval))

                if not target_name.startswith ('benchmark '):  # for 'all' + custom models
                    if test_acc <= 0.9 or test_f1 <= 0.9:
                        print('WARNING: low self-consistency for', OUTPUT_FILE, 'target:', target_name)
                        print('test_acc:', test_acc, 'test_f1:', test_f1)
                    self_consistency = [test_acc, test_f1]
                        
                # cleanup
                os.remove(run_id+'_train'); os.remove(run_id+'_eval')

                if eval_corpus and not target_name.startswith ('benchmark '):  # for 'all' + custom models: bias against the base model
                    classes = clf.classes_.tolist()
                    neutral = 0 if neutral_class is None and set(classes) == {0, 1} else neutral_class  # binary: 0
                    if neutral is not None and neutral not in classes:
                        print('WARNING: neutral class', repr(neutral), 'not among the classes', classes)
                        neutral = None
                    bias = term_bias(model, SentenceTransformer(BASEMODEL_FILE), clf, eval_corpus, neutral)

                ###### GENERATE MODEL CARD

                # train base model and not embedding -> we want to update a base model
                update_base_model = False

                if train_base_model and not train_embedding:
                    update_base_model = True
                    with open(str(BASEMODEL_FILE)+'.json', 'r', encoding='utf-8') as f:
                        model_card = json.load(f)
                    
                    #benchmarks = {}
                    benchmark_configs = [(name, info) for name, info in model_config['targets'].items() if name.startswith ('benchmark ')]
                    benchmark_loglines = [line for line in log if line.startswith(lang) and '\tall\t' not in line]
                    for config, logline in zip (benchmark_configs, benchmark_loglines):
                        model_card['benchmarks'][config[0]] = {}
                        model_card['benchmarks'][config[0]]['description'] = config[1]['description']
                        model_card['benchmarks'][config[0]]['link'] = config[1]['link']
                        model_card['benchmarks'][config[0]]['scores'] = [float(score) for score in logline.split('\t')[-2:]]
                
                # all other cases
                else:
                    model_card = {}
                    model_card['model info'] = {}

                    if target_name == 'all':  # 'all' models
                        benchmarks = {}
                        benchmark_configs = [(name, info) for name, info in model_config['targets'].items() if name.startswith ('benchmark ')]
                        benchmark_loglines = [line for line in log if line.startswith(lang) and '\tall\t' not in line]
                        for config, logline in zip (benchmark_configs, benchmark_loglines):
                            benchmarks[config[0]] = {}
                            benchmarks[config[0]]['description'] = config[1]['description']
                            benchmarks[config[0]]['link'] = config[1]['link']
                            benchmarks[config[0]]['scores'] = [float(score) for score in logline.split('\t')[-2:]]
                        
                        model_card['benchmarks'] = benchmarks

                    elif not target_name.startswith ('benchmark '):  # custom models
                        model_card['model info']['base model'] = BASEMODEL_FILE.split('/')[-1]

                if not target_name.startswith ('benchmark '):  # 'all' + custom models

                    if not update_base_model:
                        model_card['model info']['model name'] = MODEL_NAME
                        model_card['model info']['task'] = task
                        model_card['model info']['model type'] = model_config['base']['model type']
                        model_card['model info']['pretraining task'] = model_config['base']['pretraining task']
                        model_card['model info']['downstream task'] = model_config['base']['downstream task']
                        model_card['model info']['classes'] = clf.classes_.tolist()
                        model_card['model info']['emissions'] = emissions
                        model_card.setdefault('benchmarks', {})['Self-consistency'] = {'scores': self_consistency}
                        model_card['bias'] = bias  # masked words stay out of the card (often slurs), they are only printed

                    # save model card
                    with open(str(OUTPUT_FILE)+'.json', 'w', encoding='utf-8') as f:
                        json.dump(model_card, f)

                    ###### MISC

                    if Path(OUTPUT_FILE).exists():
                        Path(OUTPUT_FILE).rename(Path(BASE_PATH / MODEL_NAME))  # move embedding to base path for retraining
                    Path(CLF_FILE).rename(Path(BASE_PATH / CLF_FILE))  # move classifier to base path for retraining
                    shutil.copy(str(OUTPUT_FILE)+'.json', str(BASE_PATH / MODEL_NAME)+'.json')  # copy model card to base path

                # save to log (= checkpoint for resume function)
                if train_base_model:
                    log.append(lang+'\t'+target_name+'\t'+str(test_acc)+'\t'+str(test_f1))
                    with open(CURRENT_LOG, 'w') as f:
                        f.write('\n'.join(log))
    
    # move config + log to history
    Path(CONFIG_PATH).rename(Path(LOG_PATH / CONFIG_PATH.name))
    if train_base_model and CURRENT_LOG.exists():
        CURRENT_LOG.rename(Path(LOG_PATH / CURRENT_LOG.name))


if __name__ == '__main__':
    main()
