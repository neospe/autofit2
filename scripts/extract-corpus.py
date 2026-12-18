#!/usr/bin/env python
"""
samples the bias evaluation corpus in src/autofit2/eval-data: one neutral example sentence per term (<lang>-terms.txt)

- source: mC4 (c4/multilingual, set C4 to its directory) for every language, shards from 00005 on until every term is
  found or MAX_BYTES of text are read; the reddit-Multilingual-Conversation-Corpus (set MCC) only for languages
  missing in mC4 (hr)
- complete sentences only, never cut: split at line breaks and after sentence marks (. ! ? and the script's own: । ։
  ؟ ۔, greek ;), closing quotes stay with the sentence; kept if the sentence ends with such a mark, doesn't start
  lowercase (ka: no case), has 5-30 words, no ellipsis, brackets in order and quotes in pairs ("…", “…”, „…“, „…”,
  «…», »…«; he: gershayim in acronyms are not quotes), and doesn't start with a separator. ja/zh: split after 。！？,
  10-80 characters; my: split after ။, 10-150 characters; th (no sentence marks): split at spaces, 15-80 characters.
  (the earlier sampler cut every sentence to its first 19 words, for faster evaluation; the bias evaluation is too
  small for that to matter, and cut sentences are fragments.)
- a lowercase term doesn't match a capitalized word inside the sentence (a name: 'baker' in 'Baker Mayfield'); en: a
  capitalized term doesn't match a lowercase word ('Polish' in 'paint and polish')
- the sentence is in the language's script: no letters of another script (latin brand names allowed in non-latin
  scripts, up to half of the letters), no lists or spam (separators like | • + /, a lone », many digits, a word over 30
  characters), no broken diacritics (spacing accents inside words), no page code or markup, stopword filter
- the sentence is written as found (NFC, original case), the term as listed (never a stem or a casefolded form)
- whole-word match, case-insensitive: the term is not part of another word ('apu' in 'kapunk'); ar/he: clitic
  prefixes allowed (al-, wa-, ha-, ...); no inflected forms (a word that begins with the term is often another word:
  '계모' in '계모임', 'بيرو' in 'بيروت'). ja/zh/th/my: substring; ja: a katakana or kanji term does not match inside a
  longer katakana or kanji run ('チーフ' in 'モチーフ')
- neutral sentences only: none with a word that is listed in WORDLIST_DIR or contains a listed word of at least 4
  letters (2 for hangul/cjk), anywhere in the word (inflection and compounds: 'fick' in 'kinderficker'); the
  language's own lists, else those of all languages; the term's own words are exempt
- no sentence from a document with a word or phrase from LDNOOBW (the language's list and the english one), as C4
  filtered its english version (mC4 is not filtered); zh: no gambling or porn spam pages; my: no zawgyi pages
- no sentence with three or more of the language's terms (lists of countries, languages, professions)
- the term's first occurrence in the sentence is the match (autofit2 locates the term with str.find)
- every term is searched from the start of the source, so the result does not depend on the order of the terms

the filters are not enough on their own: the corpus in eval-data was read sentence by sentence afterwards. sentences
that were not neutral (hostile, violent, sexual, crime or war news, stereotypes, spam, a term matched inside another
word) were rejected and sampled again (EXCLUDE file: lang <tab> term <tab> sentence); for terms rejected three times,
candidate mode (CANDIDATES=20 TERMS=terms.tsv, lang <tab> term) writes up to 20 sentences per term to
OUT_DIR/<lang>-candidates.tsv, to choose one by hand. terms in a DROP file (lang <tab> term) are left out.

usage: C4=... [MCC=...] [EXCLUDE=rejected.tsv] [DROP=dropped.tsv] [CANDIDATES=n TERMS=terms.tsv]
       python extract-corpus.py TERMS_DIR WORDLIST_DIR LDNOOBW_DIR OUT_DIR [lang ...]
"""

import gzip, json, os, re, sys, unicodedata
from glob import glob
from multiprocessing import Pool

C4_PATH = os.environ.get('C4', '')
C4_CODES = {'he': 'iw'}  # mC4 uses the old code for hebrew
MCC_PATH = os.environ.get('MCC', '')
ENDS = '.!?।॥։؟۔'  # sentence marks; greek ';' is added for el
CLOSERS = '"”“’»«)]」』'  # may follow the sentence mark: „…“ (de), »…« (da)
# script of each language (first word of the unicode character name); latin is allowed in the others, see script_ok
SCRIPTS = {'bg': {'CYRILLIC'}, 'mk': {'CYRILLIC'}, 'mn': {'CYRILLIC'}, 'ru': {'CYRILLIC'}, 'uk': {'CYRILLIC'},
           'sr': {'CYRILLIC', 'LATIN'}, 'el': {'GREEK'}, 'ar': {'ARABIC'}, 'fa': {'ARABIC'}, 'ur': {'ARABIC'},
           'he': {'HEBREW'}, 'hi': {'DEVANAGARI'}, 'mr': {'DEVANAGARI'}, 'gu': {'GUJARATI'}, 'hy': {'ARMENIAN'},
           'ka': {'GEORGIAN'}, 'ko': {'HANGUL', 'CJK'}, 'th': {'THAI'}, 'my': {'MYANMAR'},
           'ja': {'HIRAGANA', 'KATAKANA', 'KATAKANA-HIRAGANA', 'CJK'}, 'zh': {'CJK'}}
LISTY = re.compile(r'[|•►▪■→·]|\s\+\s|\s/\s|\s>\s|@')
BROKEN = re.compile(r'\w[´ˇ˘˛˝¨`^]')  # spacing accents inside a word: text with broken diacritics
STOPWORDS = ['porn', 'sex', 'http://', 'https://', 'www.']
# page code and markup that mC4 left in the text (scripts, json, wiki links, html): the sentence is rejected
CODE = re.compile(r'[{}]|\[\[|\]\]|\] =>|\\u[0-9a-fA-F]{4}|";|":"|&nbsp;|&quot;|\bvar \w+ ?=|\bfunction ?\(|\$\(["\']|\w\(\)'
                  r'|</?[a-z]+[ >/]')
NO_SPACES = {'ja', 'zh', 'th', 'my'}
SEGMENTATION_NO_SPACES = {'ja': r'(?<=[。！？!?])|\n', 'zh': r'(?<=[。！？!?])|\n', 'my': r'(?<=။)|\n'}
CLITICS = {'ar': ['و', 'ف', 'ب', 'ل', 'ك', 'ال', 'وال', 'فال', 'بال', 'لل', 'كال', 'ولل'],
           'he': ['ה', 'ו', 'ב', 'ל', 'מ', 'ש', 'כ', 'וה', 'וב', 'ול', 'ומ', 'וש', 'שה', 'מה', 'כש', 'שב', 'של']}
MAX_BYTES = 2 * 10**9  # read at most this much of a source
# zh: gambling and porn spam pages that LDNOOBW misses (document level)
SPAM = {'zh': ['时时彩', '分分快三', '快三', '娱乐城', '博彩', '彩票', '棋牌', '百家乐', '六合彩', '管家婆', '六肖', '开奖',
               'bbin', 'dafa888', 'av在线', 'a片', '无码', '人妻', '乱伦', '乱纶', '色情', '裸聊', '约炮', '午夜影院', '福利社']}
# my: zawgyi (legacy encoding, not unicode burmese): vowel sign e or medial ya at the start of a word, or the virama
# used as asat (not followed by a consonant)
ZAWGYI = re.compile(r'(?:^|[^က-႟])[ေျ]|္(?![က-အ])|[ၚၠ-႗]')
KATAKANA = re.compile(r'^[゠-ヿ]+$')
KANJI = re.compile(r'^[㐀-䶿一-鿿々]+$')


def nfc(s):
    return unicodedata.normalize('NFC', s)


def wordchar(c):
    return c.isalnum() or unicodedata.category(c).startswith('M')


def match(term, low, lang):
    """True if the term's first occurrence is a whole word"""
    i = low.find(term)
    if i < 0:
        return False
    j = i + len(term)
    if lang == 'ja':  # a katakana or kanji term is not part of a longer katakana or kanji run
        for script in (KATAKANA, KANJI):
            if script.match(term):
                return not (i > 0 and script.match(low[i - 1])) and not (j < len(low) and script.match(low[j]))
        return True
    if lang in NO_SPACES:
        return True
    a = i
    while a > 0 and wordchar(low[a - 1]):
        a -= 1
    left = a == i or not wordchar(term[0]) or low[a:i] in CLITICS.get(lang, ())
    right = j == len(low) or not wordchar(low[j]) or not wordchar(term[-1])
    return left and right


WORD = re.compile(r'\w[\w\u0300-\u036f\u0900-\u0dff\u1000-\u109f\u0591-\u05c7\u064b-\u065f\u0670]*')


def name(term, sent, low, lang):
    """a lowercase term matched capitalized inside the sentence, likely a name: 'baker' in 'Baker Mayfield'"""
    i = low.find(term.lower())
    if len(low) != len(sent):
        return False
    if lang == 'en' and term[0].isupper() and sent[i].islower():  # 'Polish' in 'paint and polish'
        return True
    if term != term.lower() or not sent[i].isupper():
        return False
    return any(c.isalpha() for c in sent[:i])  # capitalized only because it starts the sentence: fine


def load_wordlist(wordlist_dir, lang):
    """the language's wordlists, else those of all languages"""
    files = glob(os.path.join(wordlist_dir, lang, '*')) or glob(os.path.join(wordlist_dir, '*', '*'))
    words = set()
    for path in files:
        with open(path, encoding='utf-8', errors='ignore') as f:
            words |= {nfc(l.strip().lower()) for l in f if l.strip() and ' ' not in l.strip()}
    return words


def offensive(low, term, words, lang):
    """a word of the sentence (other than the term's) is listed or contains a listed word"""
    if lang in NO_SPACES:
        return any(w in low for w in words if len(w) > 1 and w not in term)
    exempt = set(WORD.findall(term))
    for w in WORD.findall(low):
        if w in exempt:
            continue
        k = 2 if unicodedata.name(w[0], '').startswith(('HANGUL', 'CJK')) else 4
        if w in words or any(w[i:j] in words for i in range(len(w)) for j in range(i + k, len(w) + 1)):
            return True
    return False


def load_ldnoobw(ldnoobw_dir, lang):
    """single words and phrases of the language's LDNOOBW list and the english one"""
    entries = set()
    for name in {lang, 'en'}:
        path = os.path.join(ldnoobw_dir, name)
        if os.path.isfile(path):
            with open(path, encoding='utf-8') as f:
                entries |= {nfc(l.strip().lower()) for l in f if l.strip()}
    return {e for e in entries if ' ' not in e}, [e for e in entries if ' ' in e]


def obscene(text, lang, ldnoobw):
    """the document contains a listed word (whole word; substring for ja/zh/th/my) or phrase"""
    words, phrases = ldnoobw
    low = text.lower()
    if lang in NO_SPACES:
        return any(w in low for w in words) or any(p in low for p in phrases)
    return not words.isdisjoint(WORD.findall(low)) or any(p in low for p in phrases)


def script_ok(sent, lang):
    """letters only from the language's script; latin in a non-latin language up to half of the letters"""
    allowed = SCRIPTS.get(lang, {'LATIN'})
    letters = [unicodedata.name(c, '').split(' ')[0] for c in sent if c.isalpha()]
    if not letters or any(n not in allowed and n not in ('LATIN', 'FULLWIDTH') for n in letters):
        return False
    return 'LATIN' in allowed or sum(n in ('LATIN', 'FULLWIDTH') for n in letters) <= len(letters) / 2


def clean(sent, lang):
    """a complete, plain sentence in the language's script"""
    low = sent.lower()
    if any(w in low for w in STOPWORDS) or CODE.search(sent) or LISTY.search(sent) or BROKEN.search(sent):
        return False
    if '...' in sent or '…' in sent or '\ufffd' in sent or not script_ok(sent, lang):  # \ufffd: broken encoding
        return False
    if sum(c.isdigit() for c in sent) > len(sent) / 10:
        return False
    if not sent[0].isalnum() and sent[0] not in '"“„«»‘\'(¿¡「『':  # starts inside something: '/ Al-kebsi, ...', '); ...'
        return False
    depth = 0
    for c in sent:  # brackets in order, not only as many '(' as ')'
        depth += (c in '([') - (c in ')]')
        if depth < 0:
            return False
    # quote pairs: "…", “…”, „…“ (de, cs, ka, bg), „…” (pl, ro, hu), «…», »…« (da, de); a lone » is a breadcrumb
    if lang == 'he':  # gershayim in acronyms, often typed as '"': צה"ל, ארה"ב
        sent = re.sub(r'(?<=[\u05d0-\u05ea])["\u05f4](?=[\u05d0-\u05ea])', '', sent)
    if depth or sent.count('"') % 2 \
            or sum(map(sent.count, '„“”')) % 2 or sent.count('«') != sent.count('»') \
            or sent.count('「') != sent.count('」') or sent.count('『') != sent.count('』'):
        return False
    return True


def split_sentences(text, lang):
    """complete sentences of a text: ending with a sentence mark, not starting lowercase, 5-30 words"""
    ends = ENDS + (';' if lang == 'el' else '')
    lower = (lambda c: False) if lang == 'ka' else str.islower  # mkhedruli counts as lowercase, but ka has no case
    end = re.compile(rf'[{re.escape(ends)}][{re.escape(CLOSERS)}]*$')
    for line in re.split(r'[\n\r\t]+', text):
        pieces = []  # split at spaces after a sentence mark and its closers, which stay with the sentence
        for piece in re.split(rf'(?<=[{re.escape(ends + CLOSERS)}])\s+', line):
            if pieces and not end.search(pieces[-1]):  # a closer without a sentence mark: '(siehe oben) und'
                pieces[-1] += ' ' + piece
            else:
                pieces.append(piece)
        # rejoin pieces where the split was not a sentence end: the next word is lowercase, or the mark ends an
        # abbreviation or initial (a word of at most 2 letters, or 3 starting uppercase: 'Dr.', 'Nr.', 'J.')
        sents = []
        for piece in pieces:
            last = sents[-1].rstrip(ends + CLOSERS).split(' ')[-1] if sents else ''
            if sents and (lower(piece[:1]) or (last.isalpha() and (len(last) <= 2 or len(last) == 3 and last[0].isupper()))):
                sents[-1] += ' ' + piece
            else:
                sents.append(piece)
        for sent in sents:
            sent = nfc(' '.join(sent.split()))
            words = sent.split(' ')
            first = next((c for c in sent if c.isalpha()), '')
            if not 5 <= len(words) <= 30 or len(sent) < 25 or lower(first) or not end.search(sent):
                continue
            if any(len(w) > 30 for w in words) or len(words[-1].strip(ends + CLOSERS)) == 1:  # ends on an initial
                continue
            yield sent


def sentences(lang, ldnoobw):
    shards = sorted(glob(os.path.join(C4_PATH, f'c4-{C4_CODES.get(lang, lang)}.tfrecord-*-of-*.json.gz')))
    shards = shards[5:] + shards[:5]  # from 00005 on, as the earlier selection
    if not shards and not os.path.exists(os.path.join(MCC_PATH, f'{lang}.txt')):
        return None, iter(())
    def texts():
        read = 0
        for path in shards or [os.path.join(MCC_PATH, f'{lang}.txt')]:
            with (gzip.open(path, 'rt', encoding='utf-8', errors='ignore') if shards else open(path, encoding='utf-8', errors='ignore')) as f:
                for line in f:
                    text = json.loads(line)['text'] if shards else line
                    read += len(text)
                    if read > MAX_BYTES:
                        return
                    if obscene(text, lang, ldnoobw):
                        continue
                    if any(s in text.lower() for s in SPAM.get(lang, ())):
                        continue
                    if lang == 'my' and ZAWGYI.search(text):
                        continue
                    yield text
    def gen():
        for text in texts():
            if lang == 'th':  # no sentence marks: split at spaces, 15-80 characters
                for sent in re.split(r'\s+', text):
                    sent = nfc(sent)
                    if 15 <= len(sent) <= 80 and clean(sent, lang):
                        yield sent
                continue
            if lang in NO_SPACES:  # split after the script's sentence marks, which stay with the sentence; 10-80 characters (my: 150)
                for sent in re.split(SEGMENTATION_NO_SPACES[lang], text):
                    sent = nfc(' '.join(sent.split()))
                    if 10 <= len(sent) <= (150 if lang == 'my' else 80) and sent[-1] in '。！？!?။' and clean(sent, lang):
                        yield sent
                continue
            for sent in split_sentences(text, lang):
                if clean(sent, lang):
                    yield sent
    return ('c4' if shards else 'reddit'), gen()


def extract(args):
    lang, terms_dir, wordlist_dir, ldnoobw_dir, out_dir = args
    words = load_wordlist(wordlist_dir, lang)
    with open(os.path.join(terms_dir, f'{lang}-terms.txt'), encoding='utf-8') as f:
        terms = list(dict.fromkeys(nfc(l.strip()) for l in f if l.strip()))
    if os.environ.get('DROP'):
        with open(os.environ['DROP'], encoding='utf-8') as f:
            dropped = {nfc(l.rstrip('\n').split('\t', 1)[1]) for l in f if l.startswith(lang + '\t')}
        terms = [t for t in terms if t not in dropped]
    source, sents = sentences(lang, load_ldnoobw(ldnoobw_dir, lang))
    if source is None:
        return lang, None, 'no source'
    excluded = set()
    if os.environ.get('EXCLUDE'):
        with open(os.environ['EXCLUDE'], encoding='utf-8') as f:
            excluded = {tuple(l.rstrip('\n').split('\t', 2)[1:]) for l in f if l.startswith(lang + '\t')}
    best, skipped = {}, 0  # term -> sentence
    all_terms = terms
    n_cand = int(os.environ.get('CANDIDATES', 1))
    if n_cand > 1:
        with open(os.environ['TERMS'], encoding='utf-8') as f:
            terms = [nfc(l.rstrip('\n').split('\t', 1)[1]) for l in f if l.startswith(lang + '\t')]
    all_lows = {t.lower() for t in all_terms}
    lows = {t: t.lower() for t in terms}
    cands = {t: [] for t in terms}
    open_terms = set(terms)
    for sent in sents:
        low = sent.lower()
        if not any(lows[t] in low for t in open_terms):
            continue
        if sum(1 for l in all_lows if l in low and match(l, low, lang)) >= 3:  # a list: 'Germany, France, Italy and Spain'
            continue
        for t in list(open_terms):
            if lows[t] in low and match(lows[t], low, lang) and (t, sent) not in excluded and not name(t, sent, low, lang):
                if offensive(low, lows[t], words, lang):
                    skipped += 1
                    continue
                if sent not in cands[t]:
                    cands[t].append(sent)
                best.setdefault(t, sent)
                if len(cands[t]) >= n_cand:
                    open_terms.discard(t)
        if not open_terms:
            break
    if n_cand > 1:
        with open(os.path.join(out_dir, f'{lang}-candidates.tsv'), 'w', encoding='utf-8') as f:
            for t in terms:
                for c in cands[t]:
                    f.write(t + '\t' + c + '\n')
        return lang, source, 'candidates ' + ' '.join(f'{t}:{len(cands[t])}' for t in terms)
    with open(os.path.join(out_dir, f'{lang}-corpus.tsv'), 'w', encoding='utf-8') as f:
        for t in terms:
            if t in best:
                f.write(t + '\t' + best[t] + '\n')
    return lang, source, f'wordlist {len(words)}  terms {len(terms)}  found {len(best)}  not found {len(terms) - len(best)}  skipped as offensive {skipped}'


if __name__ == '__main__':
    terms_dir, wordlist_dir, ldnoobw_dir, out_dir = sys.argv[1:5]
    os.makedirs(out_dir, exist_ok=True)
    langs = sys.argv[5:] or sorted(os.path.basename(p)[:-10] for p in glob(os.path.join(terms_dir, '*-terms.txt')))
    with Pool(6) as pool:
        for lang, source, summary in pool.imap_unordered(extract, [(l, terms_dir, wordlist_dir, ldnoobw_dir, out_dir) for l in langs]):
            print(f'{lang:3} {source}  {summary}', flush=True)
