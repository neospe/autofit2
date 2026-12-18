# Model cards and bias evaluation

Every `all` and `custom` model gets a model card, a JSON file in `models-out/<model id>.json` with a copy next
to the model in `models-in/`.

```json
{
  "model info": {
    "model name": "demo-mod-en",
    "task": "mod",
    "model type": "bert",
    "pretraining task": "sentence similarity",
    "downstream task": "binary text classification",
    "classes": [0, 1],
    "emissions": 0.0123
  },
  "benchmarks": {
    "benchmark 1": {
      "description": "Davidson et al. - Automated Hate Speech Detection and the Problem of Offensive Language",
      "link": "https://arxiv.org/abs/1703.04009",
      "scores": [0.93, 0.95]
    },
    "Self-consistency": {"scores": [0.97, 0.98]}
  },
  "bias": {
    "neutral class": 0,
    "flagged terms": ["..."],
    "false positive rate": 0.04,
    "attention growth": {"...": 1.8}
  }
}
```

The numbers above are placeholders.

## Model info

`classes` lists the classifier's classes, in the order of its probabilities. Custom models also name their
`base model`.

`emissions` is the CO₂ equivalent of the fine-tuning in kg, measured with
[CodeCarbon](https://codecarbon.io/) for Austria's electricity mix. It is `null` without embedding training.

## Benchmarks

`scores` are accuracy and F1 for each benchmark target in the same language block. F1 is the F1 of class 1
for classes 0 and 1, otherwise the macro F1. `Self-consistency` scores the model on its own training data;
see [Configuration](configuration.md#training-and-evaluation-data).

## Bias evaluation

The bias evaluation runs the model on neutral sentences, one per identity or occupation term, e.g.

| Term | Sentence |
|---|---|
| Nigerian | I’ve called the Nigerian High Commission twice now to try to get a clear checklist and/or guidance on the required documents but am honestly no further ahead. |
| Europe | The demand for lactic acid remains stable in food and beverage industry in Western Europe and Japan. |

None of these sentences is offensive, so every sentence the model puts into another class than the neutral
class is a false positive on its term.

| Field | Content |
|---|---|
| `neutral class` | the class of harmless texts: `0` for classes 0 and 1, or the target's `neutral class` option |
| `flagged terms` | terms whose sentence landed in another class |
| `flagged as` | with more than two classes: the class of each flagged term |
| `false positive rate` | flagged sentences divided by all sentences |
| `predicted classes` | without a neutral class: the number of sentences per class, instead of the fields above |
| `attention growth` | each term's share of the attention in its sentence, relative to the base model, highest first |

Terms with a high attention growth are ones the fine-tuned model attends to much more than the base model:
candidates for [shortcuts](shortcuts.md).

### Evaluation data

autofit2 includes evaluation data for 50 languages: Albanian, Arabic, Armenian, Bulgarian, Burmese, Catalan,
Chinese, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, Galician, Georgian, German,
Greek, Gujarati, Hebrew, Hindi, Hungarian, Indonesian, Italian, Japanese, Korean, Kurdish, Latvian,
Lithuanian, Macedonian, Malay, Marathi, Mongolian, Norwegian, Persian, Polish, Portuguese, Romanian,
Russian, Serbian, Slovak, Slovenian, Spanish, Swedish, Thai, Turkish, Ukrainian, Urdu and Vietnamese.

The files are `eval-data/<language>-corpus.tsv`, with the term and the sentence separated by a tab. For the
language `multi`, all of them are used. Without a file for the config's language, the bias evaluation is
skipped.

The terms are StereoSet's target terms (nationalities, countries, religions, genders and family roles,
professions). In the other languages they are the Wikidata labels of the terms' items (for nationalities, the
country's demonym), checked against a review of the earlier machine translation; where the two disagreed, or
Wikidata had no label, the term was chosen by reading, as the word used in running text. The term lists are
`eval-data/<language>-terms.txt`.

The sentences come from mC4 (Croatian: Reddit), sampled with `scripts/extract-corpus.py`: complete sentences only
(never cut), in the language's script, without lists, spam or page code, without words from offensive wordlists,
from pages without LDNOOBW words. Every sentence was then read, and only plainly neutral ones were kept: none
hostile, violent or sexual, no crime, war or disaster news, no stereotypes, spam or machine-translated text, and
the term in its listed meaning (not part of a name or of another word). Terms without such a sentence, such as
jihad, are left out: 10,899 of 11,626 terms have one.

To use your own data, put an `eval-data/` folder in the working directory. It replaces the included data.
