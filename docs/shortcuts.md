# Shortcut detection

![A planted shortcut](https://raw.githubusercontent.com/neospe/autofit2/master/shortcut.svg)

A classifier can learn to rely on words that merely co-occur with a label in its training data, e.g. an
identity term that appears often in hateful examples. These shortcuts work on the training data and fail
on everything else.

autofit2 finds them by comparing attention: after fine-tuning, it ranks words by how much more attention
the fine-tuned model pays to them than the base model. Words a model learned to associate with a label
stand out. The method is described in *Attention Shows the Shortcut: Detect-then-Mask Debiasing for SetFit*.

Background: [Which words did my classifier learn to rely on?](https://neospe.github.io/notes/shortcut-words/), and
[What is a word?](https://neospe.github.io/notes/what-is-a-word/) on counting attention per word in 50 languages.

## Detect-then-mask

With the target option `"mask shortcuts": true`, autofit2:

1. fine-tunes the embedding as usual,
2. measures, on up to 3,000 training texts, the share of attention each word receives, in the fine-tuned and
   in the base model (averaged over layers, heads and tokens),
3. takes the words whose share grew most: up to 50, each occurring at least 10 times and growing at least
   1.2 times,
4. keeps the ones in your wordlists of words the model may rely on,
5. removes the others from the training texts and fine-tunes the base model again.

This takes about twice the training time, and needs `train embedding` (the default).

The masked words are printed in the training log, for whoever trains the model. The model card leaves them out:
in moderation models they are often slurs, so a card without them can be published as it is. The card still
shows the effect of masking, since its bias evaluation and attention growth are measured on the retrained model.

## Wordlists

Wordlists go in `wordlists/<language>/`: any number of plain text files with one word per line. For `multi`,
the wordlists of all languages are used. Lines with spaces are ignored.

What belongs there depends on the task: for moderation, e.g. profanity, slur and insult lists; for sentiment,
a sentiment lexicon. These are the words the model is supposed to rely on.

A word counts as listed if it is in a list, or if it begins with a listed word of at least 4 letters (2 for
Korean, Chinese and Japanese characters). Base forms cover inflections and compounds this way: `lort` also
covers `lorte` and `lortet`. Shorter listed words also cover their plural with `s` or `es`.

Identity terms from the [bias evaluation data](model-cards.md#bias-evaluation) never count as listed, even if
they are in a wordlist.

## Limits

Masking removes shortcut words from the training texts. It can't fix bias in the labels themselves.

Without masking, the ranking is still part of every model card: the bias evaluation lists each identity
term's [attention growth](model-cards.md#bias-evaluation).
