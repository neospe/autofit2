# Multiple classes

A target can have any number of classes. The contrastive fine-tuning pairs texts of the same class and of
different classes, and the classifier gives a probability for each class.

Name the classes with [`labels`](loaders.md#mapping-labels), and for the bias evaluation, set the class of
harmless texts:

```json
"all": {
  "options": {"neutral class": "neither"},
  "loader": ["hf('tdavidson/hate_speech_offensive', text='tweet', label='class', labels={0: 'hate', 1: 'offensive', 2: 'neither'})"]
}
```

With more than two classes:

- **F1** is the macro F1, the mean over classes. With classes 0 and 1, it is the F1 of class 1.
- The **bias evaluation** counts a neutral sentence as flagged if it lands in any class other than the
  neutral class, and lists the class under `flagged as`. Without a neutral class, it counts the neutral
  sentences per class.
- The **server** returns the probability of each class, e.g.
  `{"hate": 0.02, "offensive": 0.11, "neither": 0.87}`.

## Several classes per text

For texts that can belong to several classes at once, train one target per class against all the others
(one-vs-rest), and keep every class whose score passes a threshold. For example, with task keys `sports`,
`politics` and `tech`, and for `sports`:

```json
"loader": ["csv('articles.csv', labels={'sports': 1, 'politics': 0, 'tech': 0})"]
```

An `all` target per class fine-tunes an embedding for each class. It is cheaper to fine-tune one embedding
and train a `custom` target per class on it:

1. Fine-tune one embedding with an `all` target on all classes.
2. In a second config, train a `custom` target per class with `"train embedding": false` and the embedding
   from step 1 as the `model file`.

Each class then only adds a classifier. All of them are served from the same ONNX export, added with
[`autofit2-export --heads`](serving.md#export), and classes can be added later without retraining the others.
