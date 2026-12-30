# UFV · Crop disease vision

**Computer vision · 96.7% reported accuracy**

## Workflow

![UFV · Crop vision evaluation workflow](workflow.svg)

The public evaluator generates a confusion matrix from test rows only. It includes an illustrative dataset.


The project used computer vision to recognize signs of crop disease. The original dataset, model weights, training framework and split manifest are not available in this public release. The aggregate accuracy alone cannot reconstruct individual predictions.

## Inspect classification errors

This standalone tool checks that a source group appears in only one split. It then calculates accuracy, support, precision, recall and F1 on the test rows and writes a labeled confusion matrix. Group related images from one plant or capture session together before partitioning.

```sh
python3 report.py example.csv --example
python3 -m unittest
```

![Confusion matrix for a synthetic fixture](example.svg)

### Synthetic example only

[Input](example.csv) · [Per-class report](example.json) · [Evaluator](report.py)

The sample contains six training rows, two validation rows and eight test rows. Its labels and predictions were invented to illustrate two different mistakes. They do not describe the original UFV dataset or reproduce its reported accuracy.

To score another export, supply the same columns. Use unique image IDs, a group ID, a split of train, val or test and an actual label. Only test rows require a prediction. The tool writes JSON and SVG alongside the CSV. Use `--example` only for synthetic data.
