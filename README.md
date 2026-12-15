# Negation-Aware IMDb Sentiment Classification

COMP-672 final project by Guruteja Andraju.

## Question

Does adding adjacent two-word TF-IDF features improve logistic-regression
sentiment classification on IMDb reviews containing predefined negation cues,
compared with a unigram TF-IDF baseline?

The negation subset is fixed before test evaluation. It includes reviews with a
case-insensitive token match for `no`, `not`, `never`, `neither`, `nor`,
`cannot`, or a preserved contraction ending in `n't`. No stopword list is used.

## Systems

- Baseline: unigram TF-IDF + logistic regression.
- Proposed: unigram-and-bigram TF-IDF + logistic regression.
- Controlled settings: identical source data, split seed, preprocessing,
  classifier family, regularization grid, and metrics.

## Setup and execution

Python 3.11-3.13 on a CPU is sufficient.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python run_experiment.py --output-dir results
python predict.py "The film was not bad at all." --artifacts results
```

TensorFlow Datasets downloads the public IMDb review dataset on the first run.
The experiment uses IMDb's original test split as the final test set. After
normalization-based duplicate removal, the original training split is divided
into training (80%) and development (20%) with stratification and seed 17.
Vectorizers are fit only on the training portion. Development data selects `C`
from `{0.25, 1.0, 4.0}`; the final test set is evaluated once.

## Outputs

The `results/` directory contains:

- `metrics.json`: split sizes, tuning results, metrics and paired-bootstrap CI.
- `predictions.csv`: document IDs and both systems' predictions.
- `negation_test_ids.txt`: frozen IDs and size of the negation subset.
- `disagreement_examples.csv`: inspectable model disagreements.
- `macro_f1_comparison.png`: principal results figure.
- fitted vectorizers and logistic-regression models for inference.

## Measured results

The experiment retained 19,923 training reviews, 4,981 development reviews,
and 24,678 test reviews after duplicate removal. The predefined negation subset
contained 21,588 test reviews. The unigram baseline reached 0.8878 macro F1 on
that subset, while the unigram-and-bigram model reached 0.9049, a gain of
0.0170. A 5,000-sample paired document bootstrap estimated the accuracy gain as
0.0170 with a 95% percentile interval of [0.0139, 0.0199]. The gain exceeded the
predeclared 0.01 practical threshold.

The paired bootstrap resamples test documents in the negation subset and
estimates uncertainty in proposed-minus-baseline accuracy. A macro-F1 increase
of 0.01 on that subset is declared practically meaningful in advance; a smaller
or negative difference remains an informative experimental result.

## Data provenance

IMDb Large Movie Review Dataset, introduced by Maas et al. (2011), loaded via
TensorFlow Datasets. Reviews are used for noncommercial course research. Do not
commit the downloaded dataset cache.

## Responsible use and limitations

IMDb labels and vocabulary represent movie-review language and should not be
treated as reliable sentiment judgments for other domains, languages, dialects,
or individuals. Negation detection is a transparent lexical rule and does not
capture scope, sarcasm, implicit negation, or discourse context. Predictions are
research outputs, not decisions about people.

## Acknowledgments

OpenAI ChatGPT assisted with project planning, implementation scaffolding,
debugging, and drafting documentation. The student ran the experiments,
verified outputs, interpreted examples, and is responsible for the submitted
work. Scikit-learn and TensorFlow Datasets provide the software components.

