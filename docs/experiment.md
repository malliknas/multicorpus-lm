# Multi-dataset training experiment

This experiment was executed on December 5, 2026 using Python 3.11, TensorFlow 2.19.0, and a Windows CPU. All input documents are synthetic. The experiment demonstrates a combined training procedure rather than a language-quality benchmark.

## Command

```bash
python -m multicorpus train --data data/notes.txt data/projects.csv data/observations.jsonl --epochs 8 --output artifacts/example
```

Other parameters use the defaults in the README. The [configuration](config.json), [dataset report](datasets.json), [metrics](metrics.json), and [training history](history.json) contain the recorded values. Numerical results can vary across hardware and dependency environments.

## Dataset partitions

| Dataset | Split method | Training tokens | Validation tokens | Training windows | Validation windows | Unknown validation tokens |
| --- | --- | --- | --- | --- | --- | --- |
| notes | token_tail | 279 | 70 | 31 | 5 | 37.14% |
| projects | documents | 555 | 111 | 50 | 10 | 0.00% |
| observations | documents | 550 | 110 | 50 | 10 | 0.00% |

The collection contains 131 training windows and 25 validation windows. The fitted vocabulary contains 276 tokens, including the unknown token. No empty, short, or exact duplicate records were excluded in this sample run.

## Model and evaluation

The model has 102,548 parameters. Training completed 8 epochs, and the weights from epoch 8 were selected by validation loss.

| Validation set | Cross-entropy loss | Token accuracy | Perplexity |
| --- | --- | --- | --- |
| Combined | 4.8994 | 10.00% | 134.21 |
| notes | 6.7172 | 6.88% | 826.47 |
| projects | 4.3014 | 13.12% | 73.80 |
| observations | 4.5886 | 8.44% | 98.36 |

![Training and validation loss and accuracy](training_history.png)

Perplexity is the exponential of cross-entropy loss, with the exponent capped at 80 for numerical safety. Combined loss is weighted by validation windows rather than by dataset. Per-dataset perplexities should not be averaged to reconstruct combined perplexity.

## Generated continuations

The saved model was loaded before generating these samples. Each uses 30 appended tokens, top-k 10, repetition penalty 1.1, and seed 42.

Temperature 0.7:

```text
The experiment a . with , the input a a the and . that a , . the . the , and a . using with a the . the the a
```

Temperature 1.0:

```text
The experiment with . project are the input , with the and . examples , with . the and the records a are . counted using , the . the the are
```

Temperature 1.3:

```text
The experiment project and records are the input are with the and and examples , with and . a the records , with and counted using are the and the the that
```

## Interpretation

The three input formats contribute to one model and one vocabulary. Validation performance differs across datasets. The TXT tail contains substantially more unknown tokens than the structured examples, limiting the comparability of its score. The synthetic CSV and JSONL records also share substantial phrasing despite being distinct documents.

Generated text remains unreliable. These results do not establish that combining datasets improves generation quality. Such a claim would require controlled single-dataset baselines, independent evaluation documents, larger collections, and repeated runs.
