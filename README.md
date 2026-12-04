# MultiCorpus LM

## Abstract

MultiCorpus LM is a command-line implementation of a word-level, decoder-only Transformer trained on multiple local text datasets. TXT, CSV, and JSONL files are processed separately, converted to a shared training vocabulary, and combined into training batches for one model. The project records corpus statistics and both combined and per-dataset validation results.

## Objective

The objective is to examine next-token prediction using several text collections while preserving document boundaries and separating training material from validation material. The implementation supports dataset-specific text fields, exact document deduplication, reproducible partitions, model serialization, and autoregressive text generation.

## Installation

Use Python 3.11.

```bash
git clone https://github.com/malliknas/multicorpus-lm.git
cd multicorpus-lm
python -m venv .venv
```

Activate the environment in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Dataset inputs

| Format | Interpretation | Text selection |
| --- | --- | --- |
| TXT | One file is one document | Entire file |
| CSV | Each row is one document | A named column; `text` by default |
| JSONL | Each line is one JSON object and one document | A named string field; `text` by default |

Files must use UTF-8 encoding; an optional UTF-8 byte-order mark is accepted. Paths containing spaces should be quoted. JSONL text fields are top-level fields. Numeric, missing, or invalid text fields produce an explanatory error.

The included files contain synthetic research notes and fictional project descriptions. They are demonstration data rather than an external benchmark. Private data can be placed in `data/private/`, which is excluded from Git tracking.

### Multiple paths

Inspect the inputs and partitions before training:

```bash
python -m multicorpus inspect --data data/notes.txt data/projects.csv data/observations.jsonl
```

Train one model using all three files:

```bash
python -m multicorpus train --data data/notes.txt data/projects.csv data/observations.jsonl --output artifacts/combined
```

The `--data` option also accepts repeated groups, such as `--data first.txt second.csv --data third.jsonl`. The command accepts explicit file paths rather than directories or automatic downloads.

When structured files share the same text-field name:

```bash
python -m multicorpus train --data data/private/first.csv data/private/second.jsonl --text-field body --output artifacts/custom
```

### Dataset manifest

For different text fields or explicit dataset names, use a JSON manifest:

```json
{
  "datasets": [
    {"name": "notes", "path": "data/notes.txt"},
    {"name": "articles", "path": "data/private/articles.csv", "text_field": "body"},
    {"name": "records", "path": "data/private/records.jsonl", "text_field": "content"}
  ]
}
```

Paths inside a manifest are relative to the manifest file. Dataset names must be unique. A runnable manifest for the included samples is provided at `datasets.example.json`:

```bash
python -m multicorpus inspect --manifest datasets.example.json
python -m multicorpus train --manifest datasets.example.json --output artifacts/from-manifest
```

## Methodology

Each file is parsed into documents. Text is lowercased and divided into word and punctuation tokens. Exact duplicates are identified from normalized token sequences across all inputs; the first occurrence is retained. Empty records and documents too short to form a window are counted in the dataset report.

For a dataset containing two or more usable documents, entire documents are assigned to training or validation using the random seed. The validation allocation is approximately 20% of documents, with at least one document retained in each partition. For a dataset containing one usable document, its final 20% of tokens form the validation partition instead. Both segments must be longer than the context length.

The vocabulary is fitted only on the combined training partitions. Unseen validation tokens are encoded as `<unk>`. Windows are created within individual documents and never cross document, dataset, or partition boundaries. Training windows from all datasets are shuffled together.

```mermaid
flowchart TD
    A[TXT files] --> D[Read and validate documents]
    B[CSV text columns] --> D
    C[JSONL text fields] --> D
    D --> E[Remove exact duplicate documents]
    E --> F[Split each dataset into training and validation]
    F --> G[Fit one vocabulary on training text]
    G --> H[Create windows within each document]
    H --> I[Combine and shuffle training windows]
    I --> J[Train one causal Transformer]
    J --> K[Evaluate each dataset and the combined validation set]
    K --> L[Save model, vocabulary, and experiment records]
```

Training weights each window equally. A dataset contributing more windows has a larger influence on training; the implementation does not automatically balance datasets. The dataset report records the window counts so this distribution can be inspected. Input order determines which occurrence of a duplicate is retained.

### Step-by-step example

```mermaid
flowchart TD
    A[1. Select several dataset files] --> B[2. Choose the text field for each structured file]
    B --> C[3. Reserve validation text from each dataset]
    C --> D[4. Convert training words to shared token numbers]
    D --> E[5. Predict the next token and compare it with the actual token]
    E --> F[6. Update the model using windows from all datasets]
    F --> G[7. Measure validation loss and retain the best weights]
    G --> H[8. Enter a prompt and generate one token at a time]
```

For a context of two tokens, the following examples remain separate:

| Document | Input window | Target window |
| --- | --- | --- |
| A: `the model reads data` | `the model` | `model reads` |
| B: `tokens receive numerical identifiers` | `tokens receive` | `receive numerical` |

The model can train on both examples in a batch, but it does not create an example joining the end of document A to the beginning of document B. A causal attention mask restricts each position to the available prefix.

## Model and training configuration

| Parameter | Default |
| --- | --- |
| Context length | 32 tokens |
| Window stride | 8 tokens |
| Maximum vocabulary size | 4,000, including `<unk>` |
| Embedding dimension | 64 |
| Attention heads | 4 |
| Transformer blocks | 2 |
| Feed-forward dimension | 128 |
| Dropout | 0.2 |
| Batch size | 16 |
| Maximum epochs | 20 |
| Optimizer | AdamW; learning rate 0.001; weight decay 0.01 |
| Early stopping | Validation loss; patience 3; restore best weights |
| Random seed | 42 |

The network uses sinusoidal positional encodings, causal self-attention, residual connections, layer normalization, and feed-forward layers. Training minimizes sparse categorical cross-entropy over next-token targets. Windows are yielded during iteration rather than stored as a complete expanded window array. The parsed documents and encoded token arrays remain in memory.

## Text generation

```bash
python -m multicorpus generate --run artifacts/combined --prompt "The experiment" --tokens 40 --temperature 0.8 --top-k 20
```

Temperature controls the sharpness of the sampling distribution. Top-k filtering limits sampling to the highest-scoring eligible tokens; `--top-k 0` disables the filter. `--repetition-penalty` applies a penalty to tokens appearing in the preceding 20 positions. The unknown token is excluded during generation. A prompt must contain at least one known vocabulary token.

## Results

The [experiment report](docs/experiment.md) records an actual training run over the three supplied sample datasets, including per-dataset validation scores, training curves, and generated continuations. These measurements describe the synthetic sample collection and are not evidence of general language ability.

![Training and validation loss and accuracy](docs/training_history.png)

## Experiment records

```text
artifacts/combined/
  model.keras
  vocabulary.json
  config.json
  datasets.json
  metrics.json
  history.json
  history.csv
  training_history.png
```

The configuration records hyperparameters and hashes linking the saved model and vocabulary. `datasets.json` records input-file hashes, normalized document hashes, split methods, exclusions, token counts, window counts, and unknown-token fractions. `metrics.json` contains combined and per-dataset validation scores. Loading verifies recorded artifact hashes, vocabulary dimensions, and context length.

Choose a new output directory for each experiment. Training refuses to overwrite a nonempty directory. Model files and vocabulary files can retain information from the training text, so public examples use synthetic data.

## Validation

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests cover the three input formats, per-file text fields, duplicate detection, partition separation, document boundaries, TensorFlow iteration, causal attention, serialization, artifact consistency, and sampling. GitHub Actions also inspects the sample manifest and runs a training, loading, and generation check.

All command-line options are listed by `python -m multicorpus inspect --help`, `python -m multicorpus train --help`, and `python -m multicorpus generate --help`.

## Limitations

- The word-level tokenizer has limited coverage of unseen terms.
- Exact duplicate removal does not detect paraphrases or near duplicates.
- Repeated language can still occur across partitions, particularly in synthetic or single-document datasets.
- Validation scores weight windows equally, and overlapping windows can score the same source tokens repeatedly.
- High unknown-token fractions limit interpretation of validation loss and perplexity.
- Dataset sizes determine their training influence; explicit balancing is not implemented.
- Parsing and encoded documents remain in memory, so large corpora require additional preprocessing or a different data-loading design.
- Generated text can be repetitive, grammatically incorrect, or factually unsupported.

## Licensing

See [LICENSE](LICENSE).
