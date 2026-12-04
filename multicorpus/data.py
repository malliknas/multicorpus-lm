"""Load datasets, split documents, and enumerate windows without crossing boundaries."""
import csv
from dataclasses import dataclass
import hashlib
import io
from itertools import chain
import json
from pathlib import Path

import numpy as np

from .text import Vocabulary, words


@dataclass(frozen=True)
class DatasetSpec:
    path: Path
    name: str
    text_field: str = "text"


@dataclass(frozen=True)
class EncodedDocument:
    dataset: str
    document: str
    tokens: np.ndarray


@dataclass
class PreparedCorpus:
    vocabulary: Vocabulary
    training: list
    validation: list
    report: dict
    context: int
    stride: int

    def count(self, partition="training", dataset=None):
        return sum(len(range(0, len(doc.tokens) - self.context, self.stride))
                   for doc in getattr(self, partition) if dataset is None or doc.dataset == dataset)

    def windows(self, partition="training", dataset=None):
        for doc in getattr(self, partition):
            if dataset is None or doc.dataset == dataset:
                for start in range(0, len(doc.tokens) - self.context, self.stride):
                    end = start + self.context
                    yield doc.tokens[start:end], doc.tokens[start + 1:end + 1]

    def tf_dataset(self, partition="training", dataset=None, batch_size=16, seed=42):
        import tensorflow as tf
        count = self.count(partition, dataset)
        if not count or batch_size < 1:
            raise ValueError("A dataset needs at least one window and a positive batch size.")
        signature = (tf.TensorSpec((self.context,), tf.int32),) * 2
        result = tf.data.Dataset.from_generator(lambda: self.windows(partition, dataset),
                                                output_signature=signature)
        result = result.apply(tf.data.experimental.assert_cardinality(count))
        if partition == "training":
            result = result.shuffle(min(count, 10000), seed=seed, reshuffle_each_iteration=True)
        result = result.batch(batch_size).prefetch(1)
        options = tf.data.Options()
        options.threading.private_threadpool_size = 2
        options.threading.max_intra_op_parallelism = 1
        return result.with_options(options)


def specifications(paths=None, manifest=None, text_field="text"):
    """Manifest paths are interpreted relative to the manifest file."""
    if bool(paths) == bool(manifest):
        raise ValueError("Provide dataset paths or one manifest, but not both.")
    if manifest:
        manifest_path = Path(manifest)
        payload = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict) or not isinstance(payload.get("datasets"), list) or not payload["datasets"]:
            raise ValueError("A manifest must contain a nonempty datasets list.")
        specs = []
        for row in payload["datasets"]:
            if not isinstance(row, dict) or not isinstance(row.get("path"), str) or not row["path"]:
                raise ValueError("Each manifest entry needs a nonempty path string.")
            path = manifest_path.parent / row["path"]
            specs.append(DatasetSpec(path, row.get("name", path.stem), row.get("text_field", text_field)))
    else:
        specs = []
        names = set()
        for item in paths:
            path = Path(item)
            name = path.stem
            suffix = 2
            while name in names:
                name = f"{path.stem}_{suffix}"
                suffix += 1
            names.add(name)
            specs.append(DatasetSpec(path, name, text_field))
    if any(not isinstance(s.name, str) or not s.name.strip() or
           not isinstance(s.text_field, str) or not s.text_field for s in specs):
        raise ValueError("Dataset names and text fields must be nonempty strings.")
    if len({s.name for s in specs}) != len(specs):
        raise ValueError("Dataset names must be unique.")
    if len({s.path.resolve() for s in specs}) != len(specs):
        raise ValueError("The same dataset path was supplied more than once.")
    return specs


def read_documents(spec):
    payload = spec.path.read_bytes()
    text = payload.decode("utf-8-sig")
    extension = spec.path.suffix.lower()
    records = []
    if extension == ".txt":
        records = [(1, text)]
    elif extension == ".csv":
        reader = csv.DictReader(io.StringIO(text, newline=""))
        if spec.text_field not in (reader.fieldnames or []):
            raise ValueError(f"{spec.path}: CSV is missing column {spec.text_field!r}.")
        records = [(index, row.get(spec.text_field)) for index, row in enumerate(reader, start=2)]
    elif extension == ".jsonl":
        for index, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{spec.path}:{index}: invalid JSON: {error.msg}") from error
            if not isinstance(row, dict) or spec.text_field not in row:
                raise ValueError(f"{spec.path}:{index}: expected an object with field {spec.text_field!r}.")
            records.append((index, row[spec.text_field]))
    else:
        raise ValueError(f"{spec.path}: supported formats are TXT, CSV, and JSONL.")
    documents, empty = [], 0
    for row, content in records:
        if not isinstance(content, str):
            raise ValueError(f"{spec.path}:{row}: the text field must be a string.")
        tokens = words(content)
        if not tokens:
            empty += 1
            continue
        fingerprint = hashlib.sha256("\x1f".join(tokens).encode("utf-8")).hexdigest()
        documents.append((f"{spec.name}:{row}", tokens, fingerprint))
    return documents, {"file_sha256": hashlib.sha256(payload).hexdigest(),
                       "records_read": len(records), "empty_records": empty}


def prepare(specs, context=32, stride=8, validation_fraction=0.2, max_vocab=4000, seed=42):
    if not specs:
        raise ValueError("At least one dataset is required.")
    if not isinstance(context, int) or context < 2 or not isinstance(stride, int) or stride < 1:
        raise ValueError("context must be an integer of at least 2; stride must be a positive integer.")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")
    if len({spec.name for spec in specs}) != len(specs):
        raise ValueError("Dataset names must be unique.")
    rng = np.random.default_rng(seed)
    seen, train, validation, reports = set(), [], [], []
    for spec in specs:
        records, report = read_documents(spec)
        report.update({"name": spec.name, "path": str(spec.path), "text_field": spec.text_field,
                       "duplicate_records": 0, "short_records": 0})
        usable = []
        for doc_id, tokens, fingerprint in records:
            if fingerprint in seen:
                report["duplicate_records"] += 1
            elif len(tokens) <= context:
                report["short_records"] += 1
            else:
                seen.add(fingerprint)
                usable.append((doc_id, tokens, fingerprint))
        if not usable:
            raise ValueError(f"{spec.name}: no unique documents contain more than {context} tokens. "
                             "Reduce --context or supply longer, distinct text.")
        if len(usable) == 1:
            doc_id, tokens, fingerprint = usable[0]
            boundary = int(len(tokens) * (1 - validation_fraction))
            if min(boundary, len(tokens) - boundary) <= context:
                raise ValueError(f"{spec.name}: a single-document dataset needs more than {context} tokens "
                                 "in both partitions. Reduce --context, add documents, or supply longer text.")
            train.append((spec.name, doc_id + ":train", tokens[:boundary]))
            validation.append((spec.name, doc_id + ":validation", tokens[boundary:]))
            report["split_method"] = "token_tail"
            report["split_token"] = boundary
            report["training_documents"] = report["validation_documents"] = [fingerprint]
        else:
            order = rng.permutation(len(usable))
            n_val = min(len(usable) - 1, max(1, round(len(usable) * validation_fraction)))
            val_indices = set(order[:n_val].tolist())
            train_hashes, val_hashes = [], []
            for index, (doc_id, tokens, fingerprint) in enumerate(usable):
                if index in val_indices:
                    validation.append((spec.name, doc_id, tokens))
                    val_hashes.append(fingerprint)
                else:
                    train.append((spec.name, doc_id, tokens))
                    train_hashes.append(fingerprint)
            report.update({"split_method": "documents", "training_documents": train_hashes,
                           "validation_documents": val_hashes})
        reports.append(report)
    vocab = Vocabulary.fit(chain.from_iterable(tokens for _, _, tokens in train), max_vocab)
    encoded = lambda docs: [EncodedDocument(name, doc_id, np.asarray(vocab.encode(tokens), dtype=np.int32))
                            for name, doc_id, tokens in docs]
    corpus = PreparedCorpus(vocab, encoded(train), encoded(validation), {}, context, stride)
    for report in reports:
        name = report["name"]
        training_docs = [doc for doc in corpus.training if doc.dataset == name]
        validation_docs = [doc for doc in corpus.validation if doc.dataset == name]
        val_tokens = sum(len(doc.tokens) for doc in validation_docs)
        report.update({"training_tokens": sum(len(doc.tokens) for doc in training_docs),
                       "validation_tokens": val_tokens,
                       "training_windows": corpus.count("training", name),
                       "validation_windows": corpus.count("validation", name),
                       "validation_unknown_fraction": sum(int(np.count_nonzero(doc.tokens == 0))
                                                          for doc in validation_docs) / val_tokens})
    corpus.report = {"datasets": reports, "vocabulary_size": len(vocab.tokens),
                     "training_windows": corpus.count(), "validation_windows": corpus.count("validation"),
                     "context": context, "stride": stride, "seed": seed}
    return corpus
