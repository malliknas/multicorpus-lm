import csv
import json

import numpy as np
import pytest

from multicorpus.data import DatasetSpec, prepare, read_documents, specifications


def csv_file(path, texts, field="text"):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[field, "id"])
        writer.writeheader()
        writer.writerows({field: text, "id": index} for index, text in enumerate(texts))
    return path


def test_windows_never_cross_documents_or_sources(tmp_path):
    left, right = tmp_path / "left.txt", tmp_path / "right.txt"
    left.write_text("alpha " * 60)
    right.write_text("beta " * 60)
    corpus = prepare(specifications([left, right]), context=4, stride=2)
    assert {doc.dataset for doc in corpus.training} == {"left", "right"}
    assert corpus.count() == 44
    for partition in ["training", "validation"]:
        for x, y in corpus.windows(partition):
            assert x.shape == y.shape == (4,) and len(set(x) | set(y)) == 1
            assert 0 not in x


def test_document_split_and_train_only_vocabulary(tmp_path):
    source = csv_file(tmp_path / "records.csv", [f"record{i} " * 12 for i in range(4)])
    corpus = prepare(specifications([source]), context=4, seed=17)
    report = corpus.report["datasets"][0]
    assert report["split_method"] == "documents"
    assert set(report["training_documents"]).isdisjoint(report["validation_documents"])
    assert all(np.all(doc.tokens == 0) for doc in corpus.validation)
    assert all(np.all(doc.tokens != 0) for doc in corpus.training)
    repeated = prepare(specifications([source]), context=4, seed=17)
    assert repeated.report == corpus.report


def test_exact_duplicate_documents_removed_across_formats(tmp_path):
    shared = "shared " * 12
    first = csv_file(tmp_path / "one.csv", [shared, "first " * 12])
    second = tmp_path / "two.jsonl"
    second.write_text("\n".join(json.dumps({"text": text}) for text in
                                  [shared.upper(), "second " * 12, "third " * 12]))
    corpus = prepare(specifications([first, second]), context=4)
    assert corpus.report["datasets"][1]["duplicate_records"] == 1
    train_hashes = set().union(*(set(d["training_documents"]) for d in corpus.report["datasets"]))
    val_hashes = set().union(*(set(d["validation_documents"]) for d in corpus.report["datasets"]))
    assert train_hashes.isdisjoint(val_hashes)


def test_empty_and_short_records_are_reported(tmp_path):
    source = csv_file(tmp_path / "records.csv", ["alpha " * 12, "beta " * 12, "", "short text"])
    corpus = prepare(specifications([source]), context=4)
    report = corpus.report["datasets"][0]
    assert report["records_read"] == 4 and report["empty_records"] == 1 and report["short_records"] == 1


def test_single_document_tail_has_disjoint_positions(tmp_path):
    source = tmp_path / "tokens.txt"
    source.write_text(" ".join(f"word{i}" for i in range(50)))
    corpus = prepare(specifications([source]), context=4, stride=1)
    report = corpus.report["datasets"][0]
    assert report["split_method"] == "token_tail" and report["split_token"] == 40
    assert "word39" in corpus.vocabulary.lookup and "word40" not in corpus.vocabulary.lookup
    assert len(corpus.training[0].tokens) == 40 and len(corpus.validation[0].tokens) == 10


def test_manifest_resolves_paths_and_different_text_fields(tmp_path):
    csv_file(tmp_path / "a.csv", ["alpha " * 12, "beta " * 12], field="body")
    (tmp_path / "b.jsonl").write_text("\n".join(json.dumps({"content": s}) for s in ["gamma " * 12, "delta " * 12]))
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps({"datasets": [
        {"name": "a", "path": "a.csv", "text_field": "body"},
        {"name": "b", "path": "b.jsonl", "text_field": "content"}]}))
    corpus = prepare(specifications(manifest=manifest), context=4)
    assert {doc.dataset for doc in corpus.training} == {"a", "b"}


def test_csv_multiline_text_and_utf8_bom(tmp_path):
    path = csv_file(tmp_path / "multiline.csv", ["Café, data\nsecond line", "another record"])
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
    documents, _ = read_documents(DatasetSpec(path, "multiline"))
    assert documents[0][1] == ["café", ",", "data", "second", "line"]


@pytest.mark.parametrize("name,content,field,message", [
    ("bad.csv", "wrong\nvalue\n", "text", "missing column"),
    ("bad.jsonl", "{broken}\n", "text", "invalid JSON"),
    ("bad.jsonl", '{"wrong": "value"}\n', "text", "expected an object"),
    ("bad.jsonl", '{"text": 17}\n', "text", "must be a string"),
    ("bad.json", "[]", "text", "supported formats"),
])
def test_invalid_formats_have_explanatory_errors(tmp_path, name, content, field, message):
    path = tmp_path / name
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        read_documents(DatasetSpec(path, "bad", field))


def test_duplicate_paths_and_insufficient_text_are_rejected(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("short text")
    with pytest.raises(ValueError, match="more than once"):
        specifications([path, path])
    with pytest.raises(ValueError, match="no unique documents"):
        prepare(specifications([path]), context=4)
    path.write_text("alpha " * 10)
    with pytest.raises(ValueError, match="both partitions"):
        prepare(specifications([path]), context=4)


def test_tensorflow_dataset_count_and_shapes(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("alpha beta " * 40)
    corpus = prepare(specifications([path]), context=4, stride=3)
    batches = list(corpus.tf_dataset("validation", batch_size=3).as_numpy_iterator())
    assert sum(len(x) for x, _ in batches) == corpus.count("validation")
    assert all(x.shape == y.shape and x.shape[1] == 4 for x, y in batches)
