import json

import pytest

from stylometry.data.loaders import Corpus, load_csv, load_directory, load_json


def test_corpus_basics():
    corpus = Corpus(["a", "b", "c"], ["z", "y", "z"], ["1", "2", "3"])
    assert len(corpus) == 3
    assert corpus.author_counts() == {"y": 1, "z": 2}
    assert corpus.subset([2, 0]) == Corpus(["c", "a"], ["z", "z"], ["3", "1"])


def test_corpus_rejects_unequal_lengths():
    with pytest.raises(ValueError, match="same length"):
        Corpus(["a"], [], ["1"])


def test_load_directory_groups_chunks_by_work(tmp_path):
    for author, name in [("b", "x"), ("a", "emma__02"), ("a", "emma__01")]:
        (tmp_path / author).mkdir(exist_ok=True)
        (tmp_path / author / f"{name}.txt").write_text(f"é {name}", encoding="utf-8")
    (tmp_path / "README.md").write_text("ignored", encoding="utf-8")
    corpus = load_directory(tmp_path)
    assert corpus.texts == ["é emma__01", "é emma__02", "é x"]
    assert corpus.sources == ["a/emma", "a/emma", "b/x"]


def test_load_directory_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        load_directory(tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="no <author>"):
        load_directory(tmp_path)
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.txt").write_bytes(b"\xff\xfe\xfa")
    with pytest.raises(ValueError, match="UTF-8"):
        load_directory(tmp_path)


def test_load_csv_keeps_awkward_strings(tmp_path):
    path = tmp_path / "c.csv"
    path.write_text('author,text\nNA,"one, two\nthree"\n007,four\n', encoding="utf-8", newline="")
    corpus = load_csv(path)
    assert corpus.authors == ["NA", "007"]
    assert corpus.texts[0] == "one, two\nthree"
    assert len(set(corpus.sources)) == 2


def test_load_csv_names_the_missing_column(tmp_path):
    path = tmp_path / "c.csv"
    path.write_text("writer,text\na,b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="'author'"):
        load_csv(path)
    assert load_csv(path, author_column="writer").authors == ["a"]


def test_load_json_and_jsonl(tmp_path):
    records = [
        {"text": "one\u2028two", "author": "a", "source": "s"},
        {"text": "x", "author": "b", "source": "s"},
    ]
    array, lines = tmp_path / "c.json", tmp_path / "c.jsonl"
    array.write_text(json.dumps(records), encoding="utf-8")
    lines.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8"
    )
    assert load_json(array) == load_json(lines)
    assert load_json(array).sources == ["s", "s"]


def test_load_json_rejects_other_shapes(tmp_path):
    path = tmp_path / "c.json"
    path.write_text('{"text": "x"}', encoding="utf-8")
    with pytest.raises(ValueError, match="list of objects"):
        load_json(path)
    path.write_text('[{"text": 3, "author": "a"}]', encoding="utf-8")
    with pytest.raises(ValueError, match="record 1"):
        load_json(path)
