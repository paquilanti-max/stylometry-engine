"""The command line, run on a small synthetic corpus.

Until the features branch is merged, its loaders and default extractors are
replaced by the small versions below; afterwards the real ones are used.
"""

import importlib.util
import json
import os
import subprocess
import sys
import types
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

import stylometry
from stylometry import features as features_package
from stylometry.cli import _groups, _load_corpus, main
from stylometry.features.base import FeatureExtractor
from stylometry.features.lexical import LexicalExtractor

WORDS = ["the", "of", "and", "however", "sea", "moonlight", "it", "extraordinary", "we", "she"]
AUTHORS = ["Zoé", "[red]", "Ann", "Bob"]


class WordRates(FeatureExtractor):
    name = "words"

    def extract_document(self, document):
        words = document.lower_words
        return {word: words.count(word) / max(len(words), 1) for word in WORDS}


def _load_directory(path):
    files = sorted(Path(path).glob("*/*.txt"))
    texts = tuple(file.read_text(encoding="utf-8") for file in files)
    return StubCorpus(texts, tuple(file.parent.name for file in files))


class StubCorpus(namedtuple("Fields", ["texts", "authors"])):
    sources = None

    def __len__(self):
        return len(self.texts)


@pytest.fixture(autouse=True)
def _until_the_merge(monkeypatch):
    if not hasattr(features_package, "default_extractors"):
        monkeypatch.setattr(
            features_package,
            "default_extractors",
            lambda with_pos=False: [WordRates(), LexicalExtractor()],
            raising=False,
        )
    if importlib.util.find_spec("stylometry.data.loaders") is None:
        import stylometry.data

        module = types.ModuleType("stylometry.data.loaders")
        module.load_directory = _load_directory
        monkeypatch.setitem(sys.modules, "stylometry.data.loaders", module)
        monkeypatch.setattr(stylometry.data, "loaders", module, raising=False)


def write(author, number, length=150):
    taste = np.random.default_rng(author).dirichlet(np.full(len(WORDS), 1.0))
    rng = np.random.default_rng([author, number])
    return " ".join(rng.choice(WORDS, length, p=taste)) + "."


def fill(root, names, per_author):
    for index, name in enumerate(names):
        (root / name).mkdir(parents=True)
        for number in range(per_author):
            path = root / name / f"{name}-{number}.txt"
            path.write_text(write(index, number), encoding="utf-8")
    return root


@pytest.fixture(scope="session")
def corpus(tmp_path_factory):
    return fill(tmp_path_factory.mktemp("corpus"), AUTHORS, 6)


@pytest.fixture
def question(tmp_path):
    path = tmp_path / "question.txt"
    path.write_text(write(0, 99), encoding="utf-8")
    return path


def run(*arguments, code=0):
    result = CliRunner().invoke(main, [str(argument) for argument in arguments])
    assert result.exit_code == code, result.output
    return result


def test_features(question, tmp_path):
    data = json.loads(run("features", question, "--json").stdout)
    assert any(name.startswith("lexical__") for name in data["features"])
    out = tmp_path / "out.json"
    table = run("features", question, "--group", "lexical", "--output", out).stdout
    assert "lexical__" in table
    saved = json.loads(out.read_text(encoding="utf-8"))["features"]
    assert all(name.startswith("lexical__") for name in saved)
    assert "choose from" in run("features", question, "--group", "nope", code=2).stderr


def test_train_then_attribute(corpus, question, tmp_path):
    model = tmp_path / "authors.model"
    summary = json.loads(run("train", "--corpus", corpus, "--output", model, "--json").stdout)
    assert summary["authors"] == 4
    results = json.loads(run("attribute", question, "--model", model, "--json").stdout)
    assert results[0]["author"] == "Zoé"
    table = run("attribute", question, "--model", model, "--top", 4).stdout
    assert "Zoé" in table
    assert "[red]" in table


def test_train_then_verify(corpus, question, tmp_path):
    model = tmp_path / "pairs.model"
    run("train", "--task", "verification", "--corpus", corpus, "--output", model)
    known = [corpus / "Zoé" / f"Zoé-{i}.txt" for i in range(3)]
    result = json.loads(run("verify", question, *known, "--model", model, "--json").stdout)
    assert 0 <= result["probability"] <= 1
    assert "probability of same author" in run("verify", question, *known, "--model", model).stdout


def test_train_then_detect(question, tmp_path):
    corpus = fill(tmp_path / "corpus", ["ai", "human"], 20)
    model = tmp_path / "detector.model"
    arguments = ["train", "--task", "detection", "--corpus", corpus, "--output", model]
    assert "at least 99 human texts, got 20" in run(*arguments, code=1).stderr
    run(*arguments, "--target-fpr", 0.05)
    result = run("detect", question, "--model", model)
    assert "only evidence against a person" in result.stdout
    data = json.loads(run("detect", question, "--model", model, "--json").stdout)
    assert data[0]["verdict"] == "ai"


def test_evaluate(corpus, tmp_path):
    out = tmp_path / "report"
    arguments = ["evaluate", "--corpus", corpus, "--model", "delta", "--folds", 3]
    data = json.loads(run(*arguments, "--output", out, "--json").stdout)
    assert data["model"] == "delta"
    assert {file.name for file in out.iterdir()} == {"report.json", "report.md", "confusion.png"}
    assert "Accuracy" in run(*arguments).stdout


def test_ablation(corpus, tmp_path):
    plot = tmp_path / "ablation.png"
    arguments = ["ablation", "--corpus", corpus, "--model", "delta", "--folds", 2]
    result = run(*arguments, "--plot", plot)
    assert "without lexical" in result.stdout
    assert plot.exists()


def test_misuse_exits_with_2(corpus, question, tmp_path):
    out = tmp_path / "x"
    run("attribute", question, code=2)
    run("evaluate", "--corpus", corpus, "--model", "nope", code=2)
    run(
        "train",
        "--task",
        "verification",
        "--model",
        "svm",
        "--corpus",
        corpus,
        "--output",
        out,
        code=2,
    )
    run("train", "--target-fpr", 0.1, "--corpus", corpus, "--output", out, code=2)


def test_unusable_files_exit_with_1(question, tmp_path):
    assert "not a saved" in run("attribute", question, "--model", question, code=1).stderr
    binary = tmp_path / "latin.txt"
    binary.write_bytes("é".encode("latin-1"))
    assert "not UTF-8" in run("features", binary, code=1).stderr
    assert "neither a folder" in run("evaluate", "--corpus", question, code=1).stderr


def test_debug_keeps_the_traceback(question):
    result = CliRunner().invoke(
        main, ["--debug", "attribute", str(question), "--model", str(question)]
    )
    assert isinstance(result.exception, ValueError)


@pytest.mark.parametrize(
    ("name", "loader"),
    [("a.csv", "load_csv"), ("a.json", "load_json"), ("a.JSONL", "load_json")],
)
def test_the_extension_chooses_the_loader(monkeypatch, name, loader):
    from stylometry.data import loaders

    monkeypatch.setattr(loaders, loader, lambda path: loader, raising=False)
    assert _load_corpus(Path(name)) == loader


def test_sources_are_groups_only_when_shared():
    assert _groups(None) is None
    assert _groups(["a", None, "a"]) is None
    assert _groups(["a", "b"]) is None
    assert _groups(["a", "a", "b"]) == ["a", "a", "b"]


def test_module_entry_point_writes_utf8_when_redirected(tmp_path):
    path = tmp_path / "☃é.txt"
    path.write_text("Snow falls.", encoding="utf-8")
    environment = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    environment["PYTHONPATH"] = str(Path(stylometry.__file__).parents[1])
    command = [sys.executable, "-m", "stylometry"]
    version = subprocess.run([*command, "--version"], env=environment, capture_output=True)
    assert version.stdout.decode().startswith("stylometry, version")
    failed = subprocess.run(
        [*command, "attribute", str(path), "--model", str(path)],
        env=environment,
        capture_output=True,
    )
    assert failed.returncode == 1
    assert "☃é.txt is not a saved" in failed.stderr.decode("utf-8")
