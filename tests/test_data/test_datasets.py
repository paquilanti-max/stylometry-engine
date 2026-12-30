import hashlib
import json
import zipfile
from urllib.error import HTTPError

import pytest

from stylometry.data import datasets
from stylometry.data.datasets import (
    ChecksumError,
    GutenbergBook,
    download,
    load_gutenberg,
    load_hc3,
    load_reuters_c50,
    safe_extract,
)
from stylometry.data.splitter import group_split


@pytest.fixture
def offline(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("unexpected network access")

    monkeypatch.setattr(datasets.urllib.request, "urlopen", refuse)


@pytest.fixture
def serve(monkeypatch, tmp_path):
    """Make every download return the given bytes; record the requests."""
    requests = []

    def install(content):
        served = tmp_path / "served"
        served.write_bytes(content)

        def urlopen(request, timeout):
            requests.append((request, timeout))
            return served.open("rb")

        monkeypatch.setattr(datasets.urllib.request, "urlopen", urlopen)
        return requests

    return install


def sha(content):
    return hashlib.sha256(content).hexdigest()


def test_download_then_cache(serve, tmp_path):
    requests = serve(b"data")
    target = tmp_path / "deep" / "file"
    for _ in range(2):
        assert download("https://x.test/f", target, sha(b"data")).read_bytes() == b"data"
    assert len(requests) == 1
    request, timeout = requests[0]
    assert timeout > 0
    assert request.get_header("User-agent") == datasets.USER_AGENT
    assert "@" not in datasets.USER_AGENT


def test_connection_resets_are_retried_but_refusals_are_not(monkeypatch, tmp_path):
    waits, errors = [], []

    def urlopen(request, timeout):
        raise errors.pop(0)

    monkeypatch.setattr(datasets.time, "sleep", waits.append)
    monkeypatch.setattr(datasets.urllib.request, "urlopen", urlopen)
    errors[:] = [ConnectionResetError()] * datasets.ATTEMPTS
    with pytest.raises(ConnectionResetError):
        download("https://x.test/f", tmp_path / "f", None)
    assert waits == [1.0, 2.0, 4.0, 4.0, 4.0]
    errors[:] = [HTTPError("https://x.test/f", 404, "missing", None, None)] * 2
    with pytest.raises(HTTPError):
        download("https://x.test/f", tmp_path / "f", None)
    assert len(errors) == 1


def test_bad_download_leaves_nothing_behind(serve, tmp_path):
    serve(b"tampered")
    target = tmp_path / "cache" / "file"
    with pytest.raises(ChecksumError):
        download("https://x.test/f", target, sha(b"data"))
    assert list(target.parent.iterdir()) == []


@pytest.mark.usefixtures("offline")
def test_corrupt_cache_is_detected(tmp_path):
    (tmp_path / "file").write_bytes(b"corrupt")
    with pytest.raises(ChecksumError, match="cached"):
        download("https://x.test/f", tmp_path / "file", sha(b"data"))


@pytest.mark.usefixtures("offline")
def test_only_https(tmp_path):
    with pytest.raises(ValueError, match="https"):
        download("http://x.test/f", tmp_path / "f", None)


@pytest.mark.parametrize("name", ["../evil", "a/../../evil", "/evil", "C:/evil", "..\\evil"])
def test_unsafe_archives_are_refused(tmp_path, name):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("fine.txt", "x")
        bundle.writestr(name, "x")
    with pytest.raises(ValueError, match="unsafe path"):
        safe_extract(archive, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_gutenberg_cleaning(serve, tmp_path):
    raw = (
        "Header\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\nPreface by a critic.\n\n"
        "It _began_ so\nand [Illustration: a [nested] note]ended--“so.”\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK X ***\nlicence"
    ).encode()
    serve(raw)
    book = GutenbergBook(1, "someone", "x", "It _began_", sha(raw))
    corpus = load_gutenberg([book], tmp_path / "data")
    assert corpus.texts == ['It began so and ended—"so."']
    assert corpus.sources == ["someone/x"]

    changed = GutenbergBook(2, "someone", "y", "It _began_", "0" * 64)
    with pytest.raises(ChecksumError):
        load_gutenberg([changed], tmp_path / "data")
    assert len(load_gutenberg([changed], tmp_path / "data", allow_changed=True)) == 1


def test_hc3_groups_answers_by_question(serve, tmp_path, monkeypatch):
    record = {"question": "q", "human_answers": ["a", " "], "chatgpt_answers": ["b"]}
    raw = (json.dumps(record) + "\n").encode() * 2
    serve(raw)
    monkeypatch.setattr(datasets, "HC3_SHA256", {"finance": sha(raw)})
    corpus = load_hc3(["finance"], tmp_path)
    assert corpus.authors == ["human", "chatgpt"] * 2
    assert corpus.sources == ["finance/0", "finance/0", "finance/1", "finance/1"]


@pytest.mark.usefixtures("offline")
def test_arguments_are_checked(tmp_path):
    with pytest.raises(ValueError, match="subsets"):
        load_hc3(["nope"], tmp_path)
    with pytest.raises(ValueError, match="split"):
        load_reuters_c50("dev", tmp_path)


@pytest.mark.network
def test_real_reuters_c50(tmp_path):
    train, test = (load_reuters_c50(split, tmp_path) for split in ("train", "test"))
    assert len(train.author_counts()) == 50
    assert set(train.author_counts().values()) == {50}
    assert train.author_counts() == test.author_counts()
    assert not set(train.sources) & set(test.sources)


@pytest.mark.network
def test_real_gutenberg(tmp_path):
    corpus = load_gutenberg(data_dir=tmp_path)
    assert corpus.author_counts() == {"austen": 3, "dickens": 3, "twain": 3}
    for text in corpus.texts:
        assert len(text) > 300_000
        assert "gutenberg" not in text.lower()
        assert not set("_“”‘’") & set(text)
        assert "--" not in text


@pytest.mark.network
def test_real_hc3(tmp_path):
    corpus = load_hc3(["medicine", "wiki_csai"], tmp_path)
    assert set(corpus.author_counts()) == {"human", "chatgpt"}
    train, test = group_split(corpus)
    assert not set(train.sources) & set(test.sources)
