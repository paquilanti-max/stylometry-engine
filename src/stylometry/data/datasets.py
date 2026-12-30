"""Public datasets: explicit download, checksum, local cache.

Nothing is fetched at import time, and nothing is redistributed with the
package. Licences and citations are in ``docs/datasets.md``.
"""

import hashlib
import json
import re
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import MappingProxyType
from typing import Literal

from stylometry.data.loaders import Corpus
from stylometry.data.preprocessor import Preprocessor, strip_gutenberg_boilerplate

DEFAULT_DATA_DIR = Path("data/external")
USER_AGENT = "stylometry-engine (open-source dataset downloader)"
TIMEOUT_SECONDS = 60.0
ATTEMPTS = 6

REUTERS_C50_URL = "https://archive.ics.uci.edu/static/public/217/reuter+50+50.zip"
REUTERS_C50_SHA256 = "d1de4af0f439c9ffd097dc30ea15fb22cb015e1cbfde986bb5da0622904dbd0d"

HC3_REVISION = "4d0ff18143b5a7e1b1e79beb540c04549d1e59d3"
HC3_URL = "https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/{revision}/{subset}.jsonl"
HC3_SHA256: Mapping[str, str] = MappingProxyType(
    {
        "finance": "72e3a439714c4693e115f8ad0b917988688abc07acba8de812198cb13cd5d72e",
        "medicine": "7141b0f5b3477543e95e24a2b268f46c375b08703a390e9a04ff69f5193caa28",
        "open_qa": "4d968e1e1473cbdf5978024872768f0c6f27dacf681f35166dc191733dccd664",
        "reddit_eli5": "448cebaf7fdf27560daf6cc87cc1464be4988cf8110c0ec40c40b21c2c0193db",
        "wiki_csai": "4f78105c72e7edd3b619b3b44abac1e6f8bdb42211f22e43191d4dae889e1968",
    }
)

# www.gutenberg.org forbids automated access; this host is on its list of
# public mirrors and is run by the Project Gutenberg foundation.
GUTENBERG_URL = "https://gutenberg.pglaf.org/cache/epub/{number}/pg{number}.txt"


_DASHES = re.compile(r"-{2,}")


class ChecksumError(RuntimeError):
    """A downloaded file is not the one this version of the package expects."""


@dataclass(frozen=True)
class GutenbergBook:
    """One Project Gutenberg text.

    Attributes:
        number: Project Gutenberg ebook number.
        author: Author label.
        title: Short title, used as the source identifier.
        opening: First words of the work itself. Everything before them is
            dropped: title page, contents, or a preface by someone else.
        sha256: Checksum of the file when it was catalogued.
    """

    number: int
    author: str
    title: str
    opening: str
    sha256: str


GUTENBERG_BOOKS: tuple[GutenbergBook, ...] = (
    GutenbergBook(
        1342,
        "austen",
        "pride_and_prejudice",
        "It is a truth universally acknowledged",
        "db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883",
    ),
    GutenbergBook(
        158,
        "austen",
        "emma",
        "Emma Woodhouse, handsome, clever",
        "532b122b4e6a76cc556d6fdcd729b5892f5c4ce4a1b7060b9f832adfad8680dc",
    ),
    GutenbergBook(
        161,
        "austen",
        "sense_and_sensibility",
        "The family of Dashwood",
        "7bcd77c45cb32fb8d9f89402561270cc6a911c0a4e20667176d5be779fc3974a",
    ),
    GutenbergBook(
        98,
        "dickens",
        "a_tale_of_two_cities",
        "It was the best of times",
        "d54c2b80d40a40b982cd88852c6180bb944d95acdb028af3d0e01a1750681784",
    ),
    GutenbergBook(
        1400,
        "dickens",
        "great_expectations",
        "My father’s family name being Pirrip",
        "9a637118af8e953e9764ec603d9b0a032883384d465acac2e27966a80cf1c6f8",
    ),
    GutenbergBook(
        730,
        "dickens",
        "oliver_twist",
        "Among other public buildings",
        "6c37f41a8a253e95eba0f990f61cf60ac2e6d625c306c13027672d67885a6b6a",
    ),
    GutenbergBook(
        76,
        "twain",
        "huckleberry_finn",
        "You don’t know about me without",
        "d617a37aa7ae1e1a93dcde2634db2bccb86824e31e29a55230bdbf77d6872d59",
    ),
    GutenbergBook(
        74,
        "twain",
        "tom_sawyer",
        "“TOM!”",
        "74d77384b123a6360db9ab58463cff8b38df8525fbdc6000c81ee388e1f3cf10",
    ),
    GutenbergBook(
        86,
        "twain",
        "a_connecticut_yankee",
        "“Camelot--Camelot,” said I",
        "6ce0781165b70257a4530f46856057ec689b0ec0980946fede2cd25ec5dca917",
    ),
)


def download(url: str, target: Path, sha256: str | None, timeout: float = TIMEOUT_SECONDS) -> Path:
    """Fetch ``url`` into ``target`` unless a valid copy is already there.

    Args:
        url: An ``https`` address.
        target: Destination file; parent folders are created.
        sha256: Expected checksum, also verified on a cached copy. ``None``
            accepts whatever the server sends.
        timeout: Seconds without a response before giving up.

    Raises:
        ChecksumError: The content is not the expected one. A bad download is
            deleted; a bad cached file is left for you to inspect.
    """
    if not url.startswith("https://"):
        raise ValueError(f"refusing a non-https address: {url}")
    if target.exists():
        _verify(target, sha256, "cached file")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    try:
        _fetch(url, partial, timeout)
        _verify(partial, sha256, url)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def safe_extract(archive: Path, destination: Path) -> None:
    """Unzip ``archive``, refusing any member that would land elsewhere.

    ``zipfile`` already neutralises such names by rewriting them; an archive
    that contains one is not the archive we want, so this raises instead.
    """
    with zipfile.ZipFile(archive) as bundle:
        for name in bundle.namelist():
            windows, posix = PureWindowsPath(name), PurePosixPath(name)
            if windows.drive or windows.root or posix.is_absolute() or ".." in windows.parts:
                raise ValueError(f"unsafe path in {archive}: {name!r}")
        bundle.extractall(destination)


def load_reuters_c50(
    split: Literal["train", "test"], data_dir: str | Path = DEFAULT_DATA_DIR
) -> Corpus:
    """Load one half of Reuters C50: 50 authors, 50 newswire stories each.

    The split is the official one. Each story is its own source.
    """
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    root = Path(data_dir) / "reuters_c50"
    archive = download(REUTERS_C50_URL, root / "c50.zip", REUTERS_C50_SHA256)
    folder = root / "extracted"
    if not folder.exists():
        # Extract aside, then rename: an interrupted run must not leave a
        # folder that looks complete.
        temporary = root / "extracting"
        safe_extract(archive, temporary)
        temporary.replace(folder)
    texts, authors, sources = [], [], []
    for file in sorted((folder / f"C50{split}").glob("*/*.txt")):
        texts.append(file.read_text(encoding="utf-8"))
        authors.append(file.parent.name)
        sources.append(f"{split}/{file.parent.name}/{file.stem}")
    if len(texts) != 2500:
        raise RuntimeError(f"expected 2500 {split} texts in {folder}, found {len(texts)}")
    return Corpus(texts, authors, sources)


def load_gutenberg(
    books: Sequence[GutenbergBook] = GUTENBERG_BOOKS,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    allow_changed: bool = False,
) -> Corpus:
    """Load whole novels, one text per book, without the boilerplate.

    Volunteers transcribed each book with their own conventions (``--`` or
    an em dash, curly or straight quotes, ``_italics_``, ``[Illustration]``
    notes). Left in place, these identify the transcriber and pass for style,
    so all books are brought to one convention: em dashes, straight quotes,
    unwrapped lines, no markup. Chapter headings remain.

    Args:
        books: Which books to load.
        data_dir: Cache folder.
        allow_changed: Project Gutenberg corrects its files from time to
            time, which changes their checksum. ``True`` accepts the current
            version, at the price of results that may differ slightly.
    """
    clean = Preprocessor(normalize_quotes=True, unwrap_lines=True)
    texts = []
    for book in books:
        file = download(
            GUTENBERG_URL.format(number=book.number),
            Path(data_dir) / "gutenberg" / f"pg{book.number}.txt",
            None if allow_changed else book.sha256,
        )
        body = strip_gutenberg_boilerplate(file.read_text(encoding="utf-8-sig"))
        start = body.find(book.opening)
        if start < 0:
            raise ValueError(f"opening words of {book.title} not found in {file}")
        body = _strip_illustrations(body[start:]).replace("_", "")
        texts.append(clean(_DASHES.sub("—", body)))
    return Corpus(
        texts,
        [book.author for book in books],
        [f"{book.author}/{book.title}" for book in books],
    )


def load_hc3(
    subsets: Collection[str] = ("finance", "medicine", "open_qa", "wiki_csai"),
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> Corpus:
    """Load HC3 (English): the same questions answered by people and ChatGPT.

    Authors are ``human`` and ``chatgpt``; the source is the question, so
    that :func:`~stylometry.data.splitter.group_split` keeps all the answers
    to a question on one side. Blank answers are skipped. The largest subset,
    ``reddit_eli5`` (55 MB), must be asked for.
    """
    unknown = sorted(set(subsets) - set(HC3_SHA256))
    if unknown or not subsets:
        raise ValueError(f"subsets must be among {sorted(HC3_SHA256)}, got {sorted(subsets)}")
    texts, authors, sources = [], [], []
    for subset in sorted(set(subsets)):
        file = download(
            HC3_URL.format(revision=HC3_REVISION, subset=subset),
            Path(data_dir) / "hc3" / f"{subset}.jsonl",
            HC3_SHA256[subset],
        )
        with file.open(encoding="utf-8", newline="\n") as lines:
            for number, line in enumerate(lines):
                record = json.loads(line)
                for author in ("human", "chatgpt"):
                    for answer in record[f"{author}_answers"]:
                        if answer and answer.strip():
                            texts.append(answer)
                            authors.append(author)
                            sources.append(f"{subset}/{number}")
    return Corpus(texts, authors, sources)


def _fetch(url: str, target: Path, timeout: float) -> None:
    """Download with a few retries: hosts do reset connections now and then."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with (
                urllib.request.urlopen(request, timeout=timeout) as reply,
                target.open("wb") as out,
            ):
                shutil.copyfileobj(reply, out)
            return
        except (OSError, HTTPException) as error:
            # A 4xx answer is a decision of the server, not an accident.
            refused = isinstance(error, urllib.error.HTTPError) and error.code < 500
            if refused or attempt == ATTEMPTS:
                raise
            time.sleep(min(2.0 ** (attempt - 1), 4.0))


def _verify(file: Path, expected: str | None, origin: str) -> None:
    if expected is None:
        return
    with file.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ChecksumError(f"{origin}: sha256 is {actual}, expected {expected} ({file})")


def _strip_illustrations(text: str) -> str:
    """Remove ``[Illustration: ...]`` notes, whose captions may nest brackets."""
    marker = "[Illustration"
    kept: list[str] = []
    position = 0
    while (start := text.find(marker, position)) >= 0:
        kept.append(text[position:start])
        depth, end = 0, start
        while end < len(text):
            depth += {"[": 1, "]": -1}.get(text[end], 0)
            end += 1
            if depth == 0:
                break
        else:
            raise ValueError("unclosed [Illustration note")
        position = end
    return "".join([*kept, text[position:]])
