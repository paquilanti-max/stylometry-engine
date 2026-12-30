"""Rebuild ``features/resources/common_words.txt``.

Usage: ``python data/build_common_words.py``.

Sources: twelve public-domain books by twelve authors, and the training half
of Reuters C50 (CC BY 4.0). The novels of the sample corpus, the test half of
C50 and HC3 are left out on purpose, since results are reported on them.
"""

from collections import Counter
from pathlib import Path

from stylometry.data.datasets import GutenbergBook, load_gutenberg, load_reuters_c50
from stylometry.utils.text_utils import tokenize_words

SIZE = 10_000
TARGET = Path(__file__).parents[1] / "src/stylometry/features/resources/common_words.txt"
BOOKS = [
    GutenbergBook(number, author, title, "", sha256)
    for number, author, title, sha256 in [
        (
            1228,
            "darwin",
            "origin_of_species",
            "362142cb7c6f90850477520cfe2a62fe423ae92ea8eb6d9cd8b30ddb39de60b9",
        ),
        (
            3300,
            "smith",
            "wealth_of_nations",
            "e91d52dca43fd0fd69baf7776b00a5d8e74b69675b6b608ca8a0378aaf3ae58d",
        ),
        (
            1404,
            "hamilton",
            "federalist_papers",
            "0b92fadc9d7afd767eefd27805a20e44417ff26d1fb2f964229f39dcc7b2a65d",
        ),
        (
            1661,
            "doyle",
            "sherlock_holmes",
            "922e2a12ccb43a4c9544c260b2166c6ad2097aeb5957faeee113f173bb857cd0",
        ),
        (
            35,
            "wells",
            "time_machine",
            "2892e919000e17c83e1dac51b30f4675db50536b644d7579fe8a89bb399a9bdc",
        ),
        (
            30155,
            "einstein",
            "relativity",
            "86ed8156239455cbb6ed33e06097707d3ab7c40d46e9aa5ff32d3c3f94ef68fd",
        ),
        (
            20203,
            "franklin",
            "autobiography",
            "c5be0e49f68f0876be480074b9dc0712a8fdbc7faa7def3acc6765afba9bd128",
        ),
        (
            205,
            "thoreau",
            "walden",
            "2d9a76a2e3e8195c69430516ebd33c4d0757a53ad432ff6186b7b794e6fe99f9",
        ),
        (
            64317,
            "fitzgerald",
            "great_gatsby",
            "0ad5813f03f00a7a11e2aa7e617c17260ed9726f6b766d49a1396b2119d4be12",
        ),
        (
            2397,
            "keller",
            "story_of_my_life",
            "b323e81058c4e3b1ec136c6789a1490fc6ca37946ce0e12389f9bc14b829ee9f",
        ),
        (
            5827,
            "russell",
            "problems_of_philosophy",
            "2505ea57849c64abe7962ffe56972174c9160606348e08cb7876d46b2c5b2d96",
        ),
        (
            408,
            "du_bois",
            "souls_of_black_folk",
            "87f8e832484792b761a510b953d67e3835fa46a9f4231a508bfeb914a98559ca",
        ),
    ]
]


def main() -> None:
    """Rank words by the number of sources using them, then by frequency."""
    streams: list[list[str]] = [tokenize_words(text) for text in load_gutenberg(BOOKS).texts]
    news = load_reuters_c50("train")
    names = sorted(set(news.authors))
    # Ten slices of five journalists, so that news weighs about as much as books.
    for first in range(0, len(names), 5):
        group = set(names[first : first + 5])
        texts = [t for t, a in zip(news.texts, news.authors, strict=True) if a in group]
        streams.append([word for text in texts for word in tokenize_words(text)])

    spread: Counter[str] = Counter()
    rate: Counter[str] = Counter()
    lowercase: Counter[str] = Counter()
    total: Counter[str] = Counter()
    for words in streams:
        counts = Counter(word.lower() for word in words)
        spread.update(counts.keys())
        total.update(counts)
        lowercase.update(word for word in words if word.islower())
        for word, count in counts.items():
            rate[word] += count / len(words) / len(streams)

    kept = [
        word
        for word in total
        if word.replace("'", "").replace("-", "").isalpha()
        and not word.endswith("'s")
        and (len(word) > 1 or word in "ai")
        # Mostly capitalised means a name. "I" is the exception.
        and (2 * lowercase[word] >= total[word] or word == "i" or word.startswith("i'"))
    ]
    kept.sort(key=lambda word: (-spread[word], -rate[word], word))
    lines = [
        "# The 10,000 most widespread English words, most widespread first, with their",
        "# frequency per million words. Built by data/build_common_words.py from twelve",
        "# public-domain books and Reuters C50 (CC BY 4.0, Zhi Liu, UCI repository).",
        *(f"{word}\t{rate[word] * 1e6:.2f}" for word in kept[:SIZE]),
    ]
    TARGET.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
