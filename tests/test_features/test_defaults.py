from pathlib import Path

import numpy as np
import pytest

from stylometry.data.loaders import load_directory
from stylometry.features import FeaturePipeline, PosPatternExtractor, default_extractors

SAMPLE = Path(__file__).parents[2] / "data" / "sample" / "three_authors"


@pytest.fixture(scope="module")
def sample():
    return load_directory(SAMPLE)


def test_defaults_are_new_and_do_not_need_spacy():
    names = [extractor.name for extractor in default_extractors()]
    assert len(set(names)) == len(names)
    assert "pos" not in names
    assert default_extractors()[0] is not default_extractors()[0]
    assert isinstance(default_extractors(with_pos=True)[-1], PosPatternExtractor)


def test_sample_corpus(sample):
    assert sample.author_counts() == {"austen": 10, "dickens": 10, "twain": 10}
    assert len(set(sample.sources)) == 9
    assert all(450 <= len(text.split()) <= 600 for text in sample.texts)


def test_default_pipeline_is_finite_on_the_sample(sample):
    pipeline = FeaturePipeline(default_extractors())
    matrix = pipeline.fit_transform(sample.texts)
    assert np.isfinite(matrix).all()
    assert (matrix.std(axis=0) > 0).mean() > 0.9


@pytest.mark.parametrize(
    "text", ["", "   \n\n ", "?!", "…", "42", "🙂", "日本語", "a" * 5000, "\x00"]
)
def test_odd_texts_never_fail(sample, text):
    pipeline = FeaturePipeline(default_extractors()).fit(sample.texts[:2])
    assert np.isfinite(pipeline.transform([text])).all()
