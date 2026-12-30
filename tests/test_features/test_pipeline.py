import numpy as np
import pytest
from sklearn.base import clone

from stylometry.features import FeatureExtractor, FeaturePipeline, LexicalExtractor


class Constant(FeatureExtractor):
    name = "constant"

    def __init__(self, value: float = 1.0) -> None:
        self.value = value

    def extract_document(self, document):
        return {"value": self.value}


def test_matrix_names_and_groups(sample_text):
    pipeline = FeaturePipeline([LexicalExtractor(), Constant()]).fit([sample_text])
    matrix = pipeline.transform([sample_text, ""])
    names = pipeline.get_feature_names_out()
    assert matrix.shape == (2, len(names))
    assert names[-1] == "constant__value"
    assert pipeline.feature_groups()["constant"] == [len(names) - 1]


def test_clone_and_refit(sample_text):
    pipeline = FeaturePipeline([LexicalExtractor()])
    np.testing.assert_array_equal(
        clone(pipeline).fit_transform([sample_text]), pipeline.fit_transform([sample_text])
    )


@pytest.mark.parametrize("extractors", [[], [Constant(), Constant()]])
def test_invalid_extractors(extractors):
    with pytest.raises(ValueError, match="extractor"):
        FeaturePipeline(extractors).fit(["text"])


def test_rejects_non_finite_values():
    pipeline = FeaturePipeline([Constant(float("nan"))]).fit(["text"])
    with pytest.raises(ValueError, match="constant__value"):
        pipeline.transform(["text"])


def test_rejects_a_bare_string():
    pipeline = FeaturePipeline([Constant()]).fit(["text"])
    with pytest.raises(ValueError, match="single string"):
        pipeline.transform("text")
