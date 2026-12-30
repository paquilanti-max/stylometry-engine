"""Feature extraction: from raw text to a named numeric vector."""

from stylometry.features.base import FeatureExtractor
from stylometry.features.lexical import LexicalExtractor
from stylometry.features.pipeline import FeaturePipeline

__all__ = ["FeatureExtractor", "FeaturePipeline", "LexicalExtractor"]
