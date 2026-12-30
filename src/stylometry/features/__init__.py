"""Feature extraction: from raw text to a named numeric vector."""

from stylometry.features.ai_markers import AiMarkerExtractor
from stylometry.features.base import FeatureExtractor
from stylometry.features.lexical import LexicalExtractor
from stylometry.features.ngrams import (
    CharNgramExtractor,
    FunctionWordExtractor,
    MostFrequentWordExtractor,
)
from stylometry.features.pipeline import FeaturePipeline
from stylometry.features.pos_patterns import PosPatternExtractor
from stylometry.features.punctuation import PunctuationExtractor
from stylometry.features.readability import ReadabilityExtractor
from stylometry.features.structural import StructuralExtractor
from stylometry.features.syntactic import SyntacticExtractor
from stylometry.features.vocabulary import VocabularyExtractor

__all__ = [
    "AiMarkerExtractor",
    "CharNgramExtractor",
    "FeatureExtractor",
    "FeaturePipeline",
    "FunctionWordExtractor",
    "LexicalExtractor",
    "MostFrequentWordExtractor",
    "PosPatternExtractor",
    "PunctuationExtractor",
    "ReadabilityExtractor",
    "StructuralExtractor",
    "SyntacticExtractor",
    "VocabularyExtractor",
    "default_extractors",
]


def default_extractors(with_pos: bool = False) -> list[FeatureExtractor]:
    """Return new instances of the recommended extractors.

    The result depends on the arguments only, never on what is installed.
    :class:`MostFrequentWordExtractor` is left out: it follows the topic, and
    overlaps with the function words.

    Args:
        with_pos: Add part-of-speech patterns, which need the ``pos`` extra.
    """
    extractors: list[FeatureExtractor] = [
        LexicalExtractor(),
        SyntacticExtractor(),
        StructuralExtractor(),
        VocabularyExtractor(),
        PunctuationExtractor(),
        ReadabilityExtractor(),
        FunctionWordExtractor(),
        CharNgramExtractor(),
        AiMarkerExtractor(),
    ]
    if with_pos:
        extractors.append(PosPatternExtractor())
    return extractors
