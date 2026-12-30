"""Ready-to-use tasks on raw texts."""

from stylometry.tasks.ai_detection import AIDetector, Detection
from stylometry.tasks.attribution import Attribution, AuthorAttributor, Candidate, Evidence
from stylometry.tasks.verification import (
    AuthorVerifier,
    Verification,
    VerificationCalibration,
)

__all__ = [
    "AIDetector",
    "Attribution",
    "AuthorAttributor",
    "AuthorVerifier",
    "Candidate",
    "Detection",
    "Evidence",
    "Verification",
    "VerificationCalibration",
]
