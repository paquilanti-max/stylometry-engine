import pytest


@pytest.fixture
def sample_text() -> str:
    return (
        "Dr. Smith didn't wait. He ran, quickly, to the old station!\n\n"
        "Was the 7.30 train late? Nobody knew; nobody asked."
    )
