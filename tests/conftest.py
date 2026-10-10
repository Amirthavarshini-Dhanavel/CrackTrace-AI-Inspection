import pytest

from tests import make_synthetic


@pytest.fixture(scope="session")
def golden():
    """Golden synthetic cases: golden(name) -> (bgr image, labels, ground-truth dict)."""
    return make_synthetic.build_case
