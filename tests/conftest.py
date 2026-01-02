import pytest
import numpy as np
from unittest.mock import MagicMock
from pathlib import Path

@pytest.fixture
def mock_encodings():
    """Provides mock face encodings data structure."""
    return {
        "names": ["Person1", "Person1", "Person2"],
        "encodings": [
            np.zeros(128),
            np.zeros(128) + 0.1,
            np.ones(128)
        ]
    }

@pytest.fixture
def temp_output_dir(tmp_path):
    """Provides a temporary directory for output files."""
    d = tmp_path / "output"
    d.mkdir()
    return d

@pytest.fixture
def mock_logger():
    """Provides a mock logger."""
    return MagicMock()
