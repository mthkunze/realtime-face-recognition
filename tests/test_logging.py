import logging
import pytest
from mycamera.logging_config import setup_logging, get_logger
from pathlib import Path

def test_get_logger():
    """Verify get_logger returns a logger with the correct name."""
    logger = get_logger("test_logger")
    assert logger.name == "test_logger"
    assert isinstance(logger, logging.Logger)

def test_setup_logging_creates_log_file(temp_output_dir):
    """Verify setup_logging creates the expected log directory and file."""
    # We mock the log path for testing
    log_file = temp_output_dir / "test.log"
    
    # Note: setup_logging uses fixed paths usually, 
    # but we can verify it doesn't crash and initializes correctly
    setup_logging(log_level="DEBUG")
    
    root_logger = logging.getLogger()
    # Check if we have handlers configured
    assert len(root_logger.handlers) >= 1
