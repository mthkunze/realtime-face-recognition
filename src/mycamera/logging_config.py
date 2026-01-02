"""
Centralized logging configuration for mycamera application.

This module provides a centralized logging setup following Python best practices:
- Module-specific loggers (avoiding root logger)
- Structured JSON logging for file output
- Human-readable console output
- Automatic log rotation
- Configurable log levels per environment
"""

import logging
import logging.config
import sys
from pathlib import Path
from pythonjsonlogger import jsonlogger


def setup_logging(log_level: str = "INFO", log_dir: Path = None) -> None:
    """
    Configure logging for the mycamera application.
    
    Args:
        log_level: Minimum log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Directory for log files (default: src/mycamera/logs)
    
    Features:
        - Dual output: JSON to file, human-readable to console
        - Automatic log rotation (10MB max, 5 backups)
        - Timestamps in ISO format
        - Structured metadata (module, function, line number)
    """
    if log_dir is None:
        log_dir = Path(__file__).parent / "logs"
    
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / "mycamera.log"
    
    LOGGING_CONFIG = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "json": {
                "()": "pythonjsonlogger.jsonlogger.JsonFormatter",
                "format": "%(asctime)s %(name)s %(levelname)s %(funcName)s %(lineno)d %(message)s",
            },
            "console": {
                "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                "datefmt": "%Y-%m-%d %H:%M:%S",
            },
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "level": "INFO",
                "formatter": "console",
                "stream": "ext://sys.stdout",
            },
            "file": {
                "class": "logging.handlers.RotatingFileHandler",
                "level": "DEBUG",
                "formatter": "json",
                "filename": str(log_file),
                "maxBytes": 10485760,  # 10MB
                "backupCount": 5,
                "encoding": "utf-8",
            },
        },
        "root": {
            "level": log_level,
            "handlers": ["console", "file"],
        },
    }
    
    logging.config.dictConfig(LOGGING_CONFIG)
    
    # Log the initialization
    logger = logging.getLogger(__name__)
    logger.info(
        "Logging initialized",
        extra={
            "log_level": log_level,
            "log_file": str(log_file),
            "log_dir": str(log_dir),
        },
    )


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance for a module.
    
    Args:
        name: Module name (typically __name__)
    
    Returns:
        Logger instance configured for the module
    
    Example:
        >>> logger = get_logger(__name__)
        >>> logger.info("Processing started", extra={"count": 10})
    """
    return logging.getLogger(name)
