"""Advanced logging configuration for standard and structured logs."""

from __future__ import annotations

import json
import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from typing import Dict, Optional


class StructuredJsonFormatter(logging.Formatter):
    """Formats log records into a structured JSON string."""

    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": self.formatTime(record),
            "level": record.levelname,
            "module": record.name,
            "message": record.getMessage(),
            "file": record.filename,
            "line": record.lineno,
            "func": record.funcName,
        }
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_data)


def configure_logger(
    level: str = "INFO",
    log_file: Optional[str] = "logs/backtest.log",
    json_log_file: Optional[str] = "logs/backtest.json",
    module_levels: Optional[Dict[str, str]] = None,
) -> None:
    """Configures the root logger with console, standard file, and JSON file handlers.

    Args:
        level: Default log level for the console handler.
        log_file: Path to the rotating text log file. If None, file logging is disabled.
        json_log_file: Path to the rotating JSON log file. If None, JSON logging is disabled.
        module_levels: Dict mapping module names to specific log levels (e.g. {'urllib3': 'WARNING'}).
    """
    root = logging.getLogger()
    
    # Remove existing handlers to avoid duplicate log outputs
    for handler in list(root.handlers):
        root.removeHandler(handler)
        
    root.setLevel(logging.DEBUG)  # Root set to DEBUG; individual handlers will filter

    # 1. Console Handler
    console_lvl = getattr(logging, level.upper(), logging.INFO)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_lvl)
    console_formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler.setFormatter(console_formatter)
    root.addHandler(console_handler)

    # 2. Standard Rotating File Handler
    if log_file:
        log_dir = os.path.dirname(log_file)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=10 * 1024 * 1024,  # 10 MB
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)  # Capture everything down to DEBUG in files
        file_formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | [%(filename)s:%(lineno)d] | %(message)s"
        )
        file_handler.setFormatter(file_formatter)
        root.addHandler(file_handler)

    # 3. Rotating JSON File Handler
    if json_log_file:
        json_dir = os.path.dirname(json_log_file)
        if json_dir:
            os.makedirs(json_dir, exist_ok=True)
            
        json_handler = RotatingFileHandler(
            json_log_file,
            maxBytes=10 * 1024 * 1024,  # 10 MB
            backupCount=5,
            encoding="utf-8",
        )
        json_handler.setLevel(logging.DEBUG)
        json_handler.setFormatter(StructuredJsonFormatter())
        root.addHandler(json_handler)

    # 4. Module-specific log level overrides
    if module_levels:
        for module_name, lvl_name in module_levels.items():
            lvl = getattr(logging, lvl_name.upper(), None)
            if lvl is not None:
                logging.getLogger(module_name).setLevel(lvl)
            else:
                logging.warning("Invalid log level '%s' specified for module '%s'.", lvl_name, module_name)
