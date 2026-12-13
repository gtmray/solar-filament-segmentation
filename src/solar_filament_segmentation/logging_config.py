"""Central Loguru configuration for CLI commands, scripts, and notebooks."""

import os
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from loguru import logger
from tqdm import tqdm

CONSOLE_FORMAT = "<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>"
FILE_FORMAT = "{time:YYYY-MM-DD HH:mm:ss.SSS Z} | {level: <8} | {process.id}:{thread.id} | {name}:{function}:{line} | {message}"


def _console_sink(message):
    """Write above progress bars instead of corrupting their output."""
    tqdm.write(str(message), file=sys.stderr, end="")


def configure_logging(log_dir="logs", console_level="INFO") -> Path:
    """Configure application sinks, replacing previous sinks on repeated calls.

    Call once in the parent entrypoint, never in DataLoader workers or at
    module import. Files include DEBUG records and rotate at 20 MB. Exception
    tracebacks omit local variable values (which may contain credentials).

    Parameters
    ----------
    log_dir : str or pathlib.Path, optional
        Directory for rotating DEBUG log files.
    console_level : str, optional
        Minimum Loguru level displayed above progress bars.

    Returns
    -------
    pathlib.Path
        Log file for this process and session.
    """
    logger.level(console_level)
    directory = Path(log_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (
        f"solar_fusion_{datetime.now():%Y%m%d_%H%M%S_%f}_{os.getpid()}.log"
    )
    logger.remove()
    logger.add(
        _console_sink,
        level=console_level,
        format=CONSOLE_FORMAT,
        colorize=sys.stderr.isatty(),
        diagnose=False,
        backtrace=False,
    )
    logger.add(
        path,
        level="DEBUG",
        format=FILE_FORMAT,
        rotation="20 MB",
        encoding="utf-8",
        enqueue=True,
        diagnose=False,
        backtrace=False,
    )
    logger.info("Log file: {}", path.resolve())
    return path


@contextmanager
def logging_session(name, log_dir="logs", console_level="INFO"):
    """Log command boundaries and failures, preserving nonzero exit status.

    Parameters
    ----------
    name : str
        Command or workflow name recorded at session boundaries.
    log_dir : str or pathlib.Path, optional
        Directory containing rotating log files.
    console_level : str, optional
        Minimum console log level.

    Yields
    ------
    pathlib.Path
        Active session log file. All sinks are drained and removed on exit.
    """
    path = configure_logging(log_dir, console_level)
    logger.info("Starting {}", name)
    try:
        yield path
    except (KeyboardInterrupt, SystemExit):
        logger.warning("{} interrupted or exited early", name)
        raise
    except Exception:
        logger.exception("{} failed", name)
        raise
    else:
        logger.info("Completed {}", name)
    finally:
        logger.complete()
        logger.remove()
