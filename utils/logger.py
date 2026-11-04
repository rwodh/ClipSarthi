import logging
import sys


def get_logger(name: str) -> logging.Logger:
    """
    Returns a named logger. Safe to call multiple times —
    handlers are only attached once so you never get duplicate log lines.
    """
    logger = logging.getLogger(name)

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s  [%(levelname)s]  %(name)s: %(message)s",
            datefmt="%H:%M:%S"
        ))
        logger.addHandler(handler)

    logger.setLevel(logging.INFO)
    return logger