"""One package handler; no root propagation or suppression of repeated messages."""
import logging
import sys


def get_logger():
    logger = logging.getLogger("molbench")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    owned = [h for h in logger.handlers if getattr(h, "_molbench_handler", False)]
    for duplicate in owned[1:]:
        logger.removeHandler(duplicate)
        duplicate.close()
    if not owned:
        handler = logging.StreamHandler(sys.stdout)
        handler._molbench_handler = True
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    return logger
