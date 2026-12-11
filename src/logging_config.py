import logging
from src.config import LOG_LEVEL

def setup_logger(name: str):
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging,LOG_LEVEL,logging.INFO))

    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s - %(message)s"
        )

        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger
