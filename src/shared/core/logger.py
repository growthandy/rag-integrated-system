import logging
import os

from dotenv import load_dotenv

load_dotenv()

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d) - %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

logging.basicConfig(
    level=logging.DEBUG if os.getenv("LOGGING_MODE", "info").lower() == "debug" else logging.INFO,
    format=LOG_FORMAT,
    datefmt=DATE_FORMAT,
    force=True,
)


def get_logger(name: str | None = None) -> logging.Logger:
    return logging.getLogger(name or os.getenv("LOGGER_NAME", "rag-api"))
