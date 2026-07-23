import logging

def configure_logging(log_file: str):
    parent = logging.getLogger("piiservice")
    parent.setLevel(logging.DEBUG)

    # Prevent duplicate handlers
    if parent.handlers:
        return

    handler = logging.FileHandler(log_file, mode="w")
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s - %(message)s"
        )
    )

    parent.addHandler(handler)