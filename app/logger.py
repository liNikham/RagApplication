import logging
import sys
import structlog

def setup_logging(debug: bool = True) -> None:
    """
    Configures structlog to provide human-readable console logging in development
    and structured JSON logging in production.
    """
    # Define common log processors
    shared_processors = [
        # Merges context variables (thread/async-safe context data)
        structlog.contextvars.merge_contextvars,
        # Adds the log level (e.g. "info", "warning") to the event dict
        structlog.processors.add_log_level,
        # Renders exception stack traces nicely if a log includes exc_info
        structlog.processors.StackInfoRenderer(),
        structlog.dev.set_exc_info,
        # Adds timestamp to the log event
        structlog.processors.TimeStamper(fmt="%Y-%m-%d %H:%M:%S", utc=False),
    ]

    if debug:
        # Development: pretty-print logs to console with colors
        processors = shared_processors + [structlog.dev.ConsoleRenderer()]
    else:
        # Production: output raw JSON lines for log aggregators (ELK, Datadog)
        processors = shared_processors + [
            structlog.processors.dict_tracebacks,
            structlog.processors.JSONRenderer(),
        ]

    structlog.configure(
        processors=processors,
        # Restricts logging to INFO level and above
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Configure the standard library logging to pipe through structlog
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=logging.INFO,
    )
