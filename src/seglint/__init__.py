"""seglint: an image-independent health check for segmentation masks.

Python API (the same checks and defaults as the command line)::

    import seglint

    result = seglint.check("data/", budget=30)
    print(result.summary["by_check"])
    result.write_report("report.html")

    seglint.calibrate("data/").write_toml("seglint.toml")
"""

__version__ = "0.0.1"

from seglint.api import Calibration, Result, SeglintError, calibrate, check  # noqa: E402
from seglint.models import Issue as Finding  # noqa: E402
from seglint.models import Severity  # noqa: E402

__all__ = [
    "Calibration",
    "Finding",
    "Result",
    "SeglintError",
    "Severity",
    "__version__",
    "calibrate",
    "check",
]
