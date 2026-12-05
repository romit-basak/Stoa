"""Settings for the whole suite."""

import os
import tempfile
from pathlib import Path

# Sites built from drawn boxes (data/sites) would join the configs every test reads, so the
# suite points the overlay at an empty folder. Tests of the overlay set their own.
os.environ["STOA_SITE_DIR"] = str(Path(tempfile.gettempdir()) / "stoa-tests-no-sites")
