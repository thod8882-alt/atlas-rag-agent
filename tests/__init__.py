"""Atlas test suite."""
import os

# Tests must not depend on optional models installed on this machine. The
# cross-encoder tests switch it on explicitly with a mocked model.
os.environ.setdefault("ATLAS_CROSS_ENCODER", "false")
