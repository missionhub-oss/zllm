# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.axnpu_profile.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
