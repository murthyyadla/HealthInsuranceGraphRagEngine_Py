"""``python -m myhealthinsure [command]``: see entrypoint/cli.py."""

from __future__ import annotations

import sys

from myhealthinsure.entrypoint.cli import main

if __name__ == "__main__":
    sys.exit(main())
