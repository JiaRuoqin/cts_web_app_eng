"""Compatibility entry for the existing PyCharm Flask run configuration.

The original prototype is kept in a separate local research archive.
For normal use, run run_web.py or select CTS Plate Vision in PyCharm.
"""

from run_web import build_app, main

app = build_app()


if __name__ == "__main__":
    main()
