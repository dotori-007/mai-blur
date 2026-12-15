import sys

from .cli import main

if __name__ == "__main__":
    # redirected output defaults to the ANSI code page, which lacks many Japanese titles
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            if stream.isatty():
                stream.reconfigure(errors="replace")
            else:
                stream.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
