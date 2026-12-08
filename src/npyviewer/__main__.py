from .app import main

if __name__ == "__main__":  # not in helper processes (they import this module again on Windows)
    raise SystemExit(main())
