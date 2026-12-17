#!/usr/bin/env python3
"""Forward training diagnostics to the user's separate private SeaDino-Core.

Set SEADINO_CORE_REPO when Core is not a sibling of the public checkout.
No training implementation is distributed in this public entry point.
"""
import os
from pathlib import Path
import runpy
import sys


def resolve_core_script(public_root=None):
    public_root = Path(public_root or Path(__file__).resolve().parent.parent)
    core = Path(os.environ.get('SEADINO_CORE_REPO', public_root.parent / 'SeaDino-Core')).expanduser().resolve()
    script = core / 'scripts/diagnose_fp32_pilot.py'
    if not script.is_file() or not (core / 'ssl_train.py').is_file():
        raise ValueError('Training diagnostics require the separate private SeaDino-Core checkout. '
                         'Set SEADINO_CORE_REPO to its directory.')
    if script.resolve() == Path(__file__).resolve():
        raise ValueError('SEADINO_CORE_REPO points back to the public entry point.')
    return script


def main():
    try:
        script = resolve_core_script()
    except ValueError as error:
        raise SystemExit(str(error)) from error
    sys.argv[0] = str(script)
    runpy.run_path(str(script), run_name='__main__')


if __name__ == '__main__':
    main()
