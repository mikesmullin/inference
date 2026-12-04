#!/usr/bin/env python3
"""Adapter so inference.mjs can launch SGLang (Qwen4-35B-A3B NVFP4 + DFlash2).

inference.mjs builds non-llama backends as

    <server_bin> <artifact> --model-id <alias> [args...]

`server_bin` is .venv/bin/sglang-serve, a symlink to the sglang PR venv python
(so the process shows up as `sglang-serve` for pgrep/kill instead of a bare
`python`; the symlink must live inside .venv/bin next to pyvenv.cfg, or the
venv's site-packages won't be found), and this file is the `artifact`. It reconciles the two:

  * drops --model-id and maps it to --served-model-name, so GET /v1/models
    reports `default` like every other profile on the :1234 slot;
  * calls sglang's own CLI (`sglang serve`) in-process, so the tracked
    process is the server itself. Remaining args pass through unchanged.

Note that `sglang serve <model>` with a single positional argument triggers
the interactive Cookbook guide, so the profile always passes --model-path.

The launch lives under `if __name__ == "__main__"`: sglang spawns scheduler /
tokenizer / detokenizer subprocesses via multiprocessing *spawn*, which
re-executes this file (as `__mp_main__`) in each child with the parent's
already-rewritten sys.argv. Without the guard every child would launch a
nested server (and rename itself `sglang-serve`, polluting pgrep) instead of
initializing its subprocess role — rank 0 then dies during startup.
"""
import ctypes
import sys


def _set_process_name(name: str):
    """Set the 15-char process name. Must run before heavy libs import.

    PR_SET_NAME passes the name as a char* (argval); ctypes defaults args to
    c_int, so the name buffer must be declared c_void_p explicitly or the call
    is silent-garbage. (PR_SET_NAME = 15.)
    """
    try:
        libc = ctypes.CDLL(None)
        libc.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        libc.prctl(15, name.encode("utf8")[:15], 0, 0, 0)
    except Exception:
        pass


def _launch():
    _set_process_name("sglang-serve")

    argv = sys.argv[1:]
    alias, out = None, []
    i = 0
    while i < len(argv):
        if argv[i] == "--model-id" and i + 1 < len(argv):
            alias = argv[i + 1]
            i += 2
            continue
        out.append(argv[i])
        i += 1

    if alias and "--served-model-name" not in out:
        out = ["--served-model-name", alias, *out]

    print(f"sglang-serve: serving id {alias!r}; argv: {out}", flush=True)

    sys.argv = ["sglang-serve", "serve", *out]

    from sglang.cli.main import main  # noqa: E402  (import after sys.argv is set)

    raise SystemExit(main())


if __name__ == "__main__":
    _launch()
