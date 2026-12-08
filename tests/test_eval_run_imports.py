"""eval/run.py is only exercised by live runs; this catches a syntax or import error early."""

import importlib


def test_eval_cli_modules_import():
    for name in ("eval.run", "eval.judge", "eval.judge_check", "eval.labels",
                 "eval.generate", "eval.checks", "eval.quota"):
        importlib.import_module(name)
