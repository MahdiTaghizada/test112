"""Minimal runner so the tests work without pytest:  python -m tests.run_tests"""
import importlib
import sys
import time
import traceback
import unittest

MODULES = ["test_models", "test_bonuses", "test_trees_extra", "test_predict", "test_app_smoke", "test_results"]


def main() -> int:
    failed = skipped = passed = 0
    for modname in MODULES:
        mod = importlib.import_module(f"{__package__}.{modname}")
        for name in sorted(n for n in dir(mod) if n.startswith("test_")):
            t = time.time()
            try:
                getattr(mod, name)()
                passed += 1
                print(f"PASS  {modname}.{name}  ({time.time() - t:.1f}s)", flush=True)
            except unittest.SkipTest as e:
                skipped += 1
                print(f"SKIP  {modname}.{name}  ({e})", flush=True)
            except Exception:
                failed += 1
                print(f"FAIL  {modname}.{name}", flush=True)
                traceback.print_exc()
    print(f"\n{passed} passed, {skipped} skipped, {failed} failed -> {'ALL TESTS PASSED' if not failed else 'FAILURES'}")
    return failed


if __name__ == "__main__":
    sys.exit(main())
