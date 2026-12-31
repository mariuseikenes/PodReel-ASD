import sys
import types


def _ensure_lightweight_stubs() -> None:
    """Stub heavy GPU/ML modules only when they are not installed in the test env."""
    try:
        import podreel_asd.asd_core.columbia_pipeline  # noqa: F401
    except ModuleNotFoundError:
        stub = types.ModuleType("podreel_asd.asd_core.columbia_pipeline")
        stub.run_pipeline = lambda *args, **kwargs: None  # type: ignore[attr-defined]
        sys.modules["podreel_asd.asd_core.columbia_pipeline"] = stub

    try:
        import podreel_asd.services.format  # noqa: F401
    except ModuleNotFoundError:
        stub = types.ModuleType("podreel_asd.services.format")
        stub.format_detection = lambda *args, **kwargs: []  # type: ignore[attr-defined]
        sys.modules["podreel_asd.services.format"] = stub


_ensure_lightweight_stubs()
