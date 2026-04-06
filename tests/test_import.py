def test_import() -> None:
    import rqb
    assert hasattr(rqb, "__version__")

def test_version_format() -> None:
    import rqb
    parts = rqb.__version__.split(".")
    assert len(parts) == 3 and all(p.isdigit() for p in parts)
