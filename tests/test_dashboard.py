from streamlit.testing.v1 import AppTest


def test_invalid_sample_database_shows_a_recoverable_error_and_preserves_file(tmp_path, monkeypatch):
    database = tmp_path / "broken-demo.db"
    original = b"intentionally invalid database"
    database.write_bytes(original)
    monkeypatch.setenv("FINANCIAL_KPI_DEMO_DB", str(database))

    dashboard = AppTest.from_file("../app.py").run(timeout=30)

    assert not dashboard.exception
    assert any("synthetic database could not be opened" in error.value for error in dashboard.error)
    assert database.read_bytes() == original
