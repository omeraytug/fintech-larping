import secrets

from fintech_larper.config import Settings


def test_db_url_built_from_parts_escapes_password() -> None:
    # Generated at runtime (with URL-special characters) so no credential-like
    # literal is committed for secret scanners to flag.
    generated = secrets.token_hex(8) + "@/"
    settings = Settings(_env_file=None, postgres_password=generated, postgres_port=5433)
    url = settings.db_url
    assert url.drivername == "postgresql+psycopg"
    assert url.password == generated
    assert url.port == 5433
    assert generated not in str(url)  # masked when printed or logged


def test_db_url_without_password() -> None:
    assert Settings(_env_file=None).db_url.password is None


def test_database_url_overrides_parts() -> None:
    settings = Settings(
        _env_file=None,
        postgres_host="ignored",
        database_url="postgresql+psycopg://u@db.example:6543/other",
    )
    assert settings.db_url.host == "db.example"
    assert settings.db_url.database == "other"
