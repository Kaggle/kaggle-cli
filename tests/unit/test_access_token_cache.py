"""The CLI caches the username of a KGAT_ access token so that it doesn't call
OAuthService/IntrospectToken on every invocation."""

import json
import os
import stat
import sys
import time
from unittest.mock import MagicMock, patch

import pytest

from kaggle.api.kaggle_api_extended import AuthMethod, KaggleApi

TOKEN = "KGAT_0123456789abcdef0123456789abcdef"
OTHER_TOKEN = "KGAT_fedcba9876543210fedcba9876543210"


def _introspect_client(username="dinosaur", exp=0, active=True):
    """A fake KaggleClient whose IntrospectToken answers with the given values."""
    response = MagicMock()
    response.active = active
    response.username = username
    response.exp = exp
    kaggle = MagicMock()
    kaggle.security.oauth_client.introspect_token.return_value = response
    client = MagicMock()
    client.__enter__.return_value = kaggle
    client.__exit__.return_value = False
    return client, kaggle.security.oauth_client.introspect_token


def _new_api(client):
    api = KaggleApi()
    api.config_values = {}
    api.build_kaggle_client = MagicMock(return_value=client)  # type: ignore[method-assign]
    return api


def _authenticate_with(token, client, source="access_token"):
    api = _new_api(client)
    with patch("kaggle.api.kaggle_api_extended.get_access_token_from_env", return_value=(token, source)):
        result = api._authenticate_with_access_token()
    return api, result


def _read_cache():
    with open(KaggleApi.access_token_cache, encoding="utf-8") as f:
        return json.load(f)


def test_cache_miss_introspects_and_caches_username():
    client, introspect = _introspect_client()

    api, result = _authenticate_with(TOKEN, client)

    assert result
    introspect.assert_called_once()
    assert api.config_values["username"] == "dinosaur"
    assert api.config_values["token"] == TOKEN
    assert api.config_values["auth_method"] == str(AuthMethod.ACCESS_TOKEN)
    cache = _read_cache()
    assert cache["username"] == "dinosaur"
    # The token itself is never written to the cache.
    assert TOKEN not in json.dumps(cache)


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_cache_file_is_private():
    client, _ = _introspect_client()
    _authenticate_with(TOKEN, client)
    assert stat.S_IMODE(os.stat(KaggleApi.access_token_cache).st_mode) == 0o600


def test_cache_hit_makes_no_introspect_call():
    client, introspect = _introspect_client()
    _authenticate_with(TOKEN, client)
    introspect.reset_mock()

    api, result = _authenticate_with(TOKEN, client)

    assert result
    introspect.assert_not_called()
    assert api.config_values["username"] == "dinosaur"
    assert api.config_values["token"] == TOKEN
    assert api.config_values["auth_method"] == str(AuthMethod.ACCESS_TOKEN)


def test_different_token_introspects_again():
    client, _ = _introspect_client(username="dinosaur")
    _authenticate_with(TOKEN, client)

    other_client, other_introspect = _introspect_client(username="pterodactyl")
    api, result = _authenticate_with(OTHER_TOKEN, other_client)

    assert result
    other_introspect.assert_called_once()
    assert api.config_values["username"] == "pterodactyl"
    # The new token replaced the old one in the cache.
    assert _authenticate_with(OTHER_TOKEN, other_client)[0].config_values["username"] == "pterodactyl"
    other_introspect.assert_called_once()


def test_env_var_token_is_cached(monkeypatch):
    # Use the real kagglesdk token lookup so the KAGGLE_API_TOKEN path is exercised end to end
    # (conftest imports kaggle with it patched out).
    import kagglesdk.kaggle_env

    monkeypatch.setattr(
        sys.modules[KaggleApi.__module__], "get_access_token_from_env", kagglesdk.kaggle_env.get_access_token_from_env
    )
    monkeypatch.setenv("KAGGLE_API_TOKEN", TOKEN)
    monkeypatch.delenv("KAGGLE_IS_COMPETITION_RERUN", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    client, introspect = _introspect_client()

    first = _new_api(client)
    assert first._authenticate_with_access_token()
    second = _new_api(client)
    assert second._authenticate_with_access_token()

    introspect.assert_called_once()
    assert introspect.call_args.args[0].token == TOKEN
    assert second.config_values["username"] == "dinosaur"
    assert second.config_values["token"] == TOKEN

    # Switching the env var to another token is a cache miss.
    monkeypatch.setenv("KAGGLE_API_TOKEN", OTHER_TOKEN)
    third = _new_api(client)
    assert third._authenticate_with_access_token()
    assert introspect.call_count == 2
    assert introspect.call_args.args[0].token == OTHER_TOKEN


def test_stale_cache_entry_introspects_again():
    client, introspect = _introspect_client()
    _authenticate_with(TOKEN, client)
    introspect.reset_mock()

    later = time.time() + KaggleApi._ACCESS_TOKEN_CACHE_TTL_SECONDS + 1
    with patch("kaggle.api.kaggle_api_extended.time.time", return_value=later):
        _, result = _authenticate_with(TOKEN, client)

    assert result
    introspect.assert_called_once()


def test_expired_token_is_not_served_from_cache():
    expires_at = int(time.time()) + 3600
    client, introspect = _introspect_client(exp=expires_at)
    _authenticate_with(TOKEN, client)
    assert _read_cache()["expires_at"] == expires_at
    introspect.reset_mock()

    _authenticate_with(TOKEN, client)
    introspect.assert_not_called()

    with patch("kaggle.api.kaggle_api_extended.time.time", return_value=expires_at + 1):
        _authenticate_with(TOKEN, client)
    introspect.assert_called_once()


def test_invalid_token_is_not_cached():
    client, introspect = _introspect_client(username="", active=False)

    api, result = _authenticate_with(TOKEN, client)

    assert not result
    assert "username" not in api.config_values
    assert not os.path.exists(KaggleApi.access_token_cache)

    _authenticate_with(TOKEN, client)
    assert introspect.call_count == 2


def test_corrupt_cache_file_is_a_cache_miss():
    with open(KaggleApi.access_token_cache, "w", encoding="utf-8") as f:
        f.write("not json")
    client, introspect = _introspect_client()

    api, result = _authenticate_with(TOKEN, client)

    assert result
    introspect.assert_called_once()
    assert api.config_values["username"] == "dinosaur"
    assert _read_cache()["username"] == "dinosaur"


def test_unwritable_cache_does_not_break_authentication(monkeypatch, tmp_path):
    monkeypatch.setattr(KaggleApi, "access_token_cache", str(tmp_path / "missing-dir" / "access_token_cache.json"))
    client, introspect = _introspect_client()

    api, result = _authenticate_with(TOKEN, client)

    assert result
    assert api.config_values["username"] == "dinosaur"
    _authenticate_with(TOKEN, client)
    assert introspect.call_count == 2


def test_clear_cached_username_forces_introspection():
    client, introspect = _introspect_client()
    api, _ = _authenticate_with(TOKEN, client)
    introspect.reset_mock()

    api.clear_cached_access_token_username()

    _authenticate_with(TOKEN, client)
    introspect.assert_called_once()


def test_clear_cached_username_keeps_another_tokens_entry():
    client, introspect = _introspect_client()
    stale_api, _ = _authenticate_with(TOKEN, client)
    _authenticate_with(OTHER_TOKEN, client)
    introspect.reset_mock()

    stale_api.clear_cached_access_token_username()

    _authenticate_with(OTHER_TOKEN, client)
    introspect.assert_not_called()


def test_clear_cached_username_ignores_other_auth_methods():
    client, introspect = _introspect_client()
    _authenticate_with(TOKEN, client)
    introspect.reset_mock()

    api = KaggleApi()
    api.config_values = {"username": "dinosaur", "key": "x", "auth_method": str(AuthMethod.LEGACY_API_KEY)}
    api.clear_cached_access_token_username()

    _authenticate_with(TOKEN, client)
    introspect.assert_not_called()
