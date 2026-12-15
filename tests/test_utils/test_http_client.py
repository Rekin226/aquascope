"""Tests for the shared CachedHTTPClient, focusing on the get_text path
that the WQP collector relies on (retries, rate-limit, disk caching)."""

from __future__ import annotations

from unittest.mock import MagicMock

import httpx
import pytest

from aquascope.utils.http_client import CachedHTTPClient, RateLimitedError, _EmscriptenResponse


@pytest.mark.parametrize("status", [400, 503])
@pytest.mark.parametrize("method", ["get_json", "get_text", "post_json"])
def test_browser_http_error_retains_response(tmp_path, status, method):
    with CachedHTTPClient(cache_dir=tmp_path, retries=1) as client:
        client._client.close()
        client._client = MagicMock()
        response = _EmscriptenResponse(status, {"content-type": "application/json"}, '{"error":"detail"}',
                                       "https://example.test/data", "POST" if method == "post_json" else "GET")
        client._client.get.return_value = response
        client._client.post.return_value = response
        with pytest.raises(RuntimeError) as caught:
            getattr(client, method)("https://example.test/data")
        cause = caught.value.__cause__
        assert isinstance(cause, httpx.HTTPStatusError)
        assert cause.response.status_code == status
        assert cause.request.method == ("POST" if method == "post_json" else "GET")
        assert cause.response.json() == {"error": "detail"}
        assert not list(tmp_path.iterdir())


def test_browser_rate_limit_keeps_retry_after(tmp_path):
    with CachedHTTPClient(cache_dir=tmp_path, retries=1) as client:
        client._client.close()
        client._client = MagicMock()
        client._client.get.return_value = _EmscriptenResponse(
            429, {"Retry-After": "3600"}, "", "https://example.test/data",
        )
        with pytest.raises(RateLimitedError) as caught:
            client.get_json("https://example.test/data")
        assert caught.value.retry_after == 3600
        assert isinstance(caught.value, RuntimeError)
        assert client._client.get.call_count == 1


def _fake_response(text: str, content_type: str = "text/csv") -> MagicMock:
    resp = MagicMock(spec=httpx.Response)
    resp.text = text
    resp.headers = {"content-type": content_type}
    resp.raise_for_status.return_value = None
    return resp


class TestGetText:
    def test_returns_body_text(self, tmp_path):
        client = CachedHTTPClient(cache_dir=tmp_path)
        client._client = MagicMock()
        client._client.get.return_value = _fake_response("a,b\n1,2\n")

        out = client.get_text("https://example.test/data")

        assert out == "a,b\n1,2\n"
        assert client._client.get.call_count == 1

    def test_second_call_hits_cache(self, tmp_path):
        client = CachedHTTPClient(cache_dir=tmp_path)
        client._client = MagicMock()
        client._client.get.return_value = _fake_response("col\nval\n")

        first = client.get_text("https://example.test/data", params={"q": "1"})
        second = client.get_text("https://example.test/data", params={"q": "1"})

        assert first == second == "col\nval\n"
        # Network hit only once; the second read came from disk cache.
        assert client._client.get.call_count == 1

    def test_text_cache_does_not_collide_with_json_cache(self, tmp_path):
        # A get_text and a get_json for the same URL must not clobber each other.
        client = CachedHTTPClient(cache_dir=tmp_path)
        client._client = MagicMock()
        client._client.get.return_value = _fake_response("raw text body")

        text = client.get_text("https://example.test/thing")

        assert text == "raw text body"
        # The text payload lives under a *-text.txt key, not the JSON .json key.
        assert list(tmp_path.glob("*-text.txt"))
        assert not list(tmp_path.glob("*[!t][!e][!x][!t].json"))

    def test_retries_then_raises(self, tmp_path, monkeypatch):
        monkeypatch.setattr("aquascope.utils.http_client.time.sleep", lambda *_: None)
        client = CachedHTTPClient(cache_dir=tmp_path, retries=3)
        client._client = MagicMock()
        client._client.get.side_effect = httpx.ConnectError("boom")

        with pytest.raises(RuntimeError, match="All 3 attempts failed"):
            client.get_text("https://example.test/data", use_cache=False)

        assert client._client.get.call_count == 3


class TestWQPRoutesThroughClient:
    def test_fetch_raw_falls_back_to_get_text_when_not_streamable(self):
        from types import SimpleNamespace

        from aquascope.collectors.wqp import WQPCollector

        csv_body = (
            "Location_Identifier,Result_Measure\n"
            "USGS-01010000,8.5\n"
        )
        mock_client = MagicMock()
        mock_client._client = SimpleNamespace()  # no streaming capability
        mock_client.get_text.return_value = csv_body
        collector = WQPCollector(client=mock_client)

        rows = collector.fetch_raw(state_code="US:06")

        mock_client.get_text.assert_called_once()
        assert rows[0]["Location_Identifier"] == "USGS-01010000"

    def test_fetch_raw_raises_rather_than_returning_empty(self):
        from types import SimpleNamespace

        from aquascope.collectors.wqp import WQPCollector

        # A dead endpoint must surface loudly, not masquerade as an empty
        # result set.
        mock_client = MagicMock()
        mock_client._client = SimpleNamespace()
        mock_client.get_text.side_effect = RuntimeError("all attempts failed")
        collector = WQPCollector(client=mock_client)

        with pytest.raises(RuntimeError):
            collector.fetch_raw(state_code="US:06")


class TestRelaxStrictTLS:
    """relax_strict_tls keeps verification on but drops VERIFY_X509_STRICT (#169, #177)."""

    def test_relaxed_context_disables_only_strict_flag(self):
        import ssl

        from aquascope.utils.http_client import CachedHTTPClient

        client = CachedHTTPClient(base_url="https://codis.cwa.gov.tw/api", relax_strict_tls=True)
        ctx = client._client._transport._pool._ssl_context
        assert not ctx.verify_flags & ssl.VERIFY_X509_STRICT
        assert ctx.verify_mode == ssl.CERT_REQUIRED  # verification itself stays on
        assert ctx.check_hostname is True

    def test_default_client_keeps_strict_profile(self):
        import ssl
        import sys

        from aquascope.utils.http_client import CachedHTTPClient

        if sys.version_info < (3, 13):
            # VERIFY_X509_STRICT only became a default in Python 3.13, which is
            # also why the TW-host failures this flag fixes only bite 3.13+.
            import pytest

            pytest.skip("strict profile is not a default before Python 3.13")
        client = CachedHTTPClient(base_url="https://example.com")
        ctx = client._client._transport._pool._ssl_context
        assert ctx.verify_flags & ssl.VERIFY_X509_STRICT


def _status_error(code: int, headers: dict | None = None) -> httpx.HTTPStatusError:
    request = httpx.Request("GET", "https://example.test/data")
    response = httpx.Response(code, headers=headers or {}, request=request)
    return httpx.HTTPStatusError(f"{code}", request=request, response=response)


class TestRateLimited:
    """A spent quota (429) ends the request quickly with RateLimitedError, a RuntimeError subclass."""

    def _client(self, tmp_path, monkeypatch, side_effect, retries=3):
        sleeps: list[float] = []
        monkeypatch.setattr("aquascope.utils.http_client.time.sleep", lambda s: sleeps.append(s))
        client = CachedHTTPClient(cache_dir=tmp_path, retries=retries)
        client._client = MagicMock()
        client._client.get.side_effect = side_effect
        return client, sleeps

    def test_two_429s_without_a_header_stop_after_two_attempts(self, tmp_path, monkeypatch):
        from aquascope.utils.http_client import RateLimitedError

        client, sleeps = self._client(tmp_path, monkeypatch, [_status_error(429)] * 5, retries=5)
        with pytest.raises(RateLimitedError) as info:
            client.get_json("https://example.test/data", use_cache=False)
        assert isinstance(info.value, RuntimeError)  # callers that catch RuntimeError still do
        assert client._client.get.call_count == 2 and sleeps == [2]

    def test_a_long_retry_after_is_not_slept_through(self, tmp_path, monkeypatch):
        from aquascope.utils.http_client import RateLimitedError

        client, sleeps = self._client(tmp_path, monkeypatch, [_status_error(429, {"Retry-After": "3600"})])
        with pytest.raises(RateLimitedError) as info:
            client.get_text("https://example.test/data", use_cache=False)
        assert info.value.retry_after == 3600 and client._client.get.call_count == 1 and sleeps == []

    def test_a_short_retry_after_is_honoured(self, tmp_path, monkeypatch):
        ok = MagicMock(spec=httpx.Response)
        ok.raise_for_status.return_value = None
        ok.json.return_value = {"ok": True}
        ok.headers = {"content-type": "application/json"}
        ok.text = '{"ok": true}'
        client, sleeps = self._client(tmp_path, monkeypatch, [_status_error(429, {"Retry-After": "5"}), ok])
        assert client.get_json("https://example.test/data", use_cache=False) == {"ok": True}
        assert sleeps == [5.0]

    def test_other_errors_keep_the_old_retries_without_a_final_sleep(self, tmp_path, monkeypatch):
        client, sleeps = self._client(tmp_path, monkeypatch, [_status_error(503)] * 3)
        with pytest.raises(RuntimeError, match="All 3 attempts failed"):
            client.get_json("https://example.test/data", use_cache=False)
        assert client._client.get.call_count == 3 and sleeps == [2, 4]
