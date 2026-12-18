from unittest.mock import Mock

import requests

from geo_ita.src import _web_search as web


def test_disabled_without_key(monkeypatch):
    monkeypatch.delenv("GEO_ITA_BRAVE_API_KEY", raising=False)
    request = Mock(side_effect=AssertionError("network not allowed"))
    monkeypatch.setattr(web.requests, "get", request)
    assert web.search_urls("Borgo Alto") == []
    request.assert_not_called()


def test_configured_provider(monkeypatch):
    monkeypatch.setenv("GEO_ITA_BRAVE_API_KEY", "fake-test-key")
    response = Mock()
    response.json.return_value = {"web": {"results": [
        {"url": "https://example.org/a"}, {"url": "https://example.org/a"},
        {"url": "file:///tmp/private"}, {"url": "https://example.org/b"}]}}
    request = Mock(return_value=response)
    monkeypatch.setattr(web.requests, "get", request)
    assert web.search_urls("Borgo Alto", 2) == ["https://example.org/a", "https://example.org/b"]
    assert request.call_args.kwargs["headers"]["X-Subscription-Token"] == "fake-test-key"
    assert request.call_args.kwargs["timeout"] == 15
    assert "verify" not in request.call_args.kwargs


def test_provider_failure(monkeypatch):
    monkeypatch.setenv("GEO_ITA_BRAVE_API_KEY", "fake-test-key")
    monkeypatch.setattr(web.requests, "get", Mock(side_effect=requests.Timeout))
    assert web.search_urls("Borgo Alto") == []
