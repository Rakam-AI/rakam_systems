"""Offline tests for s3.presigned_url: signing needs no network or bucket."""
from urllib.parse import parse_qs, urlparse

import pytest
from botocore.exceptions import ClientError

from rakam_systems_tools.utils.s3 import s3


@pytest.fixture(autouse=True)
def dummy_config(monkeypatch):
    """Dummy credentials; keep any real client out of these tests and vice versa."""
    monkeypatch.setattr(s3, "_S3_ACCESS_KEY", "AKIDEXAMPLE")
    monkeypatch.setattr(s3, "_S3_SECRET_KEY", "dummy-secret")
    monkeypatch.setattr(s3, "_S3_BUCKET_NAME", "dummy-bucket")
    monkeypatch.setattr(s3, "_S3_REGION", "us-east-1")
    monkeypatch.setattr(s3, "_S3_ENDPOINT_URL", "http://127.0.0.1:9000")
    s3.reset_client()
    yield
    s3.reset_client()


def _query(url: str) -> dict:
    return {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}


def test_get_is_sigv4_path_style_and_honours_expiry():
    url = s3.presigned_url("a/b.json", expires_in=120)
    q = _query(url)
    assert q["X-Amz-Algorithm"] == "AWS4-HMAC-SHA256"
    assert q["X-Amz-Expires"] == "120"
    assert "AWSAccessKeyId" not in q and "Signature" not in q
    assert urlparse(url).path == "/dummy-bucket/a/b.json"


def test_put_signs_content_type():
    q = _query(s3.presigned_url("u.json", method="put", content_type="application/json"))
    assert q["X-Amz-Algorithm"] == "AWS4-HMAC-SHA256"
    assert "content-type" in q["X-Amz-SignedHeaders"].split(";")


def test_put_without_content_type_signs_host_only():
    q = _query(s3.presigned_url("u.bin", method="PUT"))
    assert q["X-Amz-SignedHeaders"] == "host"


def test_bucket_override():
    assert urlparse(s3.presigned_url("k", bucket="other")).path == "/other/k"


def test_bad_method_raises():
    with pytest.raises(ValueError):
        s3.presigned_url("k", method="DELETE")


def test_content_type_on_get_raises():
    with pytest.raises(ValueError):
        s3.presigned_url("k", content_type="application/json")


def test_missing_config_raises(monkeypatch):
    monkeypatch.setattr(s3, "_S3_SECRET_KEY", None)
    with pytest.raises(s3.S3ConfigError):
        s3.presigned_url("k")


def test_signing_error_maps_to_s3error(monkeypatch):
    client = s3._get_presign_client()

    def boom(*a, **kw):
        raise ClientError({"Error": {"Code": "AccessDenied"}}, "GeneratePresignedUrl")

    monkeypatch.setattr(client, "generate_presigned_url", boom)
    with pytest.raises(s3.S3Error):
        s3.presigned_url("k")


def test_presign_client_is_separate_and_reset_clears_both():
    plain, presign = s3.get_client(), s3._get_presign_client()
    assert plain is not presign
    assert presign.meta.config.signature_version == "s3v4"
    assert s3._get_presign_client() is presign  # cached
    s3.reset_client()
    assert s3._client is None and s3._presign_client is None
