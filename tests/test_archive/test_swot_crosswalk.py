"""The published one-VPU crosswalk is bounded, reproducible and safe to consume."""

import hashlib
import io
import json
import zipfile
from types import SimpleNamespace

import pytest

from aquascope.archive import swot_crosswalk as sw


def test_lookup_requires_a_real_geoglows_id():
    for river_id in (True, 1, "570053653.0", "57203000041", "../manifest", None):
        with pytest.raises(ValueError, match="GEOGLOWS"):
            sw.lookup_swot_reach(river_id)


@pytest.fixture
def published(tmp_path):
    gpd = pytest.importorskip("geopandas")
    shapely = pytest.importorskip("shapely")
    streams = gpd.GeoDataFrame({
        "LINKNO": [570000001, 570000002, 570000003], "strmOrder": [5, 5, 1],
        "DSContArea": [100e6] * 3,
        "geometry": [shapely.LineString([(0, y), (1000, y)]) for y in [0, 2000, 4000]],
    }, crs=sw.NZTM)
    sword = gpd.GeoDataFrame({
        "reach_id": [57200000011, 57200000021, 57200000031], "river_name": ["A", "B", "C"],
        "facc": [100, 100, 100], "type": [1, 1, 1],
        "geometry": [shapely.LineString([(0, y), (1000, y)]) for y in [0, 2000, 2050]],
    }, crs=sw.NZTM)
    links, candidates = sw.crosswalk(streams, sword)
    sw._write_archive(tmp_path, links, candidates, sw.report(streams, sword, links, candidates))
    return tmp_path


class LocalClient:
    def __init__(self, root):
        self.root = root
        self.calls = []

    def get_bytes(self, url):
        self.calls.append(url)
        return (self.root / url.removeprefix("https://archive.test/")).read_bytes()

    def get_json(self, url):
        return json.loads(self.get_bytes(url))

    def close(self):
        pass


@pytest.mark.parametrize("river_id,status,sword_id,n", [
    (570000001, "matched", "57200000011", 1),
    ("570000002", "ambiguous", None, 2),
    (570000003, "no_nearby_river", None, 0),
    (123456789, "outside_coverage", None, 0),
])
def test_lookup_keeps_screening_evidence(published, river_id, status, sword_id, n):
    client = LocalClient(published)
    result = sw.lookup_swot_reach(river_id, base_url="https://archive.test", client=client)
    assert result["status"] == status
    assert result["sword_id"] == sword_id
    assert len(result["candidates"]) == n
    assert result["scope"]["vpu"] == "514"
    assert result["method"]["area_ratio"] == [0.5, 2]
    assert "not ground truth" in result["caveat"]
    if n:
        assert result["candidates"][0]["geometry_ok"] is True
        assert result["candidates"][0]["area_ratio"] == 1
        assert result["candidates"][0]["near_points"] == 5
    json.dumps(result, allow_nan=False)
    assert all("archive.test/" in url for url in client.calls)  # No Hydrocron calls, even for a match.


def test_lookup_caches_downloads_per_base_url(published, monkeypatch):
    sw._load_crosswalk.cache_clear()
    clients = []

    def fake_client(**kwargs):
        client = LocalClient(published)
        clients.append(client)
        return client

    monkeypatch.setattr(sw, "CachedHTTPClient", fake_client)
    try:
        first = sw.lookup_swot_reach(570000001, base_url="https://archive.test")
        second = sw.lookup_swot_reach(570000002, base_url="https://archive.test/")
        assert first["status"] == "matched"
        assert second["status"] == "ambiguous"
        assert len(clients) == 1
        assert len(clients[0].calls) == 3
        # A different base URL is a different cache entry. LocalClient cannot
        # resolve the foreign host, but a second client must be constructed.
        with pytest.raises(FileNotFoundError):
            sw.lookup_swot_reach(570000001, base_url="https://other.test")
        assert len(clients) == 2
    finally:
        sw._load_crosswalk.cache_clear()


def test_lookup_with_injected_client_bypasses_cache(published, monkeypatch):
    sw._load_crosswalk.cache_clear()
    monkeypatch.setattr(sw, "CachedHTTPClient", lambda **kw: pytest.fail("Unexpected network client"))
    client = LocalClient(published)
    result = sw.lookup_swot_reach(570000001, base_url="https://archive.test", client=client)
    assert result["status"] == "matched"
    assert len(client.calls) == 3
    assert sw._load_crosswalk.cache_info().currsize == 0


def test_corrupt_archive_is_not_a_match(published):
    path = published / sw.ARCHIVE_PATH / "crosswalk.csv.gz"
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="checksum"):
        sw.lookup_swot_reach(570000001, base_url="https://archive.test", client=LocalClient(published))


def test_download_failure_is_not_outside_coverage():
    class Unavailable:
        def get_json(self, url):
            raise RuntimeError("Archive unavailable")

    with pytest.raises(RuntimeError, match="Archive unavailable"):
        sw.lookup_swot_reach(570000001, client=Unavailable())


def test_other_source_version_is_rejected(published):
    path = published / sw.ARCHIVE_PATH / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["input_sha256"] = {"a-different-version": "hash"}
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="version"):
        sw.lookup_swot_reach(570000001, base_url="https://archive.test", client=LocalClient(published))


def test_input_version_is_pinned(tmp_path):
    for name in sw.INPUT_SHA256:
        (tmp_path / name).write_bytes(b"other source version")
    with pytest.raises(ValueError, match="checksum"):
        sw.build_nz_crosswalk(tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_download_reuses_only_hash_checked_inputs(tmp_path, monkeypatch):
    hashes = {name: hashlib.sha256(name.encode()).hexdigest() for name in sw.INPUT_SHA256}
    for name in hashes:
        (tmp_path / name).write_bytes(name.encode())
    monkeypatch.setattr(sw, "INPUT_SHA256", hashes)
    monkeypatch.setattr(sw, "CachedHTTPClient", lambda **kw: pytest.fail("Unexpected network access"))
    sw.download_inputs(tmp_path)
    (tmp_path / "streams_514.gpkg").write_bytes(b"wrong version")
    with pytest.raises(ValueError, match="checksum"):
        sw.download_inputs(tmp_path)


def _http_error(status, headers=None):
    aiohttp = pytest.importorskip("aiohttp")
    return aiohttp.ClientResponseError(
        SimpleNamespace(real_url=sw.SWORD_URL), (), status=status, headers=headers,
    )


@pytest.fixture
def sword_download(tmp_path, monkeypatch):
    fsspec = pytest.importorskip("fsspec")
    pytest.importorskip("aiohttp")
    contents = {name: name.encode() for name in sw.INPUT_SHA256}
    monkeypatch.setattr(sw, "INPUT_SHA256", {n: hashlib.sha256(b).hexdigest() for n, b in contents.items()})
    (tmp_path / "streams_514.gpkg").write_bytes(contents["streams_514.gpkg"])
    monkeypatch.setattr(sw, "CachedHTTPClient", lambda **kw: pytest.fail("GEOGLOWS was downloaded again"))
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        for name, data in contents.items():
            if name.startswith(sw.SWORD_LAYER):
                archive.writestr(f"shp/OC/{name}", data)
    state = SimpleNamespace(folder=tmp_path, opens=[], reads=[], sleeps=[],
                            failures=[], open_failures=[], corrupt=False)

    def open_remote(url, mode, **kwargs):
        state.opens.append((url, mode, kwargs))
        if state.open_failures:
            raise state.open_failures.pop(0)
        return io.BytesIO(payload.getvalue())

    read = zipfile.ZipFile.read

    def read_member(archive, name, pwd=None):
        state.reads.append(name)
        if name.endswith(".shx"):
            if state.failures:
                raise state.failures.pop(0)
            if state.corrupt:
                return b"wrong source version"
        return read(archive, name, pwd)

    monkeypatch.setattr(fsspec, "open", open_remote)
    monkeypatch.setattr(zipfile.ZipFile, "read", read_member)
    monkeypatch.setattr("time.sleep", state.sleeps.append)
    return state


@pytest.mark.parametrize("failure", [429, 502, 503, 504, "timeout", "disconnect", "payload", "wrapped504"])
def test_range_download_reopens_after_transient_error(sword_download, failure):
    import asyncio

    aiohttp = pytest.importorskip("aiohttp")
    if isinstance(failure, int):
        error = _http_error(failure)
    elif failure == "timeout":
        error = asyncio.TimeoutError()
    elif failure == "disconnect":
        error = aiohttp.ServerDisconnectedError()
    elif failure == "payload":
        error = aiohttp.ClientPayloadError("incomplete response")
    else:
        error = FileNotFoundError(sw.SWORD_URL)
        error.__cause__ = _http_error(504)  # fsspec wraps a failed metadata GET.
    if failure == "wrapped504":
        sword_download.open_failures = [error]
    else:
        sword_download.failures = [error]
    sw.download_inputs(sword_download.folder)
    assert sword_download.opens == [(sw.SWORD_URL, "rb", {"block_size": 131072})] * 2
    assert sword_download.sleeps == [2]
    assert sword_download.reads.count(f"shp/OC/{sw.SWORD_LAYER}.shp") == 1
    for name, expected in sw.INPUT_SHA256.items():
        assert hashlib.sha256((sword_download.folder / name).read_bytes()).hexdigest() == expected


@pytest.mark.parametrize("status", [403, 404])
def test_range_download_does_not_retry_permanent_http_errors(sword_download, status):
    error = _http_error(status)
    sword_download.failures = [error]
    with pytest.raises(type(error)) as caught:
        sw.download_inputs(sword_download.folder)
    assert caught.value is error
    assert len(sword_download.opens) == 1 and not sword_download.sleeps


def test_range_download_does_not_retry_checksum_mismatch(sword_download):
    sword_download.corrupt = True
    with pytest.raises(ValueError, match="checksum"):
        sw.download_inputs(sword_download.folder)
    assert len(sword_download.opens) == 1 and not sword_download.sleeps
    assert not (sword_download.folder / f"{sw.SWORD_LAYER}.shx").exists()


def test_range_download_does_not_fall_back_when_ranges_are_unsupported(sword_download):
    sword_download.failures = [ValueError("The HTTP server doesn't appear to support range requests")]
    with pytest.raises(ValueError, match="support range requests"):
        sw.download_inputs(sword_download.folder)
    assert sword_download.opens == [(sw.SWORD_URL, "rb", {"block_size": 131072})]
    assert not sword_download.sleeps


def test_range_download_stops_after_three_attempts(sword_download):
    sword_download.failures = [_http_error(504) for _ in range(3)]
    with pytest.raises(type(sword_download.failures[0])):
        sw.download_inputs(sword_download.folder)
    assert len(sword_download.opens) == 3
    assert sword_download.sleeps == [2, 4]
    assert sword_download.reads.count(f"shp/OC/{sw.SWORD_LAYER}.shp") == 1


@pytest.mark.parametrize("seconds,retry", [(10, True), (120, False)])
def test_range_download_honours_bounded_retry_after(sword_download, seconds, retry):
    error = _http_error(429, {"Retry-After": str(seconds)})
    sword_download.failures = [error]
    if retry:
        sw.download_inputs(sword_download.folder)
    else:
        with pytest.raises(type(error)):
            sw.download_inputs(sword_download.folder)
    assert sword_download.sleeps == ([seconds] if retry else [])
    assert len(sword_download.opens) == (2 if retry else 1)


def test_publish_is_scoped_and_rejects_partial_build(published, monkeypatch):
    from aquascope.archive import publish

    calls = []
    monkeypatch.setattr(publish, "publish_folder", lambda *a, **kw: calls.append((a, kw)) or "commit")
    with pytest.raises(ValueError, match="complete"):
        sw.publish_crosswalk(published)
    assert not calls

    # Stand in for the complete-build count; this test exercises the uploader boundary.
    path = published / sw.ARCHIVE_PATH / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["files"]["crosswalk.csv.gz"]["rows"] = 15691
    path.write_text(json.dumps(manifest))
    assert sw.publish_crosswalk(published) == "commit"
    assert calls[0][1]["create"] is False
    assert calls[0][1]["allow_patterns"] == [f"{sw.ARCHIVE_PATH}/{name}" for name in
                                            ["crosswalk.csv.gz", "candidates.csv.gz", "manifest.json"]]
    assert "delete" not in calls[0][1]


def test_artifacts_have_reproducible_bytes_and_provenance(published):
    folder = published / sw.ARCHIVE_PATH
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["schema_version"] == 1
    assert manifest["sources"]["sword"]["version"] == "v17b"
    assert manifest["sources"]["geoglows"]["vpu"] == "514"
    assert manifest["input_sha256"] == sw.INPUT_SHA256
    for name, info in manifest["files"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == info["sha256"]
        assert (folder / name).read_bytes()[4:8] == b"\0\0\0\0"  # No gzip wall-clock timestamp.


def test_archive_rounds_distances_after_screening_without_mutating_candidates(tmp_path):
    gpd = pytest.importorskip("geopandas")
    pd = pytest.importorskip("pandas")
    shapely = pytest.importorskip("shapely")
    streams = gpd.GeoDataFrame({
        "LINKNO": [570000001], "strmOrder": [5], "DSContArea": [100e6],
        "geometry": [shapely.LineString([(0, 0), (1000, 0)])],
    }, crs=sw.NZTM)
    sword = gpd.GeoDataFrame({
        "reach_id": [57200000011, 57200000021], "river_name": ["A", "B"],
        "facc": [100, 100], "type": [1, 1],
        "geometry": [shapely.LineString([(0, y), (1000, y)]) for y in [10.0001, 110.0002]],
    }, crs=sw.NZTM)
    links, candidates = sw.crosswalk(streams, sword)
    original = candidates.copy(deep=True)
    # The actual gap exceeds 100 m, although its rounded report values do not.
    assert candidates.mean_distance_m.iloc[1] - candidates.mean_distance_m.iloc[0] > sw.TIE_M
    assert links.status.tolist() == ["matched"]
    summary = sw.report(streams, sword, links, candidates)
    sw._write_archive(tmp_path / "first", links, candidates, summary)
    pd.testing.assert_frame_equal(candidates, original)
    folder = tmp_path / "first" / sw.ARCHIVE_PATH
    exported = pd.read_csv(folder / "candidates.csv.gz")
    assert exported.mean_distance_m.tolist() == [10.0, 110.0]
    assert pd.read_csv(folder / "crosswalk.csv.gz").status.tolist() == ["matched"]

    # Coordinate transforms can differ by nanometres across platforms.
    perturbed = candidates.assign(mean_distance_m=candidates.mean_distance_m + 1e-8)
    sw._write_archive(tmp_path / "second", links, perturbed, summary)
    for name in ("crosswalk.csv.gz", "candidates.csv.gz", "manifest.json"):
        assert (folder / name).read_bytes() == (tmp_path / "second" / sw.ARCHIVE_PATH / name).read_bytes()
    assert b"\r\n" not in (folder / "manifest.json").read_bytes()
