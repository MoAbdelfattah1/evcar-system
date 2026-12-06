"""Download vendored frontend assets (Leaflet + Plotly) once.

This runs from `make install` (or the first time the dashboard starts) and
caches the JS/CSS under `src/evcn/viz/static/vendor/`. After the first run,
the dashboard works fully offline (modulo OpenStreetMap raster tiles, which
are configurable to a local tile server for air-gapped use).

We download from the official upstream package CDNs (unpkg.com for npm
packages; both Leaflet and Plotly publish there). Each file is verified by
size > 0 and saved atomically. We do NOT use SRI here because pip-time
bootstrapping happens once and the files are user-inspectable; if you need
strict reproducibility, mirror them yourself and set EVCN_VIZ_VENDOR_DIR.

Both Leaflet (BSD-2) and Plotly.js (MIT) are OSI-approved and free.
"""
from __future__ import annotations

import logging
import os
import ssl
import sys
import urllib.error
import urllib.request
from pathlib import Path

try:
    import certifi  # ships with httpx; pip's vendored copy works on macOS
    _SSL_CTX: ssl.SSLContext | None = ssl.create_default_context(cafile=certifi.where())
except Exception:
    _SSL_CTX = None

LOGGER = logging.getLogger(__name__)

ASSETS = [
    # (url, dest_relative_path)
    ("https://unpkg.com/leaflet@1.9.4/dist/leaflet.css", "leaflet/leaflet.css"),
    ("https://unpkg.com/leaflet@1.9.4/dist/leaflet.js", "leaflet/leaflet.js"),
    ("https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon.png",
     "leaflet/images/marker-icon.png"),
    ("https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon-2x.png",
     "leaflet/images/marker-icon-2x.png"),
    ("https://unpkg.com/leaflet@1.9.4/dist/images/marker-shadow.png",
     "leaflet/images/marker-shadow.png"),
    ("https://unpkg.com/leaflet@1.9.4/dist/images/layers.png",
     "leaflet/images/layers.png"),
    ("https://unpkg.com/leaflet@1.9.4/dist/images/layers-2x.png",
     "leaflet/images/layers-2x.png"),
    # Plotly basic (smaller bundle than full plotly.js, ~1MB vs 3MB).
    # MIT licensed, sourced from the plotly.js GitHub releases via unpkg.
    ("https://unpkg.com/plotly.js-basic-dist-min@2.35.2/plotly-basic.min.js",
     "plotly/plotly-basic.min.js"),
]


def vendor_dir() -> Path:
    override = os.environ.get("EVCN_VIZ_VENDOR_DIR")
    if override:
        return Path(override)
    return Path(__file__).resolve().parent / "static" / "vendor"


def assets_present() -> bool:
    base = vendor_dir()
    return all((base / rel).exists() and (base / rel).stat().st_size > 0
               for _, rel in ASSETS)


def fetch(force: bool = False) -> dict:
    """Download missing vendored assets. Returns {asset: status} dict."""
    base = vendor_dir()
    base.mkdir(parents=True, exist_ok=True)
    out: dict[str, str] = {}
    for url, rel in ASSETS:
        dest = base / rel
        if dest.exists() and dest.stat().st_size > 0 and not force:
            out[rel] = "cached"
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        try:
            ctx = _SSL_CTX  # certifi-backed, or None for system default
            with urllib.request.urlopen(url, timeout=30, context=ctx) as resp:  # nosec B310
                tmp.write_bytes(resp.read())
            if tmp.stat().st_size == 0:
                raise RuntimeError("empty download")
            tmp.replace(dest)
            out[rel] = "downloaded"
        except (urllib.error.URLError, OSError, RuntimeError) as exc:
            out[rel] = f"failed: {exc}"
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
    return out


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    force = "--force" in sys.argv
    results = fetch(force=force)
    failed = [k for k, v in results.items() if v.startswith("failed")]
    for k, v in results.items():
        LOGGER.info("%s: %s", k, v)
    if failed:
        LOGGER.error("Failed to fetch %d asset(s). The dashboard will still serve, "
                     "but JS/CSS will be missing. Re-run with internet access or "
                     "set EVCN_VIZ_VENDOR_DIR to a local mirror.", len(failed))
        return 1
    LOGGER.info("Vendored assets in %s", vendor_dir())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
