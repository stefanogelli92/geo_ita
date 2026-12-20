"""Install one checked Garda crosswalk separately from ISTAT files."""
from datetime import date
import hashlib
from pathlib import Path
import re
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile, ZIP_DEFLATED

from geo_ita.src.definition import PACKAGE, root_path

BUNDLED = PACKAGE / "_postal_data/garda.zip"
LOCAL = root_path / "data_sources/postal/garda.zip"
SITE = "https://www.gardainformatica.it"
PAGE = SITE + "/database-comuni-italiani"


def active_path():
    return LOCAL if LOCAL.is_file() else BUNDLED


def _fetch(url, limit):
    with urlopen(url, timeout=60) as response:
        payload = response.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("Unexpected Garda download size")
    return payload


def _latest():
    html = _fetch(PAGE, 3_000_000).decode("utf-8")
    links = re.findall(r"/gi_db_comuni/gi_db_comuni-(\d{4}-\d\d-\d\d)-([a-zA-Z0-9]+)\.zip", html)
    if not links:
        raise ValueError("Cannot identify a dated Garda archive. Check the provider page.")
    stamp, suffix = max(links)
    date.fromisoformat(stamp)
    return f"{SITE}/gi_db_comuni/gi_db_comuni-{stamp}-{suffix}.zip"


def inspect_cap(path, codes):
    from geo_ita.postal import PostalIndex
    index = PostalIndex(path)
    codes = set(map(int, codes))
    missing = codes - index.codes
    if not codes or len(missing) > len(codes) * .05 or len(index.by_cap) < 4200:
        raise ValueError("Insufficient national postal coverage. Check source and ISTAT year.")
    with ZipFile(path) as z:
        source = z.read("SOURCE.txt").decode("utf-8").strip()
    return dict(source=source, postal_codes=len(index.by_cap), pairs=sum(map(len, index.by_cap.values())),
                covered=len(codes)-len(missing), municipalities=len(codes),
                missing=sorted(missing), extra=sorted(index.codes-codes))


def update_cap(*, archive=None, dry_run=False, check=False):
    from geo_ita.data import get_df_comuni
    codes = get_df_comuni().codice_comune
    if check:
        return inspect_cap(active_path(), codes)
    LOCAL.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=LOCAL.parent) as tmp:
        if archive is None:
            origin = _latest()
            raw = Path(tmp) / "download.zip"
            raw.write_bytes(_fetch(origin, 32_000_000))
        else:
            raw = Path(archive)
            origin = raw.name
        target = Path(tmp) / "validated.zip"
        with ZipFile(raw) as z:
            if z.getinfo("csv/gi_cap.csv").file_size > 4_000_000:
                raise ValueError("Unexpected postal table size")
            csv = z.read("csv/gi_cap.csv")
        with raw.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        with ZipFile(target, "w", ZIP_DEFLATED) as out:
            out.writestr("csv/gi_cap.csv", csv)
            out.writestr("SOURCE.txt", f"{origin}\nSHA256 {digest}\n")
        report = inspect_cap(target, codes)
        if not dry_run:
            target.replace(LOCAL)
        return dict(report, installed=not dry_run)
