# Installing and distributing geo_ita

Use Python 3.11 or 3.12. On Windows run from outside a source
checkout. Otherwise Python can import the local source tree first.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .\geo_ita-0.2.0-py3-none-any.whl
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "from geo_ita.data import get_df_comuni; print(len(get_df_comuni()))"
.\.venv\Scripts\python.exe -m geo_ita.update_istat --check
```

Dependency installation normally requires network access. The first core
lookup works offline. It converts the bundled JSON, CSV and detailed shapefiles
into the existing local format and validates the result. Allow roughly 150 MB
for the unpacked sources and 300 MB for working data, in addition to Python
dependencies. A refresh needs temporary disk space and retains a backup.
No pickle files are distributed. Use only a trusted location for locally
generated pickle files.

## The active reference

| Installation | Default working directory |
| --- | --- |
| Source checkout | geo_ita inside the checkout |
| Windows wheel | %LOCALAPPDATA%\\geo_ita |
| Linux wheel | $XDG_DATA_HOME/geo_ita or ~/.local/share/geo_ita |
| macOS wheel | ~/Library/Application Support/geo_ita |

Set GEO_ITA_HOME before starting Python to choose another working directory.
It is the parent of data_sources. Use a separate directory for each
environment if the pandas or NumPy versions differ. The installed default
is shared between environments of the same user. A previously selected
snapshot wins, including after a package upgrade. Refresh it explicitly
with `python -m geo_ita.update_istat`. The console command `geo-ita-update`
supports the same arguments. See [updates](istat-update.md).

The wheel contains the core snapshot and selected ANPR history fields.
The optional OSM index, HDX grid and benchmarks are excluded. Point
GEO_ITA_LOCALITIES_PATH at a compatible CSV to enable offline locality lookup.
The high-resolution population helper can download its separate grid.
For sources see [data attribution](DATA_SOURCES.txt).

## Maintaining a release

Build from a trusted source checkout on the intended reference. A plain
`pip install .` from Git does not embed ignored data. The release builder
validates local data, stages selected inputs in a temporary project and
builds a source archive and wheel. It never uploads files.

```powershell
python -m pip install -r requirements.txt -r requirements-release.txt
python -m geo_ita.update_istat --check
python -m tools.build_release
python -m twine check --strict dist/*
```

Install the resulting wheel in a new environment. From the repository root
use the new interpreter with `-I tools/smoke_release.py`. The script blocks
socket connections, checks the installed package and uses a temporary
data directory. Run the normal source tests separately.

## Before publishing

The source code uses the MIT License and the included geographic tables
carry separate credits. Keep both notices in the distribution. The [ISTAT notice](https://www.istat.it/note-legali/)
and [ANPR notice](https://www.anagrafenazionale.interno.it/note-legali/) identify
CC BY 4.0 as their general licence. Keep DATA_SOURCES.txt in each build.
Review the source inputs for the selected year. Check project name availability,
choose a new version in setup.py, rebuild into an empty output directory and
verify the artifacts. Check the [file limits](https://docs.pypi.org/project-management/storage-limits/)
each time. Detailed boundaries affect compressed size.

For a manual preview, use a TestPyPI account and its own token. Use
`python -m twine upload --repository testpypi dist/*` only after distribution
is authorised. Use a clean dist directory containing exactly the intended
artifacts. A TestPyPI upload is public. Production is a separate publication
to PyPI using `python -m twine upload dist/*`. Never commit tokens.
See the [Python Packaging tutorial](https://packaging.python.org/en/latest/tutorials/packaging-projects/)
and [Trusted Publishing](https://docs.pypi.org/trusted-publishers/using-a-publisher/).


## Installation checks

From the checkout run `python tools/check_wheel.py path/to/file.whl` using
the Python version intended for testing. This creates a temporary environment
and removes it after the trial. Installation uses the network for dependencies.
The subsequent smoke test checks imports and core data without network access.

For optional background tiles install contextily. The density module requires
scikit-learn and its experimental plotting code needs geoplot. For a local
wheel, pip accepts extras appended to the filename, for example
`python -m pip install "./geo_ita-0.2.0-py3-none-any.whl[basemap,density]"`.

### Optional Polars and postal sources

Install with `python -m pip install "./geo_ita-0.2.0-py3-none-any.whl[polars]"`.
The wheel includes ISTAT and the Garda CAP table. [Postal polygons](postal-batch.md)
are optional user data. The following commands also work from a checkout.

```powershell
python -m geo_ita.update_istat --with-cap --check
python -m geo_ita.update_istat --cap-only --dry-run
python -m geo_ita.update_istat --cap-only
python -m geo_ita.update_istat --with-cap
```

The last command installs ISTAT first and then validates the latest Garda table
against it. These steps commit independently. If Garda fails, the previous CAP
table remains available. Retry with --cap-only. With --dry-run, CAP is checked
against the currently installed registry. --year applies only to ISTAT.
Use --cap-file with a local Garda ZIP for a dated postal reference.
The updater requires at least 4,200 distinct CAPs and 95% municipality coverage
to guard against truncated national archives. Inspect missing and extra codes.
An installed data_sources/postal/garda.zip under the active data home takes
priority over the packaged version. Existing PostalIndex objects keep their
loaded data, so create a new index after an update.
