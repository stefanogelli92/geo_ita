# Updating the active ISTAT snapshot

Work from a writable source checkout with the project requirements installed.
The default getters read local files. They never trigger an ISTAT refresh.

| Command | Effect |
|---|---|
| `python -m tools.update_istat --check` | Read trusted local data only |
| `python -m tools.update_istat --dry-run` | Download, build, validate and discard the candidate |
| `python -m tools.update_istat` | Install the latest supported snapshot |
| `python -m tools.update_istat --year 2025` | Require that year and replace the active snapshot |

On Windows double-click `update_istat.cmd` to install. It checks .venv312,
then .venv, then Python on PATH. The launcher enables system certificate
support if truststore is installed. On the command line, add
`--system-certs` after installing `python -m pip install truststore` if
your organisation uses a trusted private certificate authority. TLS
verification stays enabled. The Python API uses the calling process's TLS settings.

## Sources and date

The reference is 1 January. Without an explicit year the updater tries the
calendar year, then the previous year only if dated boundaries or observations
are unavailable. It never substitutes a previous year's boundaries alone.
Network, schema and consistency errors stop the refresh. An explicit year
never falls back. Earlier snapshots require compatible source files, including
dated province attributes and the current registry's region metadata.
The 2025 and 2026 builds were tested on Python 3.12 under Linux.

- [ISTAT register](https://www.istat.it/storage/codici-unita-amministrative/Elenco-comuni-italiani.xlsx)
  and [ANPR](https://www.anagrafenazionale.interno.it/wp-content/uploads/ANPR_archivio_comuni.csv)
  identify active municipalities. Dated ISTAT boundaries provide province
  labels and the COD_UTS to COD_PROV mapping. Regional labels come from the
  current register, so historical names may differ.
- [ISTAT SDMX](https://esploradati.istat.it/SDMXWS/rest/data/22_289/A..JAN.9.TOTAL.99?startPeriod=2026&endPeriod=2026)
  supplies January residents. Only the requested year's observations are
  retained. Missing codes require a complete one-to-one official crosswalk.
  The sum must equal the national observation.
- [Administrative changes](https://www.istat.it/storage/codici-unita-amministrative/Variazioni-amministrative-e-territoriali-dal-1991.zip)
  are filtered to the reference date. Undated rows are included only from
  earlier years. The downloaded archive ended in 2024 during testing.
- See `geo_ita/data_sources/istat_snapshot.json` for the installed year, national
  observation and source URLs. Legacy snapshots infer the year from shape names
  and lack an independently stored national total.

## Interpreting checks

The updater verifies unique codes, boundary coverage and dates, municipality
assignments, positive areas, nonempty polygon geometries and resident totals
for every municipality, province and region. Topological invalidity is reported
under `invalid_geometry_codes`. No boundary repair is applied. Use caution
with polygon overlays for flagged units. The last year in the changes file is
reported separately and does not establish historical completeness.

An optional existing OSM locality CSV is checked for unknown municipality
codes. Rebuild the [locality index](localities.md) after boundary changes.
Code coverage alone cannot detect moved boundaries. OSM and the optional HDX
population grid are outside the ISTAT refresh.

## Publication and recovery

Keep active readers closed while publishing. A directory lock prevents
concurrent refreshes. The candidate is built under `geo_ita/.istat-update/`.
A dry run still requires temporary disk space. Only managed files and the
three Shape folders are replaced. Each successful replacement retains the
previous managed files in a separate backup directory printed in the report.
Backups accumulate until removed manually.

A failed download or validation leaves active files untouched. A replacement
error triggers rollback. File moves are sequential, so power loss or a locked
file during rollback can require manual recovery. Stop writers, preserve
the current directory, inspect the latest backup and copy its data_sources
tree over the corresponding managed paths, replacing whole Shape folders.
After a hard interruption a backup may be partial. Keep untouched files and
rebuild from the intended year when unsure. Remove the empty running lock
directory only after verifying no updater is active. Run the offline check.
Never load pickle files from untrusted sources.
