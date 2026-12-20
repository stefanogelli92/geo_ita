"""Install or verify one local ISTAT snapshot."""
import argparse
import json
import logging


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, help="Require a specific 1 January snapshot")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Check installed data offline")
    modes.add_argument("--dry-run", action="store_true", help="Download and check without installing")
    parser.add_argument("--system-certs", action="store_true", help="Use the optional truststore package")
    postal = parser.add_mutually_exclusive_group()
    postal.add_argument("--with-cap", action="store_true", help="Also update or check the postal reference")
    postal.add_argument("--cap-only", action="store_true", help="Only update or check the postal reference")
    parser.add_argument("--cap-file", help="Use a local Garda ZIP instead of downloading")
    args = parser.parse_args()
    if args.cap_file and (args.check or not (args.cap_only or args.with_cap)):
        parser.error("--cap-file requires --cap-only or --with-cap and cannot be used with --check")
    if args.cap_only and args.year is not None:
        parser.error("--year only applies to ISTAT")
    if args.check and args.year is not None:
        parser.error("--check inspects the installed snapshot, omit --year")
    if args.system_certs:
        try:
            import truststore
        except ImportError:
            parser.error("Install truststore with python -m pip install truststore")
        truststore.inject_into_ssl()
    from geo_ita.data import update_data_istat, validate_data_istat
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    report = {}
    if not args.cap_only:
        report = validate_data_istat() if args.check else update_data_istat(args.year, dry_run=args.dry_run)
    if args.cap_only or args.with_cap:
        from geo_ita.src._postal_update import update_cap
        report["postal"] = update_cap(archive=args.cap_file, dry_run=args.dry_run, check=args.check)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
