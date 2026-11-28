import argparse
import sys

from .io import ROOT, read_config
from .pipeline import audit_all, run, verify_saved


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Problem B Q1 offline spectrum pipeline")
    parser.add_argument("command", choices=["audit", "run", "validate", "verify", "report"])
    parser.add_argument("--config", default="B/q1/config.json")
    parser.add_argument("--heat")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--reuse-development", action="store_true",
                        help="Replay-check and reuse the same unchanged development experiment table")
    parser.add_argument("--split", default="leave-one-heat-out", choices=["leave-one-heat-out"])
    args = parser.parse_args()
    config = read_config(ROOT/args.config)
    if args.command == "audit":
        audit_all(config)
    elif args.command == "run":
        if bool(args.heat) == bool(args.all):
            parser.error("run requires exactly one of --heat HEAT or --all")
        run(config, args.heat, not args.no_plots)
    elif args.command == "verify":
        if bool(args.heat) == bool(args.all):
            parser.error("verify requires exactly one of --heat HEAT or --all")
        verify_saved(config, args.heat)
    elif args.command == "validate":
        from .validate import validate
        validate(config, args.reuse_development)
    else:
        from .report import report
        report(config)


if __name__ == "__main__":
    main()
