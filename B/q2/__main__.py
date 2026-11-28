"""CLI for the plan2 implementation."""
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["audit", "validate", "run", "verify", "report"])
    parser.add_argument("--phase", choices=["development", "confirmation"])
    parser.add_argument("--split", default="leave-one-heat-out", choices=["leave-one-heat-out"])
    parser.add_argument("--manifest")
    parser.add_argument("--config")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if args.action == "audit":
        from .audit import audit
        audit()
    elif args.action == "validate":
        from .validation import develop, confirm
        if args.phase == "development":
            develop()
        elif args.phase == "confirmation" and args.manifest:
            confirm(args.manifest)
        else:
            parser.error("validate requires --phase; confirmation also requires --manifest")
    else:
        from .pipeline import run, verify, report
        if args.action == "run":
            if not args.all or not args.config:
                parser.error("run requires --all and a frozen --config")
            run(args.config)
        elif args.action == "verify":
            verify()
        else:
            report()


if __name__ == "__main__":
    main()
