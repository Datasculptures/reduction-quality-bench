"""Command-line interface for RQB."""

from __future__ import annotations

import argparse
import sys

from rqb.api import compare, evaluate, report
from rqb.validation import ValidationError, load_array, validate_file_size, validate_input_path


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="rqb",
        description="Reduction Quality Bench -- quality reports for dimensionality reduction.",
    )
    p.add_argument("--high", required=True, help="Path to high-D data (.npy, .csv, .tsv).")
    # Single mode
    p.add_argument("--low", default=None, help="Path to low-D projection (single mode).")
    p.add_argument("--method", default="", help="Name of the reduction method (single mode).")
    # Comparison mode
    p.add_argument("--low-a", dest="low_a", default=None,
                   help="Path to first low-D projection (comparison mode).")
    p.add_argument("--low-b", dest="low_b", default=None,
                   help="Path to second low-D projection (comparison mode).")
    p.add_argument("--method-a", dest="method_a", default="",
                   help="Name of method A (comparison mode).")
    p.add_argument("--method-b", dest="method_b", default="",
                   help="Name of method B (comparison mode).")
    # Shared
    p.add_argument("--output", default=".", help="Output directory (default: current dir).")
    p.add_argument("--k", type=int, default=10, help="Neighbourhood size (default: 10).")
    p.add_argument("--labels", default=None, help="Path to labels file (.npy, .csv).")
    p.add_argument("--max-rows", type=int, default=50_000, help="Max data points (default: 50000).")
    p.add_argument(
        "--format", dest="fmt", default="both", choices=["html", "json", "both"],
        help="Output format (default: both).",
    )
    p.add_argument("--no-sensitivity", action="store_true", help="Skip k-sensitivity analysis.")
    p.add_argument("--quiet", action="store_true", help="Suppress console output.")
    return p


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        # Validate mode selection
        comparison_mode = bool(args.low_a or args.low_b)
        if comparison_mode and args.low:
            print("Error: --low cannot be combined with --low-a/--low-b.", file=sys.stderr)
            return 1
        if comparison_mode and not (args.low_a and args.low_b):
            print("Error: comparison mode requires both --low-a and --low-b.", file=sys.stderr)
            return 1
        if not comparison_mode and not args.low:
            print(
                "Error: provide --low (single mode) or both --low-a and --low-b (comparison mode).",
                file=sys.stderr,
            )
            return 1

        high_path = validate_input_path(args.high)
        validate_file_size(high_path)
        x_high = load_array(high_path)

        labels = None
        if args.labels:
            labels_path = validate_input_path(args.labels)
            labels_arr = load_array(labels_path)
            labels = labels_arr.ravel()

        if comparison_mode:
            low_a_path = validate_input_path(args.low_a)
            validate_file_size(low_a_path)
            low_b_path = validate_input_path(args.low_b)
            validate_file_size(low_b_path)
            x_low_a = load_array(low_a_path)
            x_low_b = load_array(low_b_path)

            results = compare(
                x_high, x_low_a, x_low_b,
                k=args.k,
                labels=labels,
                method_a=args.method_a,
                method_b=args.method_b,
                max_rows=args.max_rows,
                run_sensitivity=not args.no_sensitivity,
            )
        else:
            low_path = validate_input_path(args.low)
            validate_file_size(low_path)
            x_low = load_array(low_path)

            results = evaluate(
                x_high, x_low,
                k=args.k,
                labels=labels,
                method=args.method,
                max_rows=args.max_rows,
                run_sensitivity=not args.no_sensitivity,
            )

        paths = report(results, output_dir=args.output, fmt=args.fmt)

        if not args.quiet:
            if comparison_mode:
                la = args.method_a or "A"
                lb = args.method_b or "B"
                print(f"\n  RQB Comparison: {la} vs {lb}")
                print("  " + "-" * 52)
                print(f"  {'Metric':>25s}  {'A':>8s}  {'B':>8s}  {'Delta':>8s}")
                print("  " + "-" * 52)
                for name in results["result_a"]["metrics"]:
                    if name in results["result_b"]["metrics"]:
                        va = results["result_a"]["metrics"][name]
                        vb = results["result_b"]["metrics"][name]
                        d = results["delta"][name]
                        print(f"  {name:>25s}  {va:8.4f}  {vb:8.4f}  {d:+8.4f}")
            else:
                print("\n  RQB Report")
                print("  " + "-" * 40)
                for name, val in results["metrics"].items():
                    if name == "normalised_stress":
                        indicator = "ok" if val < 0.2 else ("~" if val < 0.5 else "!!")
                    else:
                        indicator = "ok" if val >= 0.8 else ("~" if val >= 0.5 else "!!")
                    print(f"  {name:>25s}  {val:8.4f}  {indicator}")
            print("  " + "-" * 40)
            for p in paths:
                print(f"  Written: {p}")
            print()

    except ValidationError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    sys.exit(main())
