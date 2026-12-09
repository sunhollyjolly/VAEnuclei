#!/usr/bin/env python3
"""Run the existing VAEnuclei pipeline with explicit input and output paths."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Raw TIFF/ND2 directory")
    parser.add_argument("--output", required=True, type=Path, help="Results directory")
    parser.add_argument("--channels", required=True, help='JSON, e.g. {"nuclear": 0, "CD3": 1}')
    parser.add_argument("--gates", type=Path, help="JSON object of QCGates settings")
    parser.add_argument("--expansion", default="{}", help='Per-channel expansion JSON, e.g. {"CD3": 10}')
    parser.add_argument("--model", help="Custom StarDist model directory")
    parser.add_argument("--debug", action="store_true", help="Display QC plots")
    args = parser.parse_args()
    input_dir, output_dir = args.input.resolve(), args.output.resolve()
    if not input_dir.is_dir():
        parser.error("--input must be an existing directory")
    if output_dir == input_dir or input_dir in output_dir.parents:
        parser.error("--output must be outside --input")
    try:
        channels = json.loads(args.channels)
        expansion = json.loads(args.expansion)
        gate_values = json.loads(args.gates.read_text()) if args.gates else {}
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if not isinstance(channels, dict) or "nuclear" not in channels:
        parser.error("--channels must be an object containing nuclear")
    if any(type(v) is not int or v < 0 for v in channels.values()):
        parser.error("channel indices must be nonnegative integers")
    if not isinstance(expansion, dict) or any(type(v) is not int or v < 0 for v in expansion.values()):
        parser.error("--expansion must map channel names to nonnegative integer radii")
    if not isinstance(gate_values, dict):
        parser.error("--gates must contain a JSON object")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.segmentation.segmentation import QCGates
    from src.segmentation.seg_pipeline_main import run_segmentation_pipeline

    run_segmentation_pipeline(
        folder_path=str(input_dir),
        results_root=str(output_dir),
        channel_mapping=channels,
        per_channel_expansion=expansion,
        gates=QCGates(**gate_values),
        model_path=args.model,
        debug=args.debug,
    )


if __name__ == "__main__":
    main()
