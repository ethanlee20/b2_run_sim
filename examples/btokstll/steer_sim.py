#!/usr/bin/env python3
"""Example generator-level basf2 simulation for B0 -> K*0 mu+ mu-."""

import argparse
import os

import basf2 as b2
import mdst


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generator-level simulation for B0 -> K*0 mu+ mu-."
    )
    parser.add_argument("dec_file", help="EvtGen user decay file path.")
    parser.add_argument("output_file", help="Output mdst ROOT file path.")
    parser.add_argument(
        "num_events", type=int, help="Number of events to generate."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    seed = os.environ.get("B2_RUN_SIM_SEED")
    if seed is not None:
        b2.set_random_seed(int(seed))

    b2.conditions.prepend_globaltag("mc_production_MC15ri_a")

    path = b2.Path()
    path.add_module(
        "EventInfoSetter", expList=1003, runList=0, evtNumList=args.num_events
    )
    path.add_module("EvtGenInput", userDECFile=b2.find_file(args.dec_file))
    mdst.add_mdst_output(path=path, filename=args.output_file)

    b2.process(path)
    print(b2.statistics)


if __name__ == "__main__":
    main()
