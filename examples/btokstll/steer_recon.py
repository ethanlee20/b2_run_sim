#!/usr/bin/env python3
"""Example generator-level basf2 reconstruction for B0 -> K*0 mu+ mu-."""

import argparse

import basf2 as b2
import modularAnalysis as ma
from variables import collections as vc
from variables import utils as vu


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generator-level reconstruction for B0 -> K*0 mu+ mu-."
    )
    parser.add_argument(
        "input_files",
        help="Input mdst path (or comma-separated list of paths).",
    )
    parser.add_argument("output_file", help="Output ROOT ntuple path.")
    return parser.parse_args()


def build_variables() -> list[str]:
    std_vars = (
        vc.deltae_mbc
        + vc.inv_mass
        + vc.mc_truth
        + vc.pid
        + vc.kinematics
        + vc.mc_kinematics
        + [
            "PDG",
            "dr",
            "dz",
            "theta",
            "thetaErr",
            "mcTheta",
            "isSignalAcceptBremsPhotons",
        ]
    )
    kst_vars = vu.create_aliases_for_selected(
        list_of_variables=std_vars,
        decay_string="B0 -> [^K*0 -> K+ pi-] mu+ mu-",
    )
    kpi_vars = vu.create_aliases_for_selected(
        list_of_variables=std_vars,
        decay_string="B0 -> [K*0 -> ^K+ ^pi-] mu+ mu-",
        prefix=["K_p", "pi_m"],
    )
    lep_vars = vu.create_aliases_for_selected(
        list_of_variables=std_vars,
        decay_string="B0 -> [K*0 -> K+ pi-] ^mu+ ^mu-",
        prefix=["mu_p", "mu_m"],
    )
    return std_vars + kst_vars + kpi_vars + lep_vars


def main() -> None:
    args = parse_args()

    path = b2.Path()
    b2.conditions.append_globaltag(ma.getAnalysisGlobaltag())
    ma.inputMdstList(
        filelist=args.input_files.split(","),
        path=path,
        environmentType="default",
    )

    ma.fillParticleListFromMC("K+:gen", cut="", path=path)
    ma.fillParticleListFromMC("pi-:gen", cut="", path=path)
    ma.fillParticleListFromMC("mu+:gen", cut="", path=path)
    ma.reconstructMCDecay(
        "K*0:gen =direct=> K+:gen pi-:gen", cut="", path=path
    )
    ma.reconstructMCDecay(
        "B0:gen =direct=> K*0:gen mu+:gen mu-:gen", cut="", path=path
    )

    ma.variablesToNtuple(
        decayString="B0:gen",
        variables=build_variables(),
        filename=args.output_file,
        treename="gen",
        path=path,
    )
    b2.process(path)
    print(b2.statistics)


if __name__ == "__main__":
    main()
