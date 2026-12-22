#!/usr/bin/env bash
# Set up an official Belle II CVMFS basf2 release (includes BTOSLLNPR).
# Usage: source setup.bash [release-name]
# Note: For `b2-run-sim gate init`, pass `--b2-release release-11-00-01` directly.

B2_RELEASE="${1:-release-11-00-01}"
source /cvmfs/belle.cern.ch/tools/b2setup "$B2_RELEASE" </dev/null
