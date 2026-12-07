#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

fetch_commit() {
    local destination="$1"
    local repository="$2"
    local revision="$3"
    git init --quiet "$destination"
    if ! git -C "$destination" cat-file -e "${revision}^{commit}" 2>/dev/null; then
        git -C "$destination" fetch --quiet --depth 1 "$repository" "$revision"
    fi
    git -C "$destination" checkout --quiet --detach "$revision"
}

fetch_commit env/SABR https://github.com/luopeng69131/SABR.git 7d05f2ee48d2c927da1bc046995472a92a377d9c
fetch_commit env/SABR/ABRBench https://github.com/luopeng69131/ABRBench.git 92b38b11af616231191a0a95cc30a54a2ec878f8

# Initialize SABR's default log directory before concurrent imports.
mkdir -p env/SABR/test_results/FCC-18
