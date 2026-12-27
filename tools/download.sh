#!/usr/bin/env bash
# Fetch the published FV51MAC1 files, which the CUDA loader reads directly.
set -euo pipefail
umask 022
cache="${N2_CACHE:-$HOME/.cache/neutrino-2}"
mkdir -p "$cache"
cd "$cache"
main=${MODEL_REVISION:-8b242b071c7ff77d34a57c42deb4450d36ce7c27}
draft=${DRAFT_REVISION:-3fe722ca90d186221731f2a438c72f28e44756d3}

get_weight() {
    local repo=$1 rev=$2 name=$3 sha=$4
    if [[ -f "$name" ]]; then
        printf '%s  %s\n' "$sha" "$name" | sha256sum -c -
        return
    fi
    curl -fsSL --retry 4 -C - -o "$name.part" "https://huggingface.co/$repo/resolve/$rev/$name"
    printf '%s  %s.part\n' "$sha" "$name" | sha256sum -c -
    mv "$name.part" "$name"
}
get_weight "${MODEL_ID:-FermionResearch/Neutrino-2}" "$main" tokenizer.json 7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6
get_weight "${DRAFT_ID:-FermionResearch/Neutrino-2-Draft}" "$draft" neutrino-2-draft-mac-v4.weights 3e9c7f4fd60bd39d76e811ddfdb32371c8b693ee0a0947aad8f2c3b00f40ac69
get_weight "${MODEL_ID:-FermionResearch/Neutrino-2}" "$main" neutrino-2-mac.weights 08112f22b4d24b6e71f2ea0b5f7dc01f086deab90045c36d524f78ea3a92e1e2
exit 0
