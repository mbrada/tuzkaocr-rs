#!/usr/bin/env bash
# Stáhne modely TuzkaOCR z připnutého upstream commitu do ./models a ověří SHA-256.
#
#   tools/fetch_models.sh                 # stáhne z GitHubu
#   tools/fetch_models.sh --from DIR      # zkopíruje z lokálního checkoutu (DIR/tuzkaocr/models)
#
# Modely jsou pod licencí CC BY-NC-SA 4.0 (jen nekomerční použití), proto nejsou v repozitáři.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
commit="$(cut -d' ' -f1 "$root/tools/upstream.txt")"
dest="${TUZKA_MODELS_DIR:-$root/models}"
from=""
if [[ "${1:-}" == "--from" ]]; then
    from="${2:?chybí cesta za --from}/tuzkaocr/models"
fi

declare -A sha=(
    [dec-B-v1k.onnx]=2367f49526ef30ccd133246ce9cf5f4c83baa7c87f561eec8355a41b437daca9
    [dec-B-v2h.onnx]=370ecdaa5b39d739c310812b06ef115ca256d82cd17c4f89ba103085b654609c
    [dec-B-v2.onnx]=4c5d1f966f081c0eabc69aed66ec481222697b46d1ab922432cbec560cd20f18
    [orient-A.onnx]=39540627525cb3631770b5a01bf7942390b7b6535fdef1f0a7a441f50ef315c3
    [rec-E-v4k7.onnx]=177aac5f0f5feffc51e1c67d22f79f9c7edb96adc1a7ed2d6782919d047db145
    [rec-E-v7.onnx]=9fe86ced3a9f136fac7c2aa947d78711e1305a931d9780276fbb3eb451add95a
    [rec-I-v2.onnx]=3d8f6b771fd86618116f78286095bb3dca97095382fa5ee5e281244aae99e91a
    [rec-I-v2.style.onnx]=3c90de7b5ae846b25cf5293ab7e858c52c6185184e614ab375920274308ad06e
    [role-H5.onnx]=06ecb3964f4ca23cf60dd3a6804f5f787c7518802d76d1285c148041d310698b
    [lang-A-v1.npz]=86fa63c91cc2ea096a22674da1641b95f60fa702a195cae96899cff10b3b7c0c
    [vocab.json]=ca5323483ade9e5301fd04036cd487e7b2b8e3241a76a4487dfc3b4234dfcc9f
    [LICENSE]=aa331efe1116a2e30df80a6866a4e7105090c706b0274c5c69bc7009a9655c12
)

mkdir -p "$dest"
for name in "${!sha[@]}"; do
    target="$dest/$name"
    if [[ -f "$target" ]] && echo "${sha[$name]}  $target" | sha256sum -c --status; then
        continue
    fi
    if [[ -n "$from" ]]; then
        cp "$from/$name" "$target.part"
    else
        curl -fsSL -o "$target.part" \
            "https://raw.githubusercontent.com/moravianlibrary/TuzkaOCR/$commit/tuzkaocr/models/$name"
    fi
    if ! echo "${sha[$name]}  $target.part" | sha256sum -c --status; then
        rm -f "$target.part"
        echo "chyba: nesedí SHA-256 pro $name" >&2
        exit 1
    fi
    mv "$target.part" "$target"
    echo "$name"
done
echo "modely jsou v $dest"
