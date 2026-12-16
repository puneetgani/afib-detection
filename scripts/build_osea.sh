#!/usr/bin/env bash
# Clone newOseaClassifier (GPL-2, not vendored) into reference/ and build a local stdin driver binary.
# Usage: bash scripts/build_osea.sh   -> produces tools/osea/osea_new and tools/osea/osea_orig
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REF="$ROOT/reference/newOseaClassifier"
OUT="$ROOT/tools/osea"
if [ ! -d "$REF" ]; then
  git clone --depth 1 https://github.com/ruipimenta/newOseaClassifier "$REF"
fi
rm -rf "$OUT" && mkdir -p "$OUT/src" "$OUT/inc/wfdb"
# normalise CR / CRLF line endings into a scratch copy
for f in "$REF"/*.c "$REF"/*.h; do tr '\r' '\n' < "$f" > "$OUT/src/$(basename "$f")"; done
# stub headers: Borland <mem.h> and the WFDB beat-code constants (values as defined by WFDB ecgcodes.h)
echo '#include <string.h>' > "$OUT/inc/mem.h"
cat > "$OUT/inc/wfdb/ecgcodes.h" <<'EOF'
#define NOTQRS 0
#define NORMAL 1
#define LBBB 2
#define RBBB 3
#define ABERR 4
#define PVC 5
#define FUSION 6
#define NPC 7
#define APC 8
#define SVPB 9
#define VESC 10
#define NESC 11
#define PACE 12
#define UNKNOWN 13
#define NOISE 14
#define ARFCT 16
#define STCH 18
#define TCH 19
#define SYSTOLE 20
#define DIASTOLE 21
#define NOTE 22
#define MEASURE 23
#define PWAVE 24
#define BBB 25
#define PACESP 26
#define TWAVE 27
#define RHYTHM 28
#define UWAVE 29
#define LEARN 30
#define FLWAV 31
#define VFON 32
#define VFOFF 33
#define AESC 34
#define SVESC 35
#define LINK 36
#define NAPC 37
#define PFUS 38
#define WFON 39
#define PQ WFON
#define WFOFF 40
#define JPT WFOFF
#define RONT 41
#define ACMAX 49
EOF
cp "$ROOT/tools_src/osea_driver.c" "$OUT/src/"
cd "$OUT/src"
CF="-O2 -w -I$OUT/inc"
COMMON="bdac.c rythmchk.c noisechk.c postclas.c qrsfilt.c qrsdet.c osea_driver.c"
gcc $CF $COMMON newclassify.c newmatch.c newanalbeat.c -o "$OUT/osea_new" -lm
gcc $CF $COMMON classify.c match.c analbeat.c -o "$OUT/osea_orig" -lm
echo "built: $OUT/osea_new $OUT/osea_orig"
