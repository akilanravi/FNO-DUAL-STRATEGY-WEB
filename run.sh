set -eo pipefail
ROOT=${1:-.}; CACHE=${2:-cache_5y}; MN=${3:-8000}; SM=${4:-30}; SL=${5:-0.4}; TP=${6:-0.7}; export OUT=${7:-results}; mkdir -p $OUT
gcc -O3 -march=native -shared -fPIC acc.c -o acc.so
f(){ python -u combo.py --root $ROOT --cache $CACHE --tag _$1$3 --tf $2 --sl $SL --tp $TP $4 | tail -1 | sed "s/^/$1 $3 /"; }
for x in "A 5,5,5" "B 15,15,5" "C 60,15,5" "D 15,15,15"; do set -- $x; f $1 $2 atr; f $1 $2 s --shuffle; done | tee $OUT/summary.txt
python -u ana.py _Aatr _Batr _Catr _Datr | tee -a $OUT/summary.txt
python -u final.py $MN $SM | tee -a $OUT/summary.txt
