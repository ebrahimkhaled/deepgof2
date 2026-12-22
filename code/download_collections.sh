#!/usr/bin/env bash
# download_collections.sh -- download the public data collections that give the real covariates.
# Usage: bash download_collections.sh <folder>
#   Rdatasets   the csv files of github.com/vincentarelbundock/Rdatasets (commit of 15 June 2026)
#   PMLB        every data set of github.com/EpistasisLab/pmlb as <name>.tsv.gz (commit of 25 February 2025)
set -u
D=$1; mkdir -p "$D/pmlb"; cd "$D" || exit 1
# fetch <folder> <address> <commit>: this commit only, without the large files
fetch() { mkdir -p "$1" && git -C "$1" init -q && git -C "$1" fetch -q --depth 1 "$2" "$3" && GIT_LFS_SKIP_SMUDGE=1 git -C "$1" checkout -q FETCH_HEAD; }
[ -d Rdatasets/csv ] || fetch Rdatasets https://github.com/vincentarelbundock/Rdatasets.git 1dcc2bf5f955cc1224a3e1307256e1fe86b68dae || exit 1
git -C Rdatasets rev-parse HEAD > COMMIT_Rdatasets.txt
[ -d pmlb_repo/datasets ] || fetch pmlb_repo https://github.com/EpistasisLab/pmlb.git 7c1f4bdc00136dc2e55c87fa6b8ba6e8af6d1a68 || exit 1
git -C pmlb_repo rev-parse HEAD > COMMIT_pmlb.txt
H=$(cat COMMIT_pmlb.txt)
ls pmlb_repo/datasets | while read -r n; do
  [ -s "pmlb/$n.tsv.gz" ] || echo "https://github.com/EpistasisLab/pmlb/raw/$H/datasets/$n/$n.tsv.gz $n"
done > todo.txt
xargs -a todo.txt -P 12 -L 1 sh -c 'curl -sSL --retry 4 --max-filesize 60000000 -o "pmlb/$1.part" "$0" && gzip -t "pmlb/$1.part" 2> /dev/null && mv "pmlb/$1.part" "pmlb/$1.tsv.gz" || { rm -f "pmlb/$1.part"; echo "not fetched: $1"; }'
echo "Rdatasets $(find Rdatasets/csv -name '*.csv' | wc -l) files, $(cat COMMIT_Rdatasets.txt); PMLB $(ls pmlb | wc -l) files, $H"
