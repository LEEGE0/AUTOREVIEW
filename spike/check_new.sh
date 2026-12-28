#!/bin/bash
# review one new drawing: check_new.sh "<month folder>/<group folder>/<drawing>.dwg" <outdir>   (needs the learned data in /tmp/full)
set -e; f="$1"; n=$(echo "$f" | md5sum | cut -c1-12); W=/tmp/one_$n; cd /tmp/full; cp index.txt /tmp/index.bak; bash p.sh "$f"; cp /tmp/index.bak index.txt
python3 one.py $n "$f" $W; cd $W; for d in out prim ins; do ln -sfn /tmp/full/$d $d; done; cp /tmp/full/res/dcls.pkl res/
python3 /tmp/full/one2.py $n; python3 /tmp/full/report1.py $n "$2"
