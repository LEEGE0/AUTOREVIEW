#!/bin/bash
f="$1"; n=$(echo "$f" | md5sum | cut -c1-12)
[ -s /tmp/full/prim/$n.pkl ] && exit 0
timeout 900 /tmp/lrd/libredwg-0.13.3/programs/dwgread -O JSON -o /tmp/full/js/$n.json "$f" >/dev/null 2>&1
timeout 900 python3 /tmp/full/ext2.py $n >/dev/null 2>&1
rm -f /tmp/full/js/$n.json
