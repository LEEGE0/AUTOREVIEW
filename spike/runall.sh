#!/bin/bash
find /mnt/user-data/uploads/Work26/ -iname '*.dwg' -print0 | xargs -0 -P 4 -n1 /tmp/full/pipe.sh
