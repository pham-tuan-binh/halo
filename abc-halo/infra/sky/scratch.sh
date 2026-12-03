#!/usr/bin/env bash
# Print the scratch directory: $HALO_SCRATCH, else the largest non-root local volume with > 20 GB free
# (CLAUDE.md's preflight filter), else ~/scratch on the boot disk.
set -euo pipefail
if [ -n "${HALO_SCRATCH:-}" ]; then echo "$HALO_SCRATCH"; exit 0; fi
D=$(findmnt -rbno TARGET,AVAIL,FSTYPE | awk '$1!="/" && $3!~/tmpfs|overlay|squashfs|nfs|fuse|autofs/ && $2+0>20e9{print $2,$1}' \
    | sort -rn | head -1 | awk '{print $2}')
if [ -n "$D" ] && [ -w "$D" ]; then echo "$D/abc-scratch"; else echo "$HOME/scratch"; fi
