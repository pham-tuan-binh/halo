"""Find the shard (and row) of a VLM row map that raises in Arrow: maps each contiguous shard of the saved split on its
own (Halo's own row processor and pinned features), reporting failures with their traceback.

    sudo docker exec -w /workspace abc-halo python abc-halo/experiments/gemma-v6e/diag_map.py <split dir> [shards]
"""
import sys
import traceback
from multiprocessing import Pool

import datasets

from halo.data.pipeline.vlm_rows import _VLM_SIGNATURE_COLUMNS, build_vlm_row_processor, vlm_map_features

SPLIT, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 208


def one(i):
    ds = datasets.load_from_disk(SPLIT)["train"]
    sh = ds.shard(N, i, contiguous=True)
    dropped = sorted(set(sh.column_names) - set(_VLM_SIGNATURE_COLUMNS))
    passed = {c: sh.features[c] for c in sh.column_names if c not in dropped}
    try:
        sh.map(build_vlm_row_processor("messages"), remove_columns=dropped,
               features=datasets.Features({**passed, **vlm_map_features()}), keep_in_memory=True)
        return None
    except Exception:
        return i, len(sh), traceback.format_exc()[-3000:]


if __name__ == "__main__":
    with Pool(100) as p:
        for r in p.imap_unordered(one, range(N)):
            if r:
                print("FAILED shard", r[0], "rows", r[1], "\n", r[2], flush=True)
    print("diag_done")
