"""One-off: convert data/raw/datashare.csv (3.8 GB) to a float32 parquet (chunked read).

Output data/raw/datashare.parquet keeps the original columns; nothing else changes.
"""

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from gkx import paths

src = paths.RAW / "datashare.csv"
dst = paths.RAW / "datashare.parquet"
writer, n = None, 0
for chunk in pd.read_csv(src, chunksize=500_000):
    for c in chunk.columns:
        if c not in ("permno", "DATE"):
            chunk[c] = chunk[c].astype("float32")
    chunk["permno"] = chunk["permno"].astype("int32")
    chunk["DATE"] = chunk["DATE"].astype("int32")
    t = pa.Table.from_pandas(chunk, preserve_index=False)
    if writer is None:
        writer = pq.ParquetWriter(dst, t.schema, compression="zstd")
    writer.write_table(t)
    n += len(chunk)
    print(n, flush=True)
writer.close()
print("done", n, dst.stat().st_size / 1e9, "GB")
