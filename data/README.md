# data/

Raw and derived data — both subdirs are gitignored.

## raw/

Drop FIT / GPX / TCX files here, one ride per file. The download scripts also stage external corpora here (e.g. `raw/goldencheetah/<rider>/<ride>.fit`).

## processed/

Parquet snapshots produced by the data pipeline. Convention:

- `processed/rides.parquet` — concatenated per-second records, partitioned by `rider_id` / `ride_id`.
- `processed/segments.parquet` — OSM-aligned segment table (one row per segment × ride pass).
- `processed/posterior/<rider_id>.nc` — NetCDF posterior samples from NumPyro.

Don't commit any of this. CI fixtures live next to the tests they support.
