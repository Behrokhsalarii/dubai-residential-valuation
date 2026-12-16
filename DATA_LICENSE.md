# Data provenance, rights and attribution

## Data used

The download command retrieves the Parquet file `dld_sales_transactions.parquet` from the dataset repository [`dubairealestatedata/dubai-real-estate-sales-transactions`](https://huggingface.co/datasets/dubairealestatedata/dubai-real-estate-sales-transactions), pinned in code to revision `b677d16f302ae0c262102ebc73b3b1e152830e05`. This release states that it is a curated release based on Dubai Land Department open data and is licensed CC BY 4.0. The project does not redistribute the file.

**Required attribution:** Dubai Real Estate Data (dubairealestatedata.com), based on Dubai Land Department open data. Original source: Dubai Land Department, Real Estate Data: <https://dubailand.gov.ae/en/open-data/real-estate-data/>. Dataset release and detailed license: <https://huggingface.co/datasets/dubairealestatedata/dubai-real-estate-sales-transactions>.

This is a third-party processed snapshot, not a direct DLD API response and not an official DLD publication. Refer to DLD for authoritative records. Verify the upstream license, attribution wording, source terms and snapshot status before commercial redistribution or deployment; this repository's MIT license applies to code only and does not override dataset terms.

## Why the project does not bundle the raw data

The upstream dataset is large and independently licensed. The downloader pins a specific revision, records its SHA-256, and saves it locally under `data/raw/`, which is excluded from Git. This avoids accidentally redistributing records and gives each experiment a verifiable data fingerprint.

## Data minimisation

Generated evaluation files contain aggregate subgroup metrics only; the pipeline does not write row-level observed prices or predictions. Transaction identifiers and free-text project/building fields are excluded from model features and reports. Any future row-level prediction logging or export would require a separate necessity, access-control, retention and jurisdiction-specific privacy review.
