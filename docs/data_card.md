# Data card — Dubai DLD registered sales snapshot

## Summary

- **Unit of observation:** one transaction registered by the Dubai Land Department, as represented by the upstream snapshot.
- **Original source:** Dubai Land Department (DLD), via the dataset release and Dubai Pulse/Dubai Data history described in the upstream card.
- **Snapshot:** pinned upstream repository revision `b677d16f302ae0c262102ebc73b3b1e152830e05`; upstream card says the data extend through 7 December 2026. This is a snapshot, not a streaming feed.
- **Reported source size:** about 1.39 million sales rows and 20 fields in the upstream data dictionary. Verify actual downloaded file and row count for every run.
- **License:** upstream release states CC BY 4.0, subject to its full terms and attribution. No dataset is committed.
- **Primary fields:** registered date, community, registration type (Ready/Off-Plan), property type, usage, room bucket, parking indicator, area (m²), price (AED), transaction ID and quality bitmask.

## Intended study population

The analysis cohort is intentionally narrower than all rows: unique non-empty transaction IDs, non-empty community name, valid non-future registration date, `quality_flags == 0`, `usage_label == Residential`, property type `Unit` or `Villa`, `reg_type_label == Ready`, date on/after 2016-01-01, price above AED 10,000, area 20–1,000 m², room bucket either missing or integer 0–5, and parking either boolean or missing. The area/price bounds are transparent modelling guardrails, not a claim that every excluded record is erroneous. Filter counts are recorded sequentially in `data_quality.json`.

## Exclusions and rationale

- Mortgages, gifts and non-sale procedures are not sale-price labels.
- Off-plan and ready procedures reflect different processes and are not pooled in the first model.
- Land and entire-building sale values do not represent a residential unit's built-up-area price.
- Non-residential units are excluded because `Unit` can include shops, offices and hotel units.
- Upstream quality-flagged records are excluded from the primary cohort; sensitivity analysis should test the consequences of alternative flag policies before operational use.

## Limitations and potential bias

- Missingness in room counts is non-random and more common in older records.
- The snapshot is curated; do not treat source-derived quality flags as ground truth.
- Sales registered in DLD are not every property listing, private agreement, rental or unregistered transfer.
- Transaction-level property attributes are limited: no reliable unit identifier, condition, renovation, floor, view, occupancy or verified built area. Price variation within a community is not explained away by a point prediction.
- Community names are cadastral categories, not necessarily consumer-facing neighborhood labels.
- The eligible sample over-represents areas/property types with more observed sales. It can underperform for rare, newly launched, luxury or atypical assets.
- The target is nominal AED at registration time; inflation, policy changes, financing and market cycles affect comparability across years.
- Repeated units cannot be reliably deduplicated when the underlying source does not disclose a stable unit identifier.

## Sensitive use

Property price estimation can affect housing access, investment, lending and negotiation. Do not use this benchmark for credit underwriting, tenant screening, automated offers, discrimination, or decisions without an accountable human, legal review, transparent recourse and purpose-specific validation. Geography may proxy for protected or socioeconomic status.
