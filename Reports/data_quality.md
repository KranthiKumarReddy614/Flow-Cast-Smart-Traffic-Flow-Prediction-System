# FlowCast Northline Corridor — Data Quality Report

## Summary of Cleaning Actions
- **Raw traffic rows ingested:** 178,468
- **Duplicate `(road_id, timestamp)` rows removed:** 1,767
- **Negative `traffic_volume` outliers repaired:** 239
- **Impossible `avg_speed` (>200 km/h) repaired:** 236
- **Impossible `occupancy` (>100%) repaired:** 229
- **Blank `congestion_level` rows derived via V/C ratio:** 26,624
- **Final merged rows:** 176,701