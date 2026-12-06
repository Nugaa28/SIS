# SIS - Logical Data Model

## 1. Overview

SIS uses a file-based data pipeline. Transaction data is processed into analytical datasets and consumed by analytics and AI/ML services. No relational database is assumed in this model.

## 2. Data Sources

| Dataset | Location | Description |
|---|---|---|
| Raw Retail Data | data/raw/Online Retail.xlsx | Original transaction dataset |
| Processed Transactions | data/processed/processed_transactions_v3.csv | Transaction-level records with validation flags and revenue calculations |

## 3. Customer Analytics Data

| Dataset | Rows | Columns | Purpose |
|---|---:|---:|---|
| customer_rfm_metrics.csv | 4,285 | 11 | Customer-level RFM and behavioral metrics |
| customer_rfm_scored.csv | 4,285 | 16 | RFM metrics with R, F, M and combined scores |
| customer_segment_assignments.csv | 4,285 | 5 | Customer RFM features and assigned cluster |
| customer_segment_profiles.csv | 4 | 6 | Aggregate statistics for each customer cluster |

## 4. Customer RFM Metrics

Primary identifier: CustomerID.

Core segmentation features:
- recency: days since the customer's last purchase
- frequency: purchase frequency
- monetary: customer monetary value

Additional metrics include first_purchase_date, last_purchase_date, average_order_value, total_quantity, sales_lines, active_sales_days, and customer_lifetime_days.

## 5. Segmentation Data Flow

`	ext
Raw Retail Transactions
        |
        v
Processed Transactions
        |
        v
Customer RFM Metrics
        |
        +------> Customer RFM Scoring
        |
        v
K-Means Segmentation
        |
        +------> Customer Segment Assignments
        |
        +------> Customer Segment Profiles
`"
"


Customer Segment Assignments contains CustomerID, recency, frequency, monetary, and cluster.

Customer Segment Profiles contains cluster, customer_count, recency_median, frequency_median, monetary_median, and customer_percentage.

## 7. Notes and Limitations

- The segmentation model uses recency, frequency, and monetary as its core input features.
- RFM scoring is a separate analytical output and should not be confused with the K-Means cluster assignment.
- CSV files represent analytical datasets and model outputs, not relational database tables.
- Relationships between datasets are logical data lineage relationships, not enforced database foreign keys.
