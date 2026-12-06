# SIS - System Architecture

## 1. System Overview

Sales Intelligence System (SIS) is a web-based retail analytics application built using a modular architecture. It combines transaction data processing, analytical services, and machine learning models to provide sales insights, customer segmentation, and product recommendations.

## 2. Technology Stack

| Layer | Technology |
|---|---|
| Frontend | React, Vite, Tailwind CSS, Recharts |
| Backend | Python, FastAPI |
| Data Processing | Python, Pandas |
| Customer Segmentation | K-Means |
| Product Recommendation | FP-Growth |
| Data Storage | CSV datasets and serialized model artifacts |

## 3. System Architecture Diagram

`mermaid
flowchart TB
    U[Business User]
    subgraph FE[Frontend - React]
        O[Overview Dashboard]
        S[Sales Analytics]
        C[Customer Segmentation]
        R[Product Recommendation]
    end
    subgraph BE[Backend - FastAPI]
        API[REST API]
        A[Analytics Router]
        SG[Segmentation Router]
        RC[Recommendation Router]
        INT[AI Integration]
    end
    subgraph SERVICES[Data and AI Services]
        DP[Data Processing Modules]
        KM[K-Means Service]
        FP[FP-Growth Service]
        DS[(Processed CSV Datasets)]
        MA[(Model Artifacts)]
    end
    U --> FE
    FE --> API
    API --> A
    API --> SG
    API --> RC
    A --> DS
    SG --> INT
    RC --> INT
    INT --> KM
    INT --> FP
    DP --> DS
    KM --> MA
    FP --> MA
`"
"


`mermaid
flowchart TD
    RAW[Raw Retail Dataset]
    PRE[Data Validation and Preprocessing]
    PROC[Processed Transaction Dataset]
    EDA[Exploratory Data Analysis]
    RFM[Customer RFM Metrics]
    SCORE[RFM Scoring]
    SEG[K-Means Customer Segmentation]
    ASSIGN[Customer Segment Assignments]
    PROFILE[Customer Segment Profiles]
    BASKET[Transaction Basket Preparation]
    FPG[FP-Growth Recommendation Model]
    CATALOG[Product Catalog]
    ANALYTICS[Sales Analytics Outputs]
    DASH[Frontend Dashboard]
    RECO[Product Recommendations]
    RAW --> PRE --> PROC
    PROC --> EDA
    PROC --> RFM --> SCORE
    RFM --> SEG
    SEG --> ASSIGN
    SEG --> PROFILE
    PROC --> BASKET --> FPG
    PROC --> CATALOG
    PROC --> ANALYTICS
    ANALYTICS --> DASH
    ASSIGN --> DASH
    PROFILE --> DASH
    CATALOG --> DASH
    FPG --> RECO --> DASH
`"
"


- Overview: summarizes sales performance and AI/ML module status.
- Sales Analytics: presents revenue trends, transaction summaries, and sales distributions.
- Customer Segmentation: presents customer cluster distributions and RFM profiles.
- Product Recommendation: allows product selection and displays FP-Growth recommendations.

## 6. Backend Components

- Analytics API: provides aggregated sales metrics and revenue summaries.
- Customer Segmentation API: provides cluster profiles, distributions, and model overview.
- Recommendation API: provides product catalog search and recommendation inference.
- AI Integration: connects backend requests to the relevant machine learning services.

## 7. Architectural Notes

- SIS follows a modular monolith approach. The frontend and backend are separate applications, while backend capabilities are organized into modules.
- Data exchange between frontend and backend uses HTTP API requests.
- Analytical datasets and trained models are stored as files.
- The current frontend actively exposes analytics, segmentation, and recommendation features.
- Forecasting exists in the backend codebase but is not yet an active frontend feature.

## 8. Architecture Scope

This document describes the current implementation. It does not imply the existence of a relational database, distributed microservices, real-time POS integration, or production deployment.
