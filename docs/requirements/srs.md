# Software Requirements Specification (SRS)

## 1. Introduction

### 1.1 Purpose

This document specifies the functional and non-functional requirements of the Sales Intelligence System (SIS). It serves as a reference for system development, testing, and evaluation.

### 1.2 System Scope

SIS is a web-based retail sales intelligence application that processes retail transaction data and provides analytical insights through sales analytics, customer segmentation, and product recommendations.

### 1.3 Intended Users

- Business users: review sales performance and customer insights.
- System administrators or operators: manage application execution and data/model artifacts.
- Project evaluators: review analytical outputs and system capabilities.

## 2. Overall Description

### 2.1 Product Perspective

SIS uses a modular architecture consisting of a React frontend, FastAPI backend, data processing modules, and AI/ML services. Analytical datasets and model artifacts are stored as files.

### 2.2 Main System Modules

- Overview Dashboard
- Sales Analytics
- Customer Segmentation
- Product Recommendation
- Backend API and AI/ML integration

### 2.3 Operating Environment

- Frontend: React and Vite
- Backend: Python and FastAPI
- Data processing: Python
- Machine learning: K-Means and FP-Growth
- Development environment: Windows and Python virtual environment

## 3. Functional Requirements

### FR-01: Overview Dashboard

- The system shall display key sales performance indicators.
- The system shall display daily revenue trends.
- The system shall display customer segment summaries.
- The system shall display the availability status of AI/ML modules.

### FR-02: Sales Analytics

- The system shall provide sales overview metrics.
- The system shall display daily and monthly revenue summaries.
- The system shall display sales activity by weekday.
- The system shall provide revenue distribution analysis.

### FR-03: Customer Segmentation

- The system shall use customer recency, frequency, and monetary features for segmentation.
- The system shall assign customers to clusters using the trained K-Means model.
- The system shall display customer counts and percentages for each cluster.
- The system shall display cluster-level RFM profiles.

### FR-04: Product Recommendation

- The system shall provide a searchable product catalog.
- The system shall allow users to select products as recommendation inputs.
- The system shall generate product recommendations using the FP-Growth model.
- The system shall display recommendation confidence, lift, and support values.

### FR-05: Backend API

- The backend shall expose API endpoints for analytics, segmentation, and recommendations.
- The backend shall return structured responses to frontend requests.
- The backend shall provide a health-check endpoint.

## 4. Non-Functional Requirements

### NFR-01: Usability

The frontend shall provide navigable modules and readable visualizations.

### NFR-02: Performance

The application shall process frontend requests through backend API endpoints and provide responses without requiring direct access to model files from the frontend.

### NFR-03: Modularity

The system shall separate frontend components, backend API routers, data processing modules, and AI/ML services.

### NFR-04: Maintainability

Core analytical and machine learning functions shall be organized into separate modules to support maintenance and testing.

### NFR-05: Data Integrity

Analytical outputs shall be derived from processed transaction data and validated datasets. Revenue metrics shall retain their defined calculation scope.

## 5. External Interface Requirements

### 5.1 User Interface

The system shall provide a web-based interface with dashboard navigation, KPI cards, charts, customer segment summaries, and product recommendation controls.

### 5.2 Software Interfaces

- Frontend communicates with the backend through HTTP API requests.
- Backend services use processed datasets and saved model artifacts.
- AI/ML services are accessed through backend integration modules.

## 6. Constraints and Assumptions

- The current implementation uses file-based datasets and model artifacts.
- The available analytical results depend on the supplied retail dataset.
- Customer segmentation uses a trained K-Means model with three RFM features.
- Product recommendation uses an FP-Growth association-rule model.
- Sales forecasting is not currently exposed as an active frontend feature and remains planned.

## 7. Out of Scope

- Real-time integration with a retail point-of-sale system.
- Automated inventory management.
- User authentication and role-based access control, unless implemented in a later development phase.
- Production deployment and cloud infrastructure, unless implemented separately.

## 8. Acceptance Criteria

- The overview dashboard successfully retrieves and displays its required API data.
- Sales analytics displays the available revenue and transaction summaries.
- Customer segmentation displays the four generated customer clusters.
- Product recommendation accepts selected catalog products and returns recommendation results.
- Backend API endpoints respond successfully for the supported application features.

## 9. Document Status

This SRS describes the current implemented scope of SIS. Planned or future capabilities are explicitly distinguished from active features.
