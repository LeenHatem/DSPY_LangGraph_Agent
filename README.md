# Retail Analytics Copilot

A local AI agent that answers retail analytics questions using RAG over documents and SQL over the Northwind database.

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Download Northwind database:**
   ```bash
   curl -L -o data/northwind.sqlite https://raw.githubusercontent.com/jpwhite3/northwind-SQLite3/main/dist/northwind.db
   ```

3. **Create lowercase compatibility views (optional):**
   ```bash
   python create_views.py
   ```
   The agent automatically creates these views on startup if they are missing; running the script manually is just a convenience.

## Database Schema

### Canonical Table Names
- **Orders**(OrderID, CustomerID, EmployeeID, OrderDate, ShippedDate, ...)
- **"Order Details"**(OrderID, ProductID, UnitPrice, Quantity, Discount)
- **Products**(ProductID, ProductName, SupplierID, CategoryID, UnitPrice, ...)
- **Customers**(CustomerID, CompanyName, Country, ...)
- **Categories**(CategoryID, CategoryName, ...)
- **Suppliers**(SupplierID, CompanyName, ...)

### Cost of Goods Assumption
Since the Northwind database does not include a `CostOfGoods` field, we assume:
- **CostOfGoods ≈ 0.7 × UnitPrice** (70% of unit price)

This assumption is used when calculating gross margin or profit metrics. Document any variants in your implementation.

### Revenue Calculation
Revenue is calculated as:
```sql
SUM(od.UnitPrice * od.Quantity * (1 - od.Discount))
```
from the "Order Details" table.

## Architecture

The agent uses a hybrid graph-based architecture with the following nodes:

1. **Router** (DSPy classifier): Routes questions to `rag`, `sql`, or `hybrid` pipelines
2. **Retriever**: TF-IDF based retrieval of top-k document chunks with scores
3. **Planner**: Extracts constraints (date ranges, KPI formulas, categories/entities)
4. **NL→SQL** (DSPy): Generates SQLite queries using live schema (PRAGMA)
5. **Executor**: Executes SQL and captures columns, rows, and errors
6. **Synthesizer** (DSPy): Produces typed answers matching format_hint with citations
7. **Repair Loop**: Revises SQL up to 2 times on error or invalid output
8. **Checkpointer/Trace**: Maintains replayable event log

### Graph Design Highlights
- A TF-IDF retriever feeds both the planner (for constraints) and the synthesizer (for citations).
- Dual repair gates catch SQL failures (executor) and output-validation issues (post-synth).
- Confidence blends retrieval coverage, SQL execution health, and row volume, then penalizes repairs.

## DSPy Optimization

| Module  | Metric (held-out router eval set) | Before | After |
|---------|-----------------------------------|--------|-------|
| Router  | Route accuracy (rag/sql/hybrid)   | 0.50   | 0.83  |

BootstrapFewShot fine-tunes the router using the bundled sample questions. If the optimized router underperforms at runtime, the system automatically falls back to the base DSPy module.

### Confidence Calculation
Confidence is calculated using heuristics:
- **Retrieval score coverage**: Average score of retrieved chunks (30% weight)
- **SQL success**: Whether SQL executed successfully (20% weight)
- **Non-empty rows**: Whether query returned results (10% weight)
- **Base confidence**: From synthesizer module (40% weight)
- **Repair penalty**: Down-weighted exponentially per repair (0.9^repair_count)