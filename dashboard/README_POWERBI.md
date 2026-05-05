# 📊 Power BI Integration Guide — Hotel Price Prediction

## Step 1: Connect CSV Files

1. Open **Power BI Desktop**
2. Click **Home → Get Data → Text/CSV**
3. Import these two files:
   - `exports/predictions.csv`
   - `exports/segments.csv`
4. Click **Transform Data** → ensure column types are correct:
   - `predicted_price` → Decimal Number
   - `price_category` → Text
   - `segment` → Text

---

## Step 2: Build These Visuals

### 📌 Page 1 — Executive Overview

| Visual | Type | Columns |
|--------|------|---------|
| Total Hotels | Card | COUNT(predicted_price) |
| Average Price | Card | AVERAGE(predicted_price) |
| Premium % | Card | DAX formula below |
| Price Category | Donut Chart | price_category (legend), COUNT (values) |
| Price Distribution | Histogram | predicted_price |

**DAX — Premium %:**
```dax
Premium % = 
DIVIDE(
    COUNTROWS(FILTER(predictions, predictions[price_category] = "Premium")),
    COUNTROWS(predictions)
) * 100
```

---

### 📌 Page 2 — Predictions Detail

| Visual | Type | Columns |
|--------|------|---------|
| Predictions Table | Table | All columns |
| Slicer | Slicer | price_category |
| Avg Price by Category | Bar Chart | price_category (axis), predicted_price (avg values) |

---

### 📌 Page 3 — Segment Analysis

| Visual | Type | Columns |
|--------|------|---------|
| Segment Distribution | Pie Chart | segment (legend), COUNT (values) |
| Avg Price by Segment | Clustered Bar | segment (axis), predicted_price (avg values) |
| Segment Scatter | Scatter Chart | Any numeric X/Y axis, segment as legend |

---

### 📌 Page 4 — Pricing Strategies

| Visual | Type | Columns |
|--------|------|---------|
| Strategy Breakdown | Bar Chart | pricing_strategy (axis), COUNT (values) |
| Strategy by Category | Stacked Bar | price_category + pricing_strategy |

---

## Step 3: Relationships (if multiple tables)

Link `predictions[hotel_id]` → `segments[hotel_id]` (if present)

---

## Step 4: Publish

1. Click **Publish → Power BI Service**
2. Share dashboard link with stakeholders
3. Set **scheduled refresh** on the CSV source for live updates

---

## Tips
- Use **Conditional Formatting** on the table: color `price_category` green/yellow/red
- Add **slicers** for all categorical columns to make it interactive
- Use **Bookmarks** to toggle between different views
