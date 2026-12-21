# Ride-Hailing Trip Cancellation & Surge Pricing Analysis (Python)

Data analysis project on 5,000 ride-hailing trip requests (Sep–Nov 2026, 6 Indian cities) using **NumPy, Pandas and Matplotlib**.

> **Note:** The dataset is synthetic (generated with realistic patterns). It is not real Ola / Uber data.

## Business problem
Cancelled trips and "no driver found" requests cost a ride-hailing company revenue and customers. This project cleans a messy trip dataset and finds **when, where and why** trips fail, and what to do about it.

## Dataset
`ride_hailing_trips_raw.csv` (5,000 rows, 18 columns): trip time, city, pickup zone, vehicle type, distance, surge multiplier, quoted fare, payment mode, weather, customer type, promo, driver ID, driver ETA (wait time), trip status, cancellation reason, trip duration and driver rating.

The raw file is deliberately messy: duplicates, inconsistent city and payment spellings, missing values and impossible values (e.g. 310 km city rides, 15x surge, negative fares).

## What I did
1. **Data quality checks:** missing values, duplicates, inconsistent text, outliers (NumPy IQR rule vs business rules)
2. **Data cleaning:** 5,000 → 4,869 rows (removed 60 duplicates, 49 rows with missing distance and 22 impossible values; standardised text; filled missing wait time with the city and vehicle median)
3. **Feature engineering:** hour, peak-hour flag (`np.where`), time bands (`np.select`), surge / wait / distance bands (`pd.cut`), cancellation flags
4. **Analysis:** KPIs, hourly and weather patterns, surge and wait-time effect, driver cancellations, city and vehicle comparison, top cancelling drivers, correlation matrix (`np.corrcoef`)
5. **13 Matplotlib charts** with written insights and business recommendations

## Key findings
- **20.6%** of trip requests are not completed (driver 10.9%, customer 6.4%, no driver found 3.2%), worth about **₹1.89 lakh (21.5%)** of total fare value
- Peak hours fail **25.6%** of requests vs 14.8% off-peak; "no driver found" is almost 4x higher in peak hours
- **Heavy rain** raises the failure rate from 17.6% to **38.3%**
- Customer cancellations rise from **4.6% (no surge) to 16.4% (2.0x or more surge)**
- Waiting more than **8 minutes** for a driver more than doubles customer cancellations (5.4% → 12.8%)
- Drivers cancel **17.5%** of trips under 3 km and **14.3%** of cash trips (vs about 9–10% otherwise)
- **7 drivers** cancel more than 25% of their trips (median driver: 11.1%)
- All cities are similar (19.5%–22.4%), so the issue is time, weather and pricing, not one weak city

## Charts
![Cancellation by hour](03_cancellation_by_hour.png)
![Cancellation by weather](04_cancellation_by_weather.png)
![Surge vs cancellation](05_surge_vs_cancellation.png)
![Wait time vs cancellation](06_wait_vs_cancellation.png)
![Heat map](09_heatmap_time_weather.png)
![Top cancelling drivers](11_top_cancelling_drivers.png)

## Recommendations
- Add driver incentives in peak hours and rain to reduce "no driver found"
- Show price and ETA clearly before booking and review surge above 2.0x
- Auto-reassign if the assigned driver is more than 8 minutes away
- Pay a minimum fare or short-trip bonus for trips under 3 km
- Nudge cash users to UPI and coach drivers with cancellation rates above 25%
- Offer first-ride promos to new customers (promo trips cancel half as often)

## Files
- `Ride_Hailing_Cancellation_Analysis.ipynb` – full analysis with outputs and charts
- `ride_hailing_analysis.py` – same code as a Python script
- `ride_hailing_trips_raw.csv` – raw messy data (5,000 rows)
- `ride_hailing_trips_clean.csv` – cleaned data (4,869 rows)
- `requirements.txt` – libraries needed

## How to run
1. Download the files and install the libraries: `pip install -r requirements.txt`
2. Create a folder named `data` next to the notebook and put the two CSV files inside it
3. Open the notebook in Jupyter or VS Code and run all cells (or run `ride_hailing_analysis.py`)

## Limitations
Synthetic data and a small sample; results show association, not cause; "fare lost" is based on quoted fare, not actual revenue.
