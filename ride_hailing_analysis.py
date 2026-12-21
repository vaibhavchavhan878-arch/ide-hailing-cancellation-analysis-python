#!/usr/bin/env python
# coding: utf-8

# # Ride-Hailing Trip Cancellation & Surge Pricing Analysis (Python)
# 
# **Libraries:** NumPy, Pandas, Matplotlib | **Data:** 5,000 raw trip requests (Sep–Nov 2026, 6 Indian cities) | **Data type:** synthetic
# 
# > The dataset is synthetic (generated with realistic patterns). It is not real Ola / Uber data.
# 
# ## Business problem
# A ride-hailing company loses money and customers when trips are cancelled or no driver is found. This notebook cleans a messy trip dataset and answers:
# 1. How many trip requests are not completed, and how much fare value is lost?
# 2. When (hour, weather) do cancellations spike?
# 3. How do **surge pricing** and **driver wait time** affect customer cancellations?
# 4. Why do **drivers** cancel (short trips, cash payments, specific drivers)?
# 5. What should the operations team do to reduce cancellations?

# ## 1. Setup

# In[1]:


import os
import numpy as np
import pandas as pd
pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 30)
import matplotlib.pyplot as plt
# ---- Run settings ----------------------------------------------------
SHOW_CHARTS = False   # False: charts are only saved in the images/ folder (no windows)
                      # True : also open every chart window (close each window to continue)

# Always run from the folder where this file is saved, so data/ and images/ are found
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Works with or without IPython / Jupyter installed
try:
    from IPython.display import display
except ImportError:
    def display(obj):
        print(obj)
# ---------------------------------------------------------------------


os.makedirs("images", exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})
C = {"main": "#1F4E9C", "good": "#2E9E6B", "bad": "#D1495B", "warn": "#EDAE49", "grey": "#8D99AE"}

def save(name):
    plt.tight_layout()
    plt.savefig(f"images/{name}.png", bbox_inches="tight")
    if SHOW_CHARTS:
        plt.show()
    plt.close()


# ## 2. Load the raw data

# In[2]:


raw = pd.read_csv("data/ride_hailing_trips_raw.csv")
print("Raw shape:", raw.shape)
display(raw.head())
raw.info()


# ## 3. Data quality checks
# Before analysing, check for missing values, duplicates, inconsistent text and impossible values.

# In[3]:


print("Missing values per column:")
print(raw.isna().sum()[raw.isna().sum() > 0], "\n")
print("Duplicate trip_id rows :", raw["trip_id"].duplicated().sum())
print("Exact duplicate rows   :", raw.duplicated().sum(), "\n")
print("City spellings :", sorted(raw["city"].unique()), "\n")
print("Payment modes  :", sorted(raw["payment_mode"].unique()), "\n")
display(raw[["distance_km", "surge_multiplier", "quoted_fare", "wait_time_min"]].describe().round(1))


# **Problems found**
# - 60 duplicate rows
# - City names written in different ways (`pune `, `MUMBAI`, `Bangalore`) and payment modes in different cases
# - Missing values in `wait_time_min`, `distance_km` and `weather`
# - Impossible values: distance of 150–310 km for a city ride, surge multipliers of 9.5–15, zero or negative fares, and fares above ₹39,000

# In[4]:


# Statistical outlier check with NumPy (IQR rule) - compare with business rules
q1, q3 = np.percentile(raw["quoted_fare"], [25, 75])
iqr_upper = q3 + 1.5 * (q3 - q1)
print(f"IQR upper limit for fare: Rs {iqr_upper:.0f}  -> flags {(raw['quoted_fare'] > iqr_upper).sum()} rows")
print("But genuine long trips can be expensive, so we use business rules instead:")
print("  distance > 60 km :", (raw["distance_km"] > 60).sum())
print("  surge > 3.0      :", (raw["surge_multiplier"] > 3).sum())
print("  fare <= 0        :", (raw["quoted_fare"] <= 0).sum())
print("  fare > 20,000    :", (raw["quoted_fare"] > 20000).sum())


# **Decision:** the IQR rule would delete about 280 valid long-distance trips, so I removed only values that are impossible for a city ride (business rules).

# ## 4. Data cleaning

# In[5]:


df = raw.copy()
log = {"raw rows": len(df)}

# 1) Remove exact duplicates
df = df.drop_duplicates()
log["after removing duplicates"] = len(df)

# 2) Standardise text columns
df["city"] = df["city"].str.strip().str.title().replace({"Bangalore": "Bengaluru"})
df["payment_mode"] = df["payment_mode"].str.strip().str.title().replace({"Upi": "UPI"})

# 3) Missing values
df = df.dropna(subset=["distance_km"])                      # distance drives fare, cannot be guessed
log["after dropping missing distance"] = len(df)
df["weather"] = df["weather"].fillna("Unknown")
df["wait_time_min"] = df.groupby(["city", "vehicle_type"])["wait_time_min"].transform(lambda s: s.fillna(s.median()))

# 4) Remove impossible values (business rules)
invalid = (df["distance_km"] > 60) | (df["surge_multiplier"] > 3) | (df["quoted_fare"] <= 0) | (df["quoted_fare"] > 20000)
log["invalid rows removed"] = int(invalid.sum())
df = df[~invalid].copy()
log["clean rows"] = len(df)

for k, v in log.items():
    print(f"{k:35s}: {v:,}")
print("\nCities  :", sorted(df['city'].unique()))
print("Payment :", sorted(df['payment_mode'].unique()))
print("Missing values left:", int(df.drop(columns=['cancellation_reason','driver_id','trip_duration_min','driver_rating']).isna().sum().sum()))


# In[6]:


# Before vs after cleaning: distance outliers
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
ax[0].boxplot(raw["distance_km"].dropna()); ax[0].set_title("Distance (km) - before cleaning"); ax[0].set_xticks([])
ax[1].boxplot(df["distance_km"]);          ax[1].set_title("Distance (km) - after cleaning");  ax[1].set_xticks([])
save("01_cleaning_outliers")


# *(Remaining missing values are expected: `driver_id` is empty when no driver was found, and rating / duration exist only for completed trips.)*

# ## 5. Feature engineering

# In[7]:


df["request_datetime"] = pd.to_datetime(df["request_datetime"])
df["hour"] = df["request_datetime"].dt.hour
df["day_name"] = df["request_datetime"].dt.day_name()
df["is_weekend"] = np.where(df["request_datetime"].dt.dayofweek >= 5, 1, 0)
df["is_peak"] = np.where(df["hour"].between(8, 10) | df["hour"].between(17, 21), 1, 0)

df["time_band"] = np.select(
    [df["hour"] <= 5, df["hour"] <= 11, df["hour"] <= 16, df["hour"] <= 21],
    ["Night (0-5)", "Morning (6-11)", "Afternoon (12-16)", "Evening (17-21)"], default="Late night (22-23)")

df["surge_band"] = pd.cut(df["surge_multiplier"], [0, 1.0, 1.4, 1.9, 3.0], labels=["No surge (1.0)", "1.1-1.4", "1.5-1.9", "2.0+"])
df["wait_band"] = pd.cut(df["wait_time_min"], [0, 3, 5, 8, 12, 30], labels=["<=3 min", "3-5", "5-8", "8-12", "12+"])
df["dist_band"] = pd.cut(df["distance_km"], [0, 3, 6, 10, 60], labels=["<3 km", "3-6 km", "6-10 km", "10+ km"])

# 0/1 flags (easy to average into rates)
df["cancel"] = np.where(df["trip_status"] != "Completed", 1, 0)
df["drv"] = np.where(df["trip_status"] == "Cancelled by Driver", 1, 0)
df["cus"] = np.where(df["trip_status"] == "Cancelled by Customer", 1, 0)
df["nd"]  = np.where(df["trip_status"] == "No Driver Found", 1, 0)
df.to_csv("data/ride_hailing_trips_clean.csv", index=False)
df[["request_datetime", "hour", "is_peak", "time_band", "surge_band", "wait_band", "trip_status", "cancel"]].head()


# ## 6. Key metrics (KPIs)

# In[8]:


completed = df[df["trip_status"] == "Completed"]
unfulfilled = df[df["cancel"] == 1]

kpi = {
    "Trip requests (clean)": f"{len(df):,}",
    "Completion rate": f"{(1 - df['cancel'].mean()) * 100:.1f}%",
    "Cancellation / no-driver rate": f"{df['cancel'].mean() * 100:.1f}%",
    "  - Cancelled by driver": f"{df['drv'].mean() * 100:.1f}%",
    "  - Cancelled by customer": f"{df['cus'].mean() * 100:.1f}%",
    "  - No driver found": f"{df['nd'].mean() * 100:.1f}%",
    "Fare value of completed trips": f"Rs {completed['quoted_fare'].sum():,.0f}",
    "Fare value lost (not completed)": f"Rs {unfulfilled['quoted_fare'].sum():,.0f}",
    "Lost share of total fare value": f"{unfulfilled['quoted_fare'].sum() / df['quoted_fare'].sum() * 100:.1f}%",
    "Average driver wait (min)": f"{df['wait_time_min'].mean():.1f}",
    "Average surge multiplier": f"{df['surge_multiplier'].mean():.2f}x",
}
for k, v in kpi.items():
    print(f"{k:35s}{v}")


# **Takeaway:** about **1 in 5 trip requests (20.6%) is not completed**, and the unfulfilled requests represent **₹1.89 lakh (21.5%)** of the total fare value. Drivers cancel about 1.7 times as often as customers.

# ## 7. Exploratory analysis

# ### 7.1 Trip status

# In[9]:


counts = df["trip_status"].value_counts()
pct = (counts / len(df) * 100).round(1)
fig, ax = plt.subplots(figsize=(8, 3.6))
colors = [C["good"] if s == "Completed" else C["bad"] for s in counts.index]
bars = ax.barh(counts.index[::-1], pct.values[::-1], color=colors[::-1])
for b, v in zip(bars, pct.values[::-1]):
    ax.text(v + 0.6, b.get_y() + b.get_height() / 2, f"{v}%", va="center")
ax.set_xlabel("% of trip requests"); ax.set_title("Trip status distribution"); ax.set_xlim(0, 90)
save("02_status_distribution")


# ### 7.2 When do cancellations happen? (hour of day)

# In[10]:


hourly = df.groupby("hour")["cancel"].mean() * 100
peak_avg = df.loc[df["is_peak"] == 1, "cancel"].mean() * 100
off_avg = df.loc[df["is_peak"] == 0, "cancel"].mean() * 100

fig, ax = plt.subplots(figsize=(10, 4))
ax.axvspan(7.5, 10.5, color="#FDE2DC", alpha=0.7, label="Peak hours")
ax.axvspan(16.5, 21.5, color="#FDE2DC", alpha=0.7)
ax.plot(hourly.index, hourly.values, marker="o", color=C["main"], lw=2)
ax.set_xticks(range(0, 24)); ax.set_xlabel("Hour of day"); ax.set_ylabel("Cancellation / no-driver rate (%)")
ax.set_title("Non-completion rate by hour"); ax.legend()
save("03_cancellation_by_hour")
print(f"Peak hours: {peak_avg:.1f}%   Off-peak: {off_avg:.1f}%")
print("No-driver-found rate  peak:", f"{df.loc[df.is_peak==1,'nd'].mean()*100:.1f}%", " off-peak:", f"{df.loc[df.is_peak==0,'nd'].mean()*100:.1f}%")


# **Insight:** during peak hours (8–10 am and 5–9 pm) **25.6%** of requests fail versus **14.8%** off-peak. 'No driver found' is almost four times higher in peak hours (4.9% vs 1.3%), so driver supply, not demand, is the bottleneck.

# ### 7.3 Weather impact

# In[11]:


order = ["Clear", "Cloudy", "Rain", "Heavy Rain"]
w = df[df["weather"].isin(order)].groupby("weather")[["drv", "cus", "nd"]].mean().loc[order] * 100
fig, ax = plt.subplots(figsize=(8, 4))
bottom = np.zeros(len(w))
for col, name, color in [("drv", "Cancelled by driver", C["bad"]), ("cus", "Cancelled by customer", C["warn"]), ("nd", "No driver found", C["grey"])]:
    ax.bar(w.index, w[col], bottom=bottom, label=name, color=color); bottom += w[col].values
for i, t in enumerate(bottom):
    ax.text(i, t + 0.8, f"{t:.1f}%", ha="center", fontweight="bold")
ax.set_ylabel("% of requests"); ax.set_title("Non-completion rate by weather"); ax.legend(); ax.set_ylim(0, 45)
save("04_cancellation_by_weather")
display(w.assign(total=w.sum(axis=1)).round(1))


# **Insight:** cancellations jump from **17.6% in clear weather to 38.3% in heavy rain**. In heavy rain, customer cancellations almost triple (14.6% vs 5.1%) and 'no driver found' reaches 8.4%.

# ### 7.4 Surge pricing and customer cancellations

# In[12]:


s = df.groupby("surge_band", observed=True).agg(requests=("cancel", "size"), customer_cancel=("cus", "mean"), total_fail=("cancel", "mean"))
s[["customer_cancel", "total_fail"]] *= 100
x = np.arange(len(s)); width = 0.38
fig, ax = plt.subplots(figsize=(8.5, 4))
b1 = ax.bar(x - width/2, s["customer_cancel"], width, label="Customer cancellation %", color=C["warn"])
b2 = ax.bar(x + width/2, s["total_fail"], width, label="Total non-completion %", color=C["bad"])
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.6, f"{b.get_height():.1f}", ha="center", fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(s.index); ax.set_xlabel("Surge multiplier"); ax.set_ylabel("%")
ax.set_title("Higher surge -> more cancellations"); ax.legend()
save("05_surge_vs_cancellation")
display(s.round(1))
print("Average surge by weather :", df.groupby("weather")["surge_multiplier"].mean().round(2).to_dict())
print("Average surge peak/off   :", df.groupby("is_peak")["surge_multiplier"].mean().round(2).to_dict(), "(1 = peak)")


# **Insight:** customer cancellations rise from **4.6% (no surge) to 16.4% (2.0x or more)**, and total non-completion goes from 13.3% to 39.4%. Surge is highest in heavy rain (average 1.95x vs 1.23x in clear weather) and in peak hours (1.52x vs 1.14x).

# ### 7.5 Driver wait time (ETA) and customer cancellations

# In[13]:


wt = df.groupby("wait_band", observed=True).agg(requests=("cus", "size"), customer_cancel=("cus", "mean"))
wt["customer_cancel"] *= 100
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.bar(wt.index.astype(str), wt["customer_cancel"], color=[C["main"] if v < 8 else C["bad"] for v in wt["customer_cancel"]])
for b in bars: ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.3, f"{b.get_height():.1f}%", ha="center")
ax.set_xlabel("Driver ETA shown to the customer"); ax.set_ylabel("Customer cancellation %"); ax.set_title("Customers cancel when the wait passes ~8 minutes")
save("06_wait_vs_cancellation")
display(wt.round(1))


# **Insight:** customer cancellations stay at **3.5–5.4%** up to an 8-minute wait, then more than double to **12.8%** (8–12 min) and **15.2%** (12+ min). Eight minutes is the tipping point.

# ### 7.6 Why do drivers cancel? (distance and payment mode)

# In[14]:


d1 = df.groupby("dist_band", observed=True)["drv"].mean() * 100
d2 = df.groupby("payment_mode")["drv"].mean().sort_values(ascending=False) * 100
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
b = ax[0].bar(d1.index.astype(str), d1.values, color=[C["bad"] if v > 12 else C["main"] for v in d1.values])
for r in b: ax[0].text(r.get_x() + r.get_width()/2, r.get_height() + 0.3, f"{r.get_height():.1f}%", ha="center")
ax[0].set_title("Driver cancellation by trip distance"); ax[0].set_ylabel("%")
b = ax[1].bar(d2.index, d2.values, color=[C["bad"] if i == 0 else C["main"] for i in range(len(d2))])
for r in b: ax[1].text(r.get_x() + r.get_width()/2, r.get_height() + 0.3, f"{r.get_height():.1f}%", ha="center")
ax[1].set_title("Driver cancellation by payment mode")
save("07_driver_cancellation_drivers")
print("By distance:", d1.round(1).to_dict())
print("By payment :", d2.round(1).to_dict())


# **Insight:** drivers cancel **17.5%** of trips shorter than 3 km versus about 9–10% for longer trips (low earnings per trip). Cash trips are cancelled **14.3%** of the time versus 9–10% for UPI, card and wallet.

# ### 7.7 City comparison

# In[15]:


cc = df.groupby("city")[["drv", "cus", "nd"]].mean() * 100
cc["total"] = cc.sum(axis=1)
cc = cc.sort_values("total", ascending=False)
fig, ax = plt.subplots(figsize=(9, 4))
bottom = np.zeros(len(cc))
for col, name, color in [("drv", "Driver", C["bad"]), ("cus", "Customer", C["warn"]), ("nd", "No driver", C["grey"])]:
    ax.bar(cc.index, cc[col], bottom=bottom, label=name, color=color); bottom += cc[col].values
for i, t in enumerate(cc["total"]): ax.text(i, t + 0.4, f"{t:.1f}%", ha="center", fontweight="bold")
ax.set_ylabel("% of requests"); ax.set_title("Non-completion rate by city"); ax.legend(); ax.set_ylim(0, 28)
save("08_city_cancellation")
display(cc.round(1))


# **Insight:** all six cities are close (**19.5% to 22.4%**), so the problem is driven by *time, weather and pricing*, not by one weak city.

# ### 7.8 Hour band x weather heat map

# In[16]:


tb_order = ["Night (0-5)", "Morning (6-11)", "Afternoon (12-16)", "Evening (17-21)", "Late night (22-23)"]
pv = (df[df["weather"].isin(order)].pivot_table(index="time_band", columns="weather", values="cancel", aggfunc="mean")
        .loc[tb_order, order] * 100)
fig, ax = plt.subplots(figsize=(8, 4.4))
im = ax.imshow(pv.values, cmap="YlOrRd", aspect="auto")
ax.set_xticks(range(len(order))); ax.set_xticklabels(order); ax.set_yticks(range(len(tb_order))); ax.set_yticklabels(tb_order)
for i in range(pv.shape[0]):
    for j in range(pv.shape[1]):
        v = pv.values[i, j]
        ax.text(j, i, "-" if np.isnan(v) else f"{v:.0f}%", ha="center", va="center", fontsize=10,
                color="white" if (not np.isnan(v) and v > 30) else "black")
ax.set_title("Non-completion rate: time of day x weather"); ax.grid(False)
fig.colorbar(im, ax=ax, label="%")
save("09_heatmap_time_weather")
display(pv.round(1))


# **Insight:** the worst combination is **heavy rain in the evening / morning rush**, where about 4 in 10 requests fail. Clear weather at night or in the afternoon is the safest segment (about 6–13%).

# ### 7.9 Revenue at risk by vehicle type

# In[17]:


rev = df.assign(done=np.where(df["cancel"] == 0, df["quoted_fare"], 0), lost=np.where(df["cancel"] == 1, df["quoted_fare"], 0)) \
        .groupby("vehicle_type")[["done", "lost"]].sum()
rev["lost_pct"] = rev["lost"] / (rev["done"] + rev["lost"]) * 100
rev = rev.sort_values("done", ascending=False)
x = np.arange(len(rev))
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(x - 0.2, rev["done"] / 1000, 0.4, label="Completed fare value", color=C["good"])
ax.bar(x + 0.2, rev["lost"] / 1000, 0.4, label="Fare value lost", color=C["bad"])
ax.set_xticks(x); ax.set_xticklabels(rev.index); ax.set_ylabel("Rs thousand"); ax.set_title("Completed vs lost fare value by vehicle type"); ax.legend()
save("10_revenue_by_vehicle")
display(rev.round(1))


# **Insight:** Mini and Sedan earn the most, but **Bike has the highest loss rate (23.6% of its fare value is lost)** because short, low-fare trips are the ones drivers reject.

# ### 7.10 Drivers with unusually high cancellation

# In[18]:


drv = df.dropna(subset=["driver_id"]).groupby("driver_id").agg(trips=("drv", "size"), driver_cancel_rate=("drv", "mean"))
drv = drv[drv["trips"] >= 20]
drv["driver_cancel_rate"] *= 100
median_rate = drv["driver_cancel_rate"].median()
top = drv.sort_values("driver_cancel_rate", ascending=False).head(10)

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.barh(top.index[::-1], top["driver_cancel_rate"][::-1], color=C["bad"])
ax.axvline(median_rate, color=C["main"], ls="--", label=f"Median driver: {median_rate:.1f}%")
ax.set_xlabel("Driver cancellation rate (%)"); ax.set_title("Top 10 drivers by cancellation rate (20+ trips)"); ax.legend()
save("11_top_cancelling_drivers")
print(f"Drivers with 20+ trips: {len(drv)}   Median rate: {median_rate:.1f}%")
print(f"Drivers above 25%: {(drv['driver_cancel_rate'] > 25).sum()}")
display(top.round(1))


# **Insight:** **7 drivers cancel more than 25%** of their trips (up to 42%), against a median of **11.1%**. Targeted coaching or incentives for these drivers is cheaper than a city-wide change.

# ### 7.11 Customer type and promo

# In[19]:


print((df.groupby("customer_type")["cus"].mean() * 100).round(1).rename("customer cancel %").to_string(), "\n")
print((df.groupby("promo_applied")["cus"].mean() * 100).round(1).rename("customer cancel %").to_string())


# **Insight:** new customers cancel more (**8.2%** vs 5.7% for returning), and a promo code halves customer cancellations (**3.6%** vs 7.4%).

# ### 7.12 Why do trips get cancelled? (reasons)

# In[20]:


reasons = df["cancellation_reason"].value_counts().head(8)
fig, ax = plt.subplots(figsize=(8.5, 4))
ax.barh(reasons.index[::-1], reasons.values[::-1], color=C["main"])
ax.set_xlabel("Number of trips"); ax.set_title("Top cancellation reasons")
save("12_cancellation_reasons")


# ### 7.13 Correlation (NumPy)

# In[21]:


num_cols = ["distance_km", "surge_multiplier", "quoted_fare", "wait_time_min", "is_peak", "cancel"]
corr = np.corrcoef(df[num_cols].values.T)
fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(num_cols))); ax.set_xticklabels(num_cols, rotation=45, ha="right"); ax.set_yticks(range(len(num_cols))); ax.set_yticklabels(num_cols)
for i in range(len(num_cols)):
    for j in range(len(num_cols)):
        ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=9)
ax.set_title("Correlation matrix"); ax.grid(False); fig.colorbar(im, ax=ax)
save("13_correlation")
display(pd.DataFrame(corr, index=num_cols, columns=num_cols).round(2))


# **Insight:** `cancel` is most correlated with **surge multiplier (+0.18)** and **wait time (+0.17)**; distance has almost no relation with cancellation overall. Surge and wait time are also positively related (+0.33), so busy periods hurt on both fronts.

# ## 8. Summary of findings
# 1. **20.6% of trip requests are not completed** (driver 10.9%, customer 6.4%, no driver found 3.2%), worth about **₹1.89 lakh (21.5% of total fare value)**.
# 2. **Peak hours** fail 25.6% of requests vs 14.8% off-peak; 'no driver found' is almost 4x higher.
# 3. **Heavy rain** raises the failure rate from 17.6% to 38.3%.
# 4. **Surge of 2.0x or more** quadruples customer cancellations (16.4% vs 4.6%); a **wait above 8 minutes** more than doubles them.
# 5. **Drivers cancel short trips (<3 km: 17.5%) and cash trips (14.3%)** much more; a few drivers cancel 25–42% of their trips.
# 6. All cities behave alike (19.5–22.4%), so fixes should target time, weather and pricing rules.
# 
# ## 9. Recommendations
# - **Supply:** add driver incentives (bonus per trip) in peak hours and rain to reduce 'no driver found'.
# - **Pricing:** show the final price and ETA clearly before booking; consider capping surge near 2.0x, because cancellations jump beyond it.
# - **ETA rule:** if the assigned driver is more than 8 minutes away, auto-reassign to a nearer driver.
# - **Short trips:** pay a minimum fare or a short-trip bonus for trips under 3 km.
# - **Cash trips:** nudge customers to UPI with a small discount.
# - **Driver quality:** review and coach the drivers with cancellation rates above 25%.
# - **Retention:** offer first-ride promos to new customers (promo trips cancel half as often).
# 
# ## 10. Limitations
# Synthetic data; 5,000 rows is a small sample; the analysis shows association, not proof of cause; fare lost is based on quoted fare, not actual revenue or commission.
