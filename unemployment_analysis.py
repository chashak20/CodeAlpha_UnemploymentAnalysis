# ============================================================
# TASK 2: Unemployment Analysis with Python
# CodeAlpha Data Science Internship
# Author: Chashak Wasnik
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("   UNEMPLOYMENT ANALYSIS — CodeAlpha Task 2")
print("=" * 60)

# --- 1. Load Dataset ---
df = pd.read_csv('Unemployment_in_India.csv')

# Clean column names
df.columns = df.columns.str.strip()
print(f"\n📊 Dataset Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print("\nFirst 5 rows:")
print(df.head())

# --- 2. Data Cleaning ---
df['Date'] = pd.to_datetime(df['Date'].str.strip(), format='%d-%m-%Y')
df['Estimated Unemployment Rate (%)'] = pd.to_numeric(
    df['Estimated Unemployment Rate (%)'], errors='coerce')
df['Estimated Employed'] = pd.to_numeric(
    df['Estimated Employed'], errors='coerce')
df['Estimated Labour Participation Rate (%)'] = pd.to_numeric(
    df['Estimated Labour Participation Rate (%)'], errors='coerce')

df.dropna(inplace=True)
df['Year']  = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Month_Name'] = df['Date'].dt.strftime('%b')

# Covid flag
df['Period'] = df['Date'].apply(
    lambda x: 'COVID-19 (2020)' if x.year == 2020 else
              ('Post-COVID (2021)' if x.year == 2021 else 'Pre-COVID'))

print(f"\n✅ After cleaning: {df.shape}")
print(f"\n📈 Basic Statistics:")
print(df['Estimated Unemployment Rate (%)'].describe().round(2))

# ── PLOT 1: Unemployment Rate Over Time ──────────────────────
monthly_avg = df.groupby('Date')['Estimated Unemployment Rate (%)'].mean().reset_index()

plt.figure(figsize=(14, 5))
plt.plot(monthly_avg['Date'], monthly_avg['Estimated Unemployment Rate (%)'],
         color='#2196F3', linewidth=2)
plt.fill_between(monthly_avg['Date'],
                 monthly_avg['Estimated Unemployment Rate (%)'],
                 alpha=0.15, color='#2196F3')

# COVID shading
covid_start = pd.Timestamp('2020-03-01')
covid_end   = pd.Timestamp('2020-12-31')
plt.axvspan(covid_start, covid_end, color='red', alpha=0.12, label='COVID-19 Period')
plt.axvline(covid_start, color='red', linestyle='--', linewidth=1.2)

plt.title('Unemployment Rate Over Time in India', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Unemployment Rate (%)')
plt.legend()
plt.tight_layout()
plt.savefig('unemployment_over_time.png', dpi=150)
plt.show()
print("\n✅ Plot saved: unemployment_over_time.png")

# ── PLOT 2: COVID Impact ─────────────────────────────────────
period_avg = df.groupby('Period')['Estimated Unemployment Rate (%)'].mean().reset_index()
period_order = ['Pre-COVID', 'COVID-19 (2020)', 'Post-COVID (2021)']
period_avg['Period'] = pd.Categorical(period_avg['Period'], categories=period_order, ordered=True)
period_avg = period_avg.sort_values('Period')

colors = ['#4CAF50', '#F44336', '#FF9800']
plt.figure(figsize=(8, 5))
bars = plt.bar(period_avg['Period'],
               period_avg['Estimated Unemployment Rate (%)'],
               color=colors, edgecolor='white', width=0.5)
for bar, val in zip(bars, period_avg['Estimated Unemployment Rate (%)']):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             f'{val:.2f}%', ha='center', fontweight='bold', fontsize=11)
plt.title('COVID-19 Impact on Unemployment Rate', fontsize=14, fontweight='bold')
plt.ylabel('Avg Unemployment Rate (%)')
plt.tight_layout()
plt.savefig('covid_impact.png', dpi=150)
plt.show()
print("✅ Plot saved: covid_impact.png")

# ── PLOT 3: Top 10 States ────────────────────────────────────
state_avg = df.groupby('Region')['Estimated Unemployment Rate (%)'].mean()\
              .sort_values(ascending=False).head(10).reset_index()

plt.figure(figsize=(10, 6))
bars = plt.barh(state_avg['Region'], state_avg['Estimated Unemployment Rate (%)'],
                color=sns.color_palette("Reds_r", 10))
for bar, val in zip(bars, state_avg['Estimated Unemployment Rate (%)']):
    plt.text(val + 0.2, bar.get_y() + bar.get_height()/2,
             f'{val:.1f}%', va='center', fontsize=9)
plt.title('Top 10 States by Avg Unemployment Rate', fontsize=14, fontweight='bold')
plt.xlabel('Avg Unemployment Rate (%)')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('top_states_unemployment.png', dpi=150)
plt.show()
print("✅ Plot saved: top_states_unemployment.png")

# ── PLOT 4: Rural vs Urban ───────────────────────────────────
area_avg = df.groupby(['Date', 'Area'])['Estimated Unemployment Rate (%)']\
             .mean().reset_index()

plt.figure(figsize=(14, 5))
for area, color in [('Rural', '#4CAF50'), ('Urban', '#2196F3')]:
    subset = area_avg[area_avg['Area'] == area]
    plt.plot(subset['Date'], subset['Estimated Unemployment Rate (%)'],
             label=area, color=color, linewidth=2)
plt.axvspan(covid_start, covid_end, color='red', alpha=0.1, label='COVID-19 Period')
plt.title('Rural vs Urban Unemployment Rate', fontsize=14, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Unemployment Rate (%)')
plt.legend()
plt.tight_layout()
plt.savefig('rural_vs_urban.png', dpi=150)
plt.show()
print("✅ Plot saved: rural_vs_urban.png")

# ── PLOT 5: Monthly Seasonal Trend ──────────────────────────
month_order = ['Jan','Feb','Mar','Apr','May','Jun',
               'Jul','Aug','Sep','Oct','Nov','Dec']
monthly_trend = df.groupby('Month_Name')['Estimated Unemployment Rate (%)']\
                  .mean().reindex(month_order).reset_index()

plt.figure(figsize=(10, 5))
plt.plot(monthly_trend['Month_Name'],
         monthly_trend['Estimated Unemployment Rate (%)'],
         marker='o', color='#9C27B0', linewidth=2, markersize=7)
plt.fill_between(monthly_trend['Month_Name'],
                 monthly_trend['Estimated Unemployment Rate (%)'],
                 alpha=0.15, color='#9C27B0')
plt.title('Seasonal Trend — Monthly Avg Unemployment', fontsize=14, fontweight='bold')
plt.xlabel('Month')
plt.ylabel('Avg Unemployment Rate (%)')
plt.tight_layout()
plt.savefig('seasonal_trend.png', dpi=150)
plt.show()
print("✅ Plot saved: seasonal_trend.png")

# ── Key Insights ─────────────────────────────────────────────
pre  = df[df['Period'] == 'Pre-COVID']['Estimated Unemployment Rate (%)'].mean()
cov  = df[df['Period'] == 'COVID-19 (2020)']['Estimated Unemployment Rate (%)'].mean()
post = df[df['Period'] == 'Post-COVID (2021)']['Estimated Unemployment Rate (%)'].mean()

print("\n" + "=" * 60)
print("   ✅ TASK 2 COMPLETE — UNEMPLOYMENT ANALYSIS")
print("=" * 60)
print(f"\n   Pre-COVID  Avg Unemployment  : {pre:.2f}%")
print(f"   COVID-2020 Avg Unemployment  : {cov:.2f}%")
print(f"   Post-COVID Avg Unemployment  : {post:.2f}%")
print(f"   COVID Impact (spike)         : +{cov-pre:.2f}%")
print(f"\n   Top unemployed state: {state_avg.iloc[0]['Region']}")
print("\n   Files saved:")
print("   📊 unemployment_over_time.png")
print("   📊 covid_impact.png")
print("   📊 top_states_unemployment.png")
print("   📊 rural_vs_urban.png")
print("   📊 seasonal_trend.png")
print("\n   GitHub repo: CodeAlpha_UnemploymentAnalysis")
print("=" * 60)
