import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os

PROC_DIR    = '../data/processed/'
REPORTS_DIR = '../reports/'
os.makedirs(REPORTS_DIR, exist_ok=True)

plt.rcParams['axes.spines.top']   = False
plt.rcParams['axes.spines.right'] = False
sns.set_style("whitegrid")
PALETTE = ['#1f4e79','#2e75b6','#9dc3e6','#ffc000','#70ad47','#ff0000','#7030a0','#c55a11']

# dataset loading
df_dekho = pd.read_csv(PROC_DIR + 'cleaned_dekho.csv')
df_india = pd.read_csv(PROC_DIR + 'cleaned_india.csv')
df_specs = pd.read_csv(PROC_DIR + 'cleaned_specs.csv')
print(f"CarDekho : {df_dekho.shape} | India : {df_india.shape} | Specs : {df_specs.shape}")

#  Plot 1: Top 10 Brands by Volume (CarDekho used cars) 
print("\n[1/6] Top 10 Brands by Volume...")
brand_counts = df_dekho['brand'].value_counts().head(10)

fig, ax = plt.subplots(figsize=(13, 6))
bars = ax.bar(brand_counts.index, brand_counts.values,
              color=PALETTE[:len(brand_counts)], edgecolor='white')
ax.set_title('Top 10 Brands — Indian Used Car Market', fontsize=17, fontweight='bold', pad=15)
ax.set_xlabel('Brand', fontsize=13)
ax.set_ylabel('Number of Listings', fontsize=13)
ax.tick_params(axis='x', rotation=25)
for bar, val in zip(bars, brand_counts.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5,
            f'{val:,}', ha='center', fontsize=10, fontweight='bold')
plt.tight_layout()
plt.savefig(REPORTS_DIR + '01_top_brands.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 01_top_brands.png")

# Plot 2: Fuel Type Distribution — CarDekho 
print("[2/6] Fuel Type Distribution...")
fuel_dist = df_dekho['fuel'].str.title().value_counts()

fig, ax = plt.subplots(figsize=(9, 9))
wedges, texts, autotexts = ax.pie(
    fuel_dist.values, labels=fuel_dist.index,
    autopct='%1.1f%%', colors=PALETTE[:len(fuel_dist)],
    startangle=90, pctdistance=0.82,
    wedgeprops={'edgecolor':'white','linewidth':2}
)
for at in autotexts:
    at.set_fontsize(12); at.set_fontweight('bold')
ax.add_artist(plt.Circle((0,0), 0.62, fc='white'))
ax.set_title('Fuel Type Distribution — Used Cars (CarDekho)', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(REPORTS_DIR + '02_fuel_type_dist.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 02_fuel_type_dist.png")

#  Plot 3: Transmission Split — CarDekho 
print("[3/6] Transmission Split...")
trans = df_dekho['transmission'].value_counts()

fig, ax = plt.subplots(figsize=(7, 7))
ax.pie(trans.values, labels=trans.index, autopct='%1.1f%%',
       colors=['#1f4e79','#ffc000'], startangle=90,
       wedgeprops={'edgecolor':'white','linewidth':2},
       textprops={'fontsize':13})
ax.set_title('Manual vs Automatic Split\n(Used Car Market)', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(REPORTS_DIR + '03_transmission_split.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 03_transmission_split.png")

# Plot 4: Year-wise Listings Trend (CarDekho) 
print("[4/6] Year-wise Listings Trend...")
year_trend = df_dekho['year'].value_counts().sort_index()
year_trend = year_trend[year_trend.index >= 2010]

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(year_trend.index, year_trend.values,
        color='#1f4e79', linewidth=2.5, marker='o', markersize=8)
ax.fill_between(year_trend.index, year_trend.values, alpha=0.13, color='#2e75b6')
ax.set_title('Year-wise Used Car Listings Trend (2010–2024)', fontsize=17, fontweight='bold', pad=15)
ax.set_xlabel('Year of Manufacture', fontsize=13)
ax.set_ylabel('Number of Listings', fontsize=13)
ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
for x, y in zip(year_trend.index, year_trend.values):
    ax.annotate(f'{y}', (x, y), textcoords='offset points',
                xytext=(0, 8), ha='center', fontsize=9)
plt.tight_layout()
plt.savefig(REPORTS_DIR + '04_year_trend.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 04_year_trend.png")

#  Plot 5: Body Type Distribution (cars_ds_final — new car specs) 
print("[5/6] Body Type Distribution (new cars)...")
body_dist = df_specs['Body_Type'].value_counts().head(8)

fig, ax = plt.subplots(figsize=(13, 6))
sns.barplot(x=body_dist.index, y=body_dist.values, palette='Blues_r', ax=ax)
ax.set_title('Body Type Distribution — New Car Market India', fontsize=17, fontweight='bold', pad=15)
ax.set_xlabel('Body Type', fontsize=13)
ax.set_ylabel('Number of Variants', fontsize=13)
ax.tick_params(axis='x', rotation=30)
for i, val in enumerate(body_dist.values):
    ax.text(i, val+0.3, str(val), ha='center', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig(REPORTS_DIR + '05_body_type.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 05_body_type.png")

#  Plot 6: Fuel Type Split — New Car Market (car_dataset_india) 
print("[6/6] Fuel Type — New Car Market (India dataset)...")
fuel_india = df_india['Fuel_Type'].value_counts()

fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.bar(fuel_india.index, fuel_india.values,
              color=PALETTE[:len(fuel_india)], edgecolor='white')
ax.set_title('Fuel Type Distribution — New Car Market (10,000 Cars)', fontsize=17, fontweight='bold', pad=15)
ax.set_xlabel('Fuel Type', fontsize=13)
ax.set_ylabel('Count', fontsize=13)
for bar, val in zip(bars, fuel_india.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+10,
            f'{val:,}', ha='center', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig(REPORTS_DIR + '06_fuel_type_new_market.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 06_fuel_type_new_market.png")

print("\n" + "="*55)
print("  ✅  EDA complete — 6 charts saved to reports/")
print("="*55)
