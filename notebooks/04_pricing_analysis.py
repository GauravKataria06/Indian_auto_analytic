
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

warnings.filterwarnings('ignore')   # suppress font & seaborn deprecation warnings

PROC_DIR    = '../data/processed/'
REPORTS_DIR = '../reports/'
os.makedirs(REPORTS_DIR, exist_ok=True)

#  DejaVu Sans supports Rs symbol on all platforms including Windows
plt.rcParams['font.family']       = 'DejaVu Sans'
plt.rcParams['axes.spines.top']   = False
plt.rcParams['axes.spines.right'] = False
sns.set_style("whitegrid")
PALETTE = ['#1f4e79','#2e75b6','#9dc3e6','#ffc000','#70ad47','#ff0000','#7030a0','#c55a11']
RS = 'Rs.'   # plain text label avoids any font rendering issues on Windows

# dataset loading 
df_dekho = pd.read_csv(PROC_DIR + 'cleaned_dekho.csv')
df_india = pd.read_csv(PROC_DIR + 'cleaned_india.csv')
df_specs = pd.read_csv(PROC_DIR + 'cleaned_specs.csv')

#  Plot 1: Price Distribution Histogram (CarDekho) 
print("[1/6] Price Distribution Histogram...")
df_hist  = df_dekho[df_dekho['price_lakh'].between(0.5, 50)]
median_p = df_hist['price_lakh'].median()
mean_p   = df_hist['price_lakh'].mean()

fig, ax = plt.subplots(figsize=(13, 6))
ax.hist(df_hist['price_lakh'], bins=60, color='#1f4e79', edgecolor='white', alpha=0.88)
ax.axvline(median_p, color='#ffc000', linestyle='--', linewidth=2,
           label=f'Median: {RS}{median_p:.1f}L')
ax.axvline(mean_p,   color='#ff0000', linestyle='--', linewidth=2,
           label=f'Mean:   {RS}{mean_p:.1f}L')
ax.set_title('Price Distribution of Used Cars in India (CarDekho)', fontsize=17, fontweight='bold', pad=15)
ax.set_xlabel(f'Selling Price ({RS} Lakhs)', fontsize=13)
ax.set_ylabel('Frequency', fontsize=13)
ax.legend(fontsize=12)
plt.tight_layout()
plt.savefig(REPORTS_DIR + '12_price_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 12_price_distribution.png")

#  Plot 2: KM Driven vs Selling Price 
print("[2/6] KM Driven vs Price Scatter...")
df_scat = df_dekho[
    (df_dekho['price_lakh'].between(0.5, 40)) &
    (df_dekho['km_driven'].between(1000, 300000))
].dropna(subset=['km_driven','price_lakh'])

fig, ax = plt.subplots(figsize=(13, 6))
ax.scatter(df_scat['km_driven'], df_scat['price_lakh'],
           alpha=0.25, color='#2e75b6', s=12)
z      = np.polyfit(df_scat['km_driven'], df_scat['price_lakh'], 1)
x_line = np.linspace(df_scat['km_driven'].min(), df_scat['km_driven'].max(), 300)
ax.plot(x_line, np.poly1d(z)(x_line), color='#ff0000', linewidth=2.2, label='Trend Line')
ax.set_title('Kilometres Driven vs Selling Price', fontsize=17, fontweight='bold', pad=15)
ax.set_xlabel('KM Driven', fontsize=13)
ax.set_ylabel(f'Selling Price ({RS} Lakhs)', fontsize=13)
ax.legend(fontsize=12)
plt.tight_layout()
plt.savefig(REPORTS_DIR + '13_km_vs_price.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 13_km_vs_price.png")

#  Plot 3: Price by Fuel Type (Box Plot)
print("[3/6] Price by Fuel Type Box Plot...")
df_box      = df_dekho[df_dekho['price_lakh'].between(0.5, 40)].copy()
fuel_order  = df_box['fuel'].value_counts().index.tolist()

fig, ax = plt.subplots(figsize=(11, 6))
# hue=x + legend=False fixes the seaborn FutureWarning
sns.boxplot(data=df_box, x='fuel', y='price_lakh',
            hue='fuel', order=fuel_order,
            palette=PALETTE[:df_box['fuel'].nunique()],
            legend=False, ax=ax)
ax.set_title('Price Distribution by Fuel Type (Used Cars)', fontsize=17, fontweight='bold', pad=15)
ax.set_xlabel('Fuel Type', fontsize=13)
ax.set_ylabel(f'Selling Price ({RS} Lakhs)', fontsize=13)
plt.tight_layout()
plt.savefig(REPORTS_DIR + '14_price_by_fuel.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 14_price_by_fuel.png")

# Plot 4: Price Depreciation by Car Age
print("[4/6] Price Depreciation by Car Age...")
df_depr = (df_dekho[(df_dekho['car_age'].between(1, 15)) &
                     (df_dekho['price_lakh'].between(0.5, 40))]
             .groupby('car_age')['price_lakh']
             .mean()
             .reset_index())

x_vals = df_depr['car_age'].astype(float).values
y_vals = df_depr['price_lakh'].astype(float).values

fig, ax = plt.subplots(figsize=(13, 6))
ax.plot(x_vals, y_vals, color='#1f4e79', linewidth=2.5, marker='o', markersize=8)
ax.fill_between(x_vals, y_vals, alpha=0.12, color='#2e75b6')
ax.set_title('Average Price Depreciation by Car Age', fontsize=17, fontweight='bold', pad=15)
ax.set_xlabel('Car Age (Years)', fontsize=13)
ax.set_ylabel(f'Avg Selling Price ({RS} Lakhs)', fontsize=13)
ax.invert_xaxis()
plt.tight_layout()
plt.savefig(REPORTS_DIR + '15_price_depreciation.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 15_price_depreciation.png")

# Plot 5: Mileage vs Price (car_dataset_india) 
print("[5/6] Mileage vs Price (India dataset)...")
df_mi = df_india[df_india['price_lakh'].between(1, 200)].dropna(subset=['Mileage','price_lakh'])

fig, ax = plt.subplots(figsize=(13, 6))
ax.scatter(df_mi['Mileage'], df_mi['price_lakh'],
           alpha=0.2, color='#2e75b6', s=10)
z2 = np.polyfit(df_mi['Mileage'].astype(float), df_mi['price_lakh'].astype(float), 1)
x2 = np.linspace(float(df_mi['Mileage'].min()), float(df_mi['Mileage'].max()), 300)
ax.plot(x2, np.poly1d(z2)(x2), color='#ff0000', linewidth=2.2, label='Trend Line')
ax.set_title('Mileage (km/l) vs Price — New Car Market', fontsize=17, fontweight='bold', pad=15)
ax.set_xlabel('Mileage (km/l)', fontsize=13)
ax.set_ylabel(f'Price ({RS} Lakhs)', fontsize=13)
ax.legend(fontsize=12)
plt.tight_layout()
plt.savefig(REPORTS_DIR + '16_mileage_vs_price.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 16_mileage_vs_price.png")

#  Plot 6: Mean vs Median Price by Brand 
print("[6/6] Mean vs Median Price by Brand...")
top_brands = df_dekho['brand'].value_counts().head(8).index
stats = (df_dekho[df_dekho['brand'].isin(top_brands)]
           .groupby('brand')['price_lakh']
           .agg(['mean','median']).round(2)
           .sort_values('median', ascending=False))

x, w = np.arange(len(stats)), 0.35
fig, ax = plt.subplots(figsize=(14, 6))
b1 = ax.bar(x-w/2, stats['mean'],   w, label='Mean',   color='#1f4e79', edgecolor='white')
b2 = ax.bar(x+w/2, stats['median'], w, label='Median', color='#ffc000', edgecolor='white')
ax.set_xticks(x)
ax.set_xticklabels(stats.index, rotation=25, ha='right')
ax.set_title('Mean vs Median Selling Price by Brand', fontsize=17, fontweight='bold', pad=15)
ax.set_xlabel('Brand', fontsize=13)
ax.set_ylabel(f'Price ({RS} Lakhs)', fontsize=13)
ax.legend(fontsize=12)
for bar in list(b1)+list(b2):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
            f'{RS}{bar.get_height():.1f}L', ha='center', fontsize=8)
plt.tight_layout()
plt.savefig(REPORTS_DIR + '17_brand_price_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 17_brand_price_comparison.png")

# Save stats table 
full_stats = (df_dekho[df_dekho['brand'].isin(top_brands)]
                .groupby('brand')['price_lakh']
                .agg(['mean','median','min','max','count'])
                .round(2).sort_values('median', ascending=False))
full_stats.columns = ['Avg(L)','Median(L)','Min(L)','Max(L)','Count']
full_stats.to_csv(PROC_DIR + 'brand_pricing_stats.csv')
print("\nBrand Pricing Summary:")
print(full_stats.to_string())

print("\n" + "="*55)
print("  All done! Pricing analysis complete!")
print("="*55)
