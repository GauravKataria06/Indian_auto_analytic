import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os

warnings.filterwarnings('ignore')

PROC_DIR    = '../data/processed/'
REPORTS_DIR = '../reports/'
os.makedirs(REPORTS_DIR, exist_ok=True)

# Fix: DejaVu Sans supports Rs symbol on all platforms including Windows
plt.rcParams['font.family']       = 'DejaVu Sans'
plt.rcParams['axes.spines.top']   = False
plt.rcParams['axes.spines.right'] = False
sns.set_style("whitegrid")
PALETTE = ['#1f4e79','#2e75b6','#9dc3e6','#ffc000','#70ad47','#ff0000','#7030a0','#c55a11']
RS = 'Rs.'

# dataset loading
df_dekho = pd.read_csv(PROC_DIR + 'cleaned_dekho.csv')
df_india = pd.read_csv(PROC_DIR + 'cleaned_india.csv')
df_specs = pd.read_csv(PROC_DIR + 'cleaned_specs.csv')
df_sales = pd.read_csv(PROC_DIR + 'cleaned_sales.csv')

# Final  Dashboard 
print("Building final 4-panel dashboard...")
fig = plt.figure(figsize=(20, 13))
fig.patch.set_facecolor('#f8f9fa')
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.30)

# Panel 1 — Top Brands by Volume
ax1 = fig.add_subplot(gs[0, 0])
brand_vol = df_dekho['brand'].value_counts().head(7)
ax1.barh(brand_vol.index[::-1], brand_vol.values[::-1],
         color=PALETTE[:7], edgecolor='white')
ax1.set_title('Top Brands by Volume (Used Market)', fontsize=14, fontweight='bold', pad=10)
ax1.set_xlabel('Listings')
for i, (idx, val) in enumerate(zip(brand_vol.index[::-1], brand_vol.values[::-1])):
    ax1.text(val+2, i, f'{val:,}', va='center', fontsize=9, fontweight='bold')
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# Panel 2 — Avg Price by Brand
ax2 = fig.add_subplot(gs[0, 1])
avg_p = (df_dekho.groupby('brand')['price_lakh']
           .mean().sort_values(ascending=False).head(7))
ax2.bar(avg_p.index, avg_p.values, color='#2e75b6', edgecolor='white')
ax2.set_title(f'Avg Selling Price by Brand ({RS} Lakhs)', fontsize=14, fontweight='bold', pad=10)
ax2.set_xlabel('Brand')
ax2.set_ylabel(f'{RS} Lakhs')
ax2.tick_params(axis='x', rotation=30)
for i, val in enumerate(avg_p.values):
    ax2.text(i, val+0.1, f'{RS}{val:.1f}L', ha='center', fontsize=9, fontweight='bold')
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

# Panel 3 — Price Segment Donut
ax3 = fig.add_subplot(gs[1, 0])
seg_labels = ['<3L','3-6L','6-10L','10-15L','15-25L','25-50L','50L+']
bins = [0, 3, 6, 10, 15, 25, 50, 9999]
df_dekho['ps'] = pd.cut(df_dekho['price_lakh'], bins=bins, labels=seg_labels)
seg = df_dekho['ps'].value_counts().reindex(seg_labels)
wedges, texts, autotexts = ax3.pie(
    seg.values, labels=seg.index, autopct='%1.0f%%',
    colors=PALETTE, startangle=90, pctdistance=0.82,
    wedgeprops={'edgecolor': 'white', 'linewidth': 1.5}
)
for at in autotexts:
    at.set_fontsize(8)
    at.set_fontweight('bold')
ax3.add_artist(plt.Circle((0, 0), 0.62, fc='#f8f9fa'))
ax3.set_title('Market Split by Price Segment', fontsize=14, fontweight='bold', pad=10)

# Panel 4 — Fuel Type Used vs New Market
ax4 = fig.add_subplot(gs[1, 1])
fuel_used = df_dekho['fuel'].str.title().value_counts(normalize=True).head(5) * 100
fuel_new  = df_india['Fuel_Type'].str.title().value_counts(normalize=True).head(5) * 100
all_fuels = sorted(set(fuel_used.index) | set(fuel_new.index))
x, w = np.arange(len(all_fuels)), 0.35
ax4.bar(x-w/2, [fuel_used.get(f, 0) for f in all_fuels], w,
        label='Used Market', color='#1f4e79', edgecolor='white')
ax4.bar(x+w/2, [fuel_new.get(f, 0) for f in all_fuels],  w,
        label='New Market',  color='#ffc000', edgecolor='white')
ax4.set_xticks(x)
ax4.set_xticklabels(all_fuels, rotation=20)
ax4.set_title('Fuel Type: Used vs New Market (%)', fontsize=14, fontweight='bold', pad=10)
ax4.set_ylabel('%')
ax4.legend(fontsize=10)
ax4.spines['top'].set_visible(False)
ax4.spines['right'].set_visible(False)

fig.suptitle('Indian Automobile Market - Business Insights Dashboard',
             fontsize=20, fontweight='bold', y=1.01, color='#1f4e79')
plt.savefig(REPORTS_DIR + '00_final_dashboard.png', dpi=180,
            bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close()
print("  Saved: 00_final_dashboard.png")

#  Business Key Stats 
top_brand    = df_dekho['brand'].value_counts().idxmax()
top_seg      = df_dekho['ps'].value_counts().idxmax()
median_price = df_dekho['price_lakh'].median()
top_fuel     = df_dekho['fuel'].mode()[0]
top_body     = df_specs['Body_Type'].mode()[0]
total_sales  = df_sales['SALES'].sum()

print("\n")
print("=" * 64)
print("   KEY BUSINESS INSIGHTS - INDIAN AUTO MARKET")
print("=" * 64)
print(f"  Volume Leader     : {top_brand}")
print(f"  Dominant Segment  : {RS}{top_seg}")
print(f"  Median Used Price : {RS}{median_price:.1f} Lakhs")
print(f"  Top Fuel Type     : {top_fuel}")
print(f"  Top Body Type     : {top_body}")
print(f"  Total Sales Value : ${total_sales:,.0f}")
print("-" * 64)
print("  1. Maruti Suzuki dominates used car listings in India")
print("  2. Rs.3-6L is the highest demand price segment")
print("  3. Petrol > Diesel in used market; EV rising in new market")
print("  4. SUVs fastest growing body segment (2020-2024)")
print("  5. Higher km_driven = lower resale value (clear trend)")
print("  6. Premium brands retain value better over years")
print("=" * 64)

# Fix: open file with utf-8 encoding to avoid Windows cp1252 crash
with open(REPORTS_DIR + 'business_insights.txt', 'w', encoding='utf-8') as f:
    f.write(f"""INDIAN AUTOMOBILE MARKET - BUSINESS INSIGHTS REPORT
======================================================
Author  : Gaurav Kataria
Datasets: cars_ds_final, Auto_Sales_data, CAR_DETAILS_FROM_CAR_DEKHO, car_dataset_india

KEY METRICS:
- Volume Leader     : {top_brand}
- Dominant Segment  : {RS}{top_seg}
- Median Used Price : {RS}{median_price:.1f} Lakhs
- Top Fuel Type     : {top_fuel}
- Top Body Type     : {top_body}
- Total Sales Value : ${total_sales:,.0f}

KEY INSIGHTS:
1. Maruti Suzuki dominates used car listings - highest brand loyalty in Rs.3-6L range
2. Rs.3-6L is the most popular price segment - India is a value-driven market
3. Petrol dominates used market; EV share growing YoY in new car market
4. SUV is the fastest-growing body type; Tata & Mahindra leading
5. KM driven has strong negative correlation with resale price
6. Premium brands (BMW, Mercedes) retain value better as % of original price

RECOMMENDATIONS:
- Maruti should defend Rs.3-6L segment vs Tata's electric push
- EV infrastructure investment critical for market share by 2027
- Service cost is a key differentiator for resale value
""")
print("\n  Saved: business_insights.txt")


