
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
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

#  Plot 1: Market Share Donut — Used Car Market 
print("[1/5] Market Share Donut...")
market_share = df_dekho['brand'].value_counts(normalize=True).head(8) * 100

fig, ax = plt.subplots(figsize=(10, 8))
wedges, texts, autotexts = ax.pie(
    market_share.values, labels=market_share.index,
    autopct='%1.1f%%', colors=PALETTE, startangle=90,
    pctdistance=0.82, wedgeprops={'edgecolor':'white','linewidth':2.5}
)
for at in autotexts:
    at.set_fontsize(11); at.set_fontweight('bold')
ax.add_artist(plt.Circle((0,0), 0.65, fc='white'))
ax.text(0, 0, 'Market\nShare', ha='center', va='center',
        fontsize=14, fontweight='bold', color='#1f4e79')
ax.set_title('Indian Used Car Market Share by Brand', fontsize=17, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(REPORTS_DIR + '07_market_share_donut.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 07_market_share_donut.png")

# Plot 2: Price Segment Distribution — CarDekho 
print("[2/5] Price Segment Distribution...")
df_dekho['price_segment'] = pd.Categorical(df_dekho['price_segment'],
    categories=['<₹3L','₹3–6L','₹6–10L','₹10–15L','₹15–25L','₹25–50L','₹50L+'], ordered=True)
seg_counts = df_dekho['price_segment'].value_counts().reindex(
    ['<₹3L','₹3–6L','₹6–10L','₹10–15L','₹15–25L','₹25–50L','₹50L+'])

fig, ax = plt.subplots(figsize=(13, 6))
bars = ax.bar(seg_counts.index, seg_counts.values,
              color=PALETTE[:len(seg_counts)], edgecolor='white', width=0.65)
ax.set_title('Used Car Distribution by Price Segment in India', fontsize=17, fontweight='bold', pad=15)
ax.set_xlabel('Price Segment', fontsize=13)
ax.set_ylabel('Number of Cars', fontsize=13)
for bar, val in zip(bars, seg_counts.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5,
            f'{val:,}', ha='center', fontsize=10, fontweight='bold')
ax.tick_params(axis='x', rotation=20)
plt.tight_layout()
plt.savefig(REPORTS_DIR + '08_price_segments.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 08_price_segments.png")

# Plot 3: Brand × Price Segment Heatmap 
print("[3/5] Brand × Price Segment Heatmap...")
top_brands = df_dekho['brand'].value_counts().head(7).index
heat_df    = df_dekho[df_dekho['brand'].isin(top_brands)].copy()
heat_pivot = (heat_df.groupby(['brand','price_segment'], observed=True)
                .size().unstack(fill_value=0))

fig, ax = plt.subplots(figsize=(15, 7))
sns.heatmap(heat_pivot, annot=True, fmt='d', cmap='Blues',
            linewidths=0.5, linecolor='white', ax=ax, annot_kws={'size':11})
ax.set_title('Brand vs Price Segment — Volume Heatmap', fontsize=17, fontweight='bold', pad=15)
ax.set_xlabel('Price Segment', fontsize=13)
ax.set_ylabel('Brand', fontsize=13)
plt.tight_layout()
plt.savefig(REPORTS_DIR + '09_brand_price_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 09_brand_price_heatmap.png")

#  Plot 4: Resale Value Over Years (top 6 brands) 
print("[4/5] Resale Value by Brand Over Years...")
top6   = df_dekho['brand'].value_counts().head(6).index
df_top = df_dekho[df_dekho['brand'].isin(top6) & df_dekho['year'].between(2012, 2023)]
colors6 = dict(zip(top6, PALETTE))

fig, ax = plt.subplots(figsize=(14, 6))
for brand in top6:
    subset   = df_top[df_top['brand'] == brand]
    avg_yr   = subset.groupby('year')['price_lakh'].mean()
    ax.plot(avg_yr.index, avg_yr.values, marker='o', linewidth=2.2,
            label=brand, color=colors6[brand], markersize=6)
ax.set_title('Average Resale Price by Year — Brand Comparison', fontsize=17, fontweight='bold', pad=15)
ax.set_xlabel('Year of Manufacture', fontsize=13)
ax.set_ylabel('Avg Selling Price (₹ Lakhs)', fontsize=13)
ax.legend(title='Brand', fontsize=11)
plt.tight_layout()
plt.savefig(REPORTS_DIR + '10_resale_value_brand.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 10_resale_value_brand.png")

#  Plot 5: Top Brands in New Car Market (car_dataset_india) 
print("[5/5] Top Brands — New Car Market...")
brand_india = df_india['Brand'].value_counts().head(10)

fig, ax = plt.subplots(figsize=(13, 6))
sns.barplot(x=brand_india.index, y=brand_india.values, palette='Blues_r', ax=ax)
ax.set_title('Top Brands — New Car Market India (10,000 Cars)', fontsize=17, fontweight='bold', pad=15)
ax.set_xlabel('Brand', fontsize=13)
ax.set_ylabel('Count', fontsize=13)
ax.tick_params(axis='x', rotation=30)
for i, val in enumerate(brand_india.values):
    ax.text(i, val+5, str(val), ha='center', fontsize=10, fontweight='bold')
plt.tight_layout()
plt.savefig(REPORTS_DIR + '11_new_market_brands.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 11_new_market_brands.png")

#  Save stats 
df_dekho.to_csv(PROC_DIR + 'dekho_with_segments.csv', index=False)

print("\n" + "="*55)
print("  ✅  Brand market analysis complete!")
print("="*55)
