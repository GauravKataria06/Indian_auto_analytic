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

#  Plot 1: EV / CNG listings trend over years (CarDekho) 
print("[1/5] EV & CNG Growth Trend...")
df_ev = df_dekho[df_dekho['fuel'].str.lower().isin(['electric','cng'])]

if not df_ev.empty:
    ev_trend = (df_ev.groupby(['year','fuel'])
                  .size().unstack(fill_value=0))
    ev_trend = ev_trend[ev_trend.index >= 2015]

    fig, ax = plt.subplots(figsize=(13, 6))
    cols = ev_trend.columns.tolist()
    for i, (col, color) in enumerate(zip(cols, ['#70ad47','#ffc000'])):
        ax.bar(ev_trend.index + i*0.4, ev_trend[col],
               width=0.4, label=col.upper(), color=color, edgecolor='white')
    ax.set_title('EV & CNG Car Listings Growth (2015-2024)', fontsize=17, fontweight='bold', pad=15)
    ax.set_xlabel('Year', fontsize=13)
    ax.set_ylabel('Number of Listings', fontsize=13)
    ax.legend(title='Fuel Type', fontsize=11)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR + '18_ev_cng_growth.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved: 18_ev_cng_growth.png")
else:
    print("  No EV/CNG data found — skipping.")

#  Plot 2: Body Type Distribution (cars_ds_final) 
print("[2/5] Body Type Distribution - New Cars...")
body_dist = df_specs['Body_Type'].str.title().value_counts().head(8)

fig, ax = plt.subplots(figsize=(13, 6))
bars = ax.bar(body_dist.index, body_dist.values,
              color=PALETTE[:len(body_dist)], edgecolor='white')
ax.set_title('Body Type Distribution - New Car Market', fontsize=17, fontweight='bold', pad=15)
ax.set_xlabel('Body Type', fontsize=13)
ax.set_ylabel('Number of Variants', fontsize=13)
ax.tick_params(axis='x', rotation=25)
for bar, val in zip(bars, body_dist.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
            str(val), ha='center', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig(REPORTS_DIR + '19_body_type_new.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 19_body_type_new.png")

#  Plot 3: Price Range by Body Type 
print("[3/5] Price Range by Body Type...")
top_bodies = df_specs['Body_Type'].value_counts().head(6).index
df_body    = df_specs[
    df_specs['Body_Type'].isin(top_bodies) &
    df_specs['Price_Lakh'].notna() &
    (df_specs['Price_Lakh'] < 300)
].copy()

fig, ax = plt.subplots(figsize=(13, 6))
# hue=x + legend=False fixes the seaborn FutureWarning
sns.boxplot(data=df_body, x='Body_Type', y='Price_Lakh',
            hue='Body_Type', order=top_bodies,
            palette=PALETTE[:len(top_bodies)],
            legend=False, ax=ax)
ax.set_title('Price Range by Car Body Type (New Cars)', fontsize=17, fontweight='bold', pad=15)
ax.set_xlabel('Body Type', fontsize=13)
ax.set_ylabel(f'Ex-Showroom Price ({RS} Lakhs)', fontsize=13)
ax.tick_params(axis='x', rotation=25)
plt.tight_layout()
plt.savefig(REPORTS_DIR + '20_price_by_body.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 20_price_by_body.png")

#  Plot 4: Fuel Type — Used vs New market comparison 
print("[4/5] Fuel Type Comparison - Used vs New market...")
fuel_used = df_dekho['fuel'].str.title().value_counts(normalize=True).head(5) * 100
fuel_new  = df_india['Fuel_Type'].str.title().value_counts(normalize=True).head(5) * 100
all_fuels = sorted(set(fuel_used.index) | set(fuel_new.index))

x, w = np.arange(len(all_fuels)), 0.35
fig, ax = plt.subplots(figsize=(13, 6))
ax.bar(x-w/2, [fuel_used.get(f, 0) for f in all_fuels], w,
       label='Used Market', color='#1f4e79', edgecolor='white')
ax.bar(x+w/2, [fuel_new.get(f, 0) for f in all_fuels],  w,
       label='New Market',  color='#ffc000', edgecolor='white')
ax.set_xticks(x)
ax.set_xticklabels(all_fuels, rotation=20)
ax.set_title('Fuel Type Share - Used vs New Car Market (%)', fontsize=17, fontweight='bold', pad=15)
ax.set_xlabel('Fuel Type', fontsize=13)
ax.set_ylabel('Market Share (%)', fontsize=13)
ax.legend(fontsize=12)
plt.tight_layout()
plt.savefig(REPORTS_DIR + '21_fuel_used_vs_new.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 21_fuel_used_vs_new.png")

# Plot 5: Service Cost by Brand (car_dataset_india) 
print("[5/5] Service Cost by Brand...")
top_brands = df_india['Brand'].value_counts().head(8).index
svc_data   = (df_india[df_india['Brand'].isin(top_brands)]
                .groupby('Brand')['Service_Cost']
                .mean()
                .sort_values(ascending=False))

fig, ax = plt.subplots(figsize=(13, 6))
bars = ax.bar(svc_data.index, svc_data.values,
              color=PALETTE[:len(svc_data)], edgecolor='white')
ax.set_title('Average Service Cost by Brand', fontsize=17, fontweight='bold', pad=15)
ax.set_xlabel('Brand', fontsize=13)
ax.set_ylabel(f'Avg Service Cost ({RS})', fontsize=13)
ax.tick_params(axis='x', rotation=25)
for bar, val in zip(bars, svc_data.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+50,
            f'{RS}{val:,.0f}', ha='center', fontsize=9, fontweight='bold')
plt.tight_layout()
plt.savefig(REPORTS_DIR + '22_service_cost_brand.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved: 22_service_cost_brand.png")

print("\n" + "="*55)
print("  All done! EV & Segment analysis complete!")
print("="*55)
