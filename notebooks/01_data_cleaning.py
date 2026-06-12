
import pandas as pd
import numpy as np
import os

RAW_DIR  = '../data/raw/'
PROC_DIR = '../data/processed/'
os.makedirs(PROC_DIR, exist_ok=True)

# Dataset loading
print("Loading datasets...")
df_specs   = pd.read_csv(RAW_DIR + 'cars_ds_final.csv')
df_sales   = pd.read_csv(RAW_DIR + 'Auto_Sales_data.csv')
df_dekho   = pd.read_csv(RAW_DIR + 'CAR_DETAILS_FROM_CAR_DEKHO.csv')
df_india   = pd.read_csv(RAW_DIR + 'car_dataset_india.csv')

print(f"  cars_ds_final          : {df_specs.shape}")
print(f"  Auto_Sales_data        : {df_sales.shape}")
print(f"  CAR_DETAILS_CAR_DEKHO  : {df_dekho.shape}")
print(f"  car_dataset_india      : {df_india.shape}")

# CLEAN 1 — cars_ds_final  (1276 rows, 141 cols — specs of new Indian cars)
# Key cols: Make, Model, Variant, Ex-Showroom_Price, Fuel_Type,
#           Body_Type, Displacement, Power, Torque, ARAI_Certified_Mileage

print("\n[1/4] Cleaning cars_ds_final...")
df_specs = df_specs.drop(columns=['Unnamed: 0'], errors='ignore')
df_specs.drop_duplicates(inplace=True)

# Forward-fill Make (it has 75 nulls — blank cells for same brand rows)
df_specs['Make'] = df_specs['Make'].fillna(method='ffill')

# Clean Ex-Showroom_Price → numeric (remove "Rs. " and commas)
df_specs['Price_Numeric'] = (df_specs['Ex-Showroom_Price']
                               .str.replace('Rs.', '', regex=False)
                               .str.replace(',', '', regex=False)
                               .str.strip())
df_specs['Price_Numeric'] = pd.to_numeric(df_specs['Price_Numeric'], errors='coerce')
df_specs['Price_Lakh']    = (df_specs['Price_Numeric'] / 100000).round(2)

# Clean ARAI_Certified_Mileage → numeric
df_specs['Mileage_Num'] = (df_specs['ARAI_Certified_Mileage']
                             .str.extract(r'([\d.]+)')[0])
df_specs['Mileage_Num'] = pd.to_numeric(df_specs['Mileage_Num'], errors='coerce')

# Keep only useful columns
specs_keep = ['Make','Model','Variant','Fuel_Type','Body_Type','Displacement',
              'Power','Torque','Mileage_Num','Price_Lakh','Seating_Capacity',
              'Drivetrain','Emission_Norm','Gears','City_Mileage',
              'Engine_Type','Turbocharger']
df_specs_clean = df_specs[[c for c in specs_keep if c in df_specs.columns]].copy()
df_specs_clean.dropna(subset=['Make','Model','Price_Lakh'], inplace=True)

print(f"  Cleaned shape: {df_specs_clean.shape}")
df_specs_clean.to_csv(PROC_DIR + 'cleaned_specs.csv', index=False)

# CLEAN 2 — Auto_Sales_data  (2747 rows — global order-level sales data)
# Key cols: SALES, ORDERDATE, PRODUCTLINE, COUNTRY, DEALSIZE, QUANTITYORDERED

print("\n[2/4] Cleaning Auto_Sales_data...")
df_sales.drop_duplicates(inplace=True)

# Parse date
df_sales['ORDERDATE'] = pd.to_datetime(df_sales['ORDERDATE'], dayfirst=True, errors='coerce')
df_sales['Year']  = df_sales['ORDERDATE'].dt.year
df_sales['Month'] = df_sales['ORDERDATE'].dt.month

# Drop PII columns not needed for analysis
df_sales.drop(columns=['PHONE','ADDRESSLINE1','CONTACTLASTNAME',
                        'CONTACTFIRSTNAME'], inplace=True, errors='ignore')
df_sales.dropna(subset=['SALES','ORDERDATE'], inplace=True)

print(f"  Cleaned shape: {df_sales.shape}")
df_sales.to_csv(PROC_DIR + 'cleaned_sales.csv', index=False)

# CLEAN 3 — CAR_DETAILS_FROM_CAR_DEKHO  (4340 rows — Indian used cars)
# Key cols: name, year, selling_price, km_driven, fuel, transmission, owner

print("\n[3/4] Cleaning CAR_DETAILS_FROM_CAR_DEKHO...")
df_dekho.drop_duplicates(inplace=True)

# Extract brand from name 
df_dekho['brand'] = df_dekho['name'].str.split().str[0].str.strip().str.title()

# Standardise brand names
brand_map = {'Maruti': 'Maruti Suzuki', 'Land': 'Land Rover'}
df_dekho['brand'] = df_dekho['brand'].replace(brand_map)

# Filter valid years and prices
df_dekho = df_dekho[df_dekho['year'].between(2000, 2025)]
df_dekho = df_dekho[df_dekho['selling_price'] > 0]
df_dekho = df_dekho[df_dekho['km_driven'] > 0]

# Add price in lakhs
df_dekho['price_lakh'] = (df_dekho['selling_price'] / 100000).round(2)

# Add car age
df_dekho['car_age'] = 2025 - df_dekho['year']

# Price segment buckets
bins   = [0, 3, 6, 10, 15, 25, 50, 9999]
labels = ['<₹3L','₹3–6L','₹6–10L','₹10–15L','₹15–25L','₹25–50L','₹50L+']
df_dekho['price_segment'] = pd.cut(df_dekho['price_lakh'], bins=bins, labels=labels)

df_dekho.dropna(subset=['brand','year','selling_price'], inplace=True)

print(f"  Cleaned shape: {df_dekho.shape}")
print(f"  Brands found: {sorted(df_dekho['brand'].unique())}")
df_dekho.to_csv(PROC_DIR + 'cleaned_dekho.csv', index=False)

# CLEAN 4 — car_dataset_india  (10000 rows — synthetic India car data)
# Key cols: Brand, Model, Year, Fuel_Type, Transmission, Price, Mileage,
#           Engine_CC, Seating_Capacity, Service_Cost

print("\n[4/4] Cleaning car_dataset_india...")
df_india.drop_duplicates(inplace=True)
df_india.drop(columns=['Car_ID'], inplace=True, errors='ignore')

df_india = df_india[df_india['Price'] > 0]
df_india = df_india[df_india['Year'].between(2000, 2025)]

df_india['price_lakh']  = (df_india['Price'] / 100000).round(2)
df_india['car_age']     = 2025 - df_india['Year']

bins_i   = [0, 3, 6, 10, 15, 25, 50, 9999]
df_india['price_segment'] = pd.cut(df_india['price_lakh'], bins=bins_i, labels=labels)

print(f"  Cleaned shape: {df_india.shape}")
print(f"  Brands: {sorted(df_india['Brand'].unique())}")
df_india.to_csv(PROC_DIR + 'cleaned_india.csv', index=False)

print("\n" + "="*55)
print("  ✅  All 4 datasets cleaned and saved to data/processed/")
print("="*55)
