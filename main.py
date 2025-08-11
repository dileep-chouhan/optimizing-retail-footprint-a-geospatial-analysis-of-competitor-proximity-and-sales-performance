import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import geopandas as gpd
from shapely.geometry import Point
# --- 1. Synthetic Data Generation ---
# Generate synthetic data for store locations, competitor locations, and sales
np.random.seed(42)  # for reproducibility
num_stores = 50
num_competitors = 100
stores = pd.DataFrame({
    'StoreID': range(1, num_stores + 1),
    'Latitude': np.random.uniform(37, 38, num_stores),
    'Longitude': np.random.uniform(-122, -121, num_stores),
    'Sales': np.random.randint(10000, 100000, num_stores)
})
competitors = pd.DataFrame({
    'CompetitorID': range(1, num_competitors + 1),
    'Latitude': np.random.uniform(37, 38, num_competitors),
    'Longitude': np.random.uniform(-122, -121, num_competitors)
})
# --- 2. Data Cleaning and Preprocessing ---
# Create geospatial dataframes
stores['geometry'] = stores.apply(lambda row: Point(row['Longitude'], row['Latitude']), axis=1)
stores_gdf = gpd.GeoDataFrame(stores, geometry='geometry', crs="EPSG:4326")
competitors['geometry'] = competitors.apply(lambda row: Point(row['Longitude'], row['Latitude']), axis=1)
competitors_gdf = gpd.GeoDataFrame(competitors, geometry='geometry', crs="EPSG:4326")
# --- 3. Analysis ---
# Calculate distances to nearest competitor for each store
# This part is computationally expensive for large datasets. Consider optimization techniques for production.
stores_gdf['NearestCompetitorDistance'] = stores_gdf.geometry.distance(competitors_gdf.geometry.unary_union).apply(lambda x: x.meters)
#Analyze relationship between distance to nearest competitor and sales.
#Simple correlation for demonstration.  More sophisticated regression models could be used.
correlation = stores_gdf['NearestCompetitorDistance'].corr(stores_gdf['Sales'])
print(f"Correlation between distance to nearest competitor and sales: {correlation}")
# --- 4. Visualization ---
# Create a plot showing store and competitor locations
fig, ax = plt.subplots(1, 1, figsize=(10, 8))
stores_gdf.plot(ax=ax, color='blue', label='Stores', markersize=50, alpha=0.7)
competitors_gdf.plot(ax=ax, color='red', label='Competitors', markersize=20, alpha=0.5)
ax.set_title('Store and Competitor Locations')
ax.legend()
plt.savefig('store_competitor_locations.png')
print("Plot saved to store_competitor_locations.png")
#Plot sales vs distance to nearest competitor
plt.figure(figsize=(10,6))
plt.scatter(stores_gdf['NearestCompetitorDistance'], stores_gdf['Sales'])
plt.xlabel('Distance to Nearest Competitor (meters)')
plt.ylabel('Sales')
plt.title('Sales vs. Distance to Nearest Competitor')
plt.savefig('sales_vs_distance.png')
print("Plot saved to sales_vs_distance.png")