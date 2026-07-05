import pandas as pd
from sklearn.cluster import KMeans


customers = pd.DataFrame({
    "Age": [20,22,45,47,30,31],
    "Spent": [150,180,1200,1100,500,550]
})

model = KMeans(n_clusters=3)
model.fit(customers)
# print(customers)
print(model.labels_)
print(model.cluster_centers_)