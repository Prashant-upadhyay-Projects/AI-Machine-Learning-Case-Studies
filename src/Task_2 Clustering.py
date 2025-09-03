#!/usr/bin/env python
# coding: utf-8

# In[1]:


#Importing the Required Libraries
import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import matplotlib.pyplot as plt # MATLAB-like way of plotting
from matplotlib.colors import Normalize
from sklearn.metrics import silhouette_score


# In[2]:


# sklearn package for machine learning in python:
from sklearn.cluster import KMeans, MeanShift


# In[3]:


# read data
df = pd.read_csv("D:/Prashant Uni/C & T of AI/country_data.csv")


# In[4]:


# Removing NA values
df = df.dropna()


# In[5]:


# Printing a snippet of data to understand the nature of data.
print(df.head(), '\n')


# In[6]:


# Allocating the dataframe variables in Input dataframe
X = df.iloc[:, 1:].values


# In[7]:


# Constructing the model (using K-means)
model = KMeans(n_clusters = 2, n_init='auto',random_state = 5)
model.fit(X)
labels = model.labels_


# In[8]:


# Finding Cluster centroids
cluster_centers = model.cluster_centers_
# print the centre positions of the clusters
centers = model.cluster_centers_
print('Centroids:', centers, '\n')


# In[9]:


# Model evaluation using silhouette score
silhouette_avg = silhouette_score(X, labels)
print(f'Silhouette Score: {silhouette_avg}')


# # Various attempts to find the average and increase efficiency.
# 
# Silhouette score for 3 Clusters : 0.70
# Silhouette score for 4 Clusters : 0.59
# Silhouette score for 5 Clusters : 0.57
# Silhouette score for 6 and 7 Clusters : 0.59
# Silhouette score for 8 Clusters : 0.54
# Silhouette score for 9 and 10 Clusters : 0.52

# In[11]:


#Visualising the result in a 3D plot
fig = plt.figure(figsize=(8,6))
ax = fig.add_subplot(111, projection = '3d')
# store the normalisation of the color encodings
# based on the number of clusters
nm = Normalize(vmin = 0, vmax = len(centers)-1)
# plot the clustered data
scatter1 = ax.scatter(X[:, 0], X[:, 1], X[:,2],
c = model.predict(X), s = 50, cmap = 'plasma', norm = nm)
# plot the centroids using a for loop
for i in range(centers.shape[0]):
    ax.text(centers[i, 0], centers[i, 1], centers[i, 2],
        str(i), c = 'black',
            bbox=dict(boxstyle="round", facecolor='white',
                edgecolor='black'))
ax.azim = -60
ax.elev = 10
# make sure you choose the correct column names here!!!
ax.set_xlabel(df.columns[1])
ax.set_ylabel(df.columns[2])
ax.set_zlabel(df.columns[3])
# produce a legend with the unique colors from the scatter
legend1 = ax.legend(*scatter1.legend_elements(),
loc="center left", title="Clusters")
ax.add_artist(legend1)
fig.tight_layout(pad=-2.0)


# In[ ]:





# In[ ]:




