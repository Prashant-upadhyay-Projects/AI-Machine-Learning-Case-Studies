#!/usr/bin/env python
# coding: utf-8

# In[1]:


#Importing the Required Libraries
import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import matplotlib.pyplot as plt # MATLAB-like way of plotting
from matplotlib.colors import Normalize, ListedColormap


# In[2]:


# sklearn package for machine learning in python:
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder


# In[3]:


# read data 
df = pd.read_csv("D:/Prashant Uni/C & T of AI/nba_rookie_data.csv")


# In[4]:


# Dropping NA values
df = df.dropna()


# In[5]:


# Printing a snippet of data for better understanding
print(df.head(), '\n')


# In[6]:


# Normalizing the data using Label Encoder
for i in range(0,21):
    df[df.columns[i]] = LabelEncoder().fit_transform(df.iloc[:, i])


# In[7]:


# Allocating the dataframe variables in I/O dataframes.
X = df.iloc[:,0:20].values
y = df.iloc[:, 20].values


# In[8]:


# spliting the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4)


# In[9]:


# Setting up the Artificial Neural Network architecture
mlp = MLPClassifier(hidden_layer_sizes=(10,50,20),
activation="tanh" , max_iter=2000)
mlp.fit(X_train, y_train)


# In[10]:


# Model Evaluaton using Accuracy
print('Our Accuracy is %.2f' % mlp.score(X_test, y_test))
print('Number of mislabeled points out of a total %d points : %d'
% (X_test.shape[0], (y_test != mlp.predict(X_test)).sum()))


# # Various attempts to find the average and increase efficiency.
# 
# The model was tested thoroughly using a variety of methods, like changing the number of layers and their sizes. The number of features was also changed numerous times but the best accuracy with minimum fluctuations was acheived by the above model configuration.

# In[11]:


# Visualizing the model using Scatter plot
fig1, ax1 = plt.subplots()
ax1.scatter(X_test[:,2], y_test, color='blue')
ax1.scatter(X_test[:,2], mlp.predict(X_test), color='red', marker='*')
ax1.scatter(X_test[:,2], mlp.predict_proba(X_test)[:,1], color='green', marker='.')
ax1.set_xlabel('Points per game')
ax1.set_ylabel('Target_5yrs')


# In[ ]:





# In[ ]:




