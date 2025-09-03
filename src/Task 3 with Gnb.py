#!/usr/bin/env python
# coding: utf-8

# In[1]:


#Importing the Required Libraries
import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import matplotlib.pyplot as plt # MATLAB-like way of plotting
# sklearn package for machine learning in python:
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.datasets import make_classification
from sklearn.preprocessing import LabelEncoder


# In[2]:


# Read data
df = pd.read_csv("D:/Prashant Uni/C & T of AI/nba_rookie_data.csv")


# In[3]:


# Dropping NA values
df = df.dropna()


# In[4]:


# Printing a snippet of data for better understanding
print(df.head(), '\n')


# In[5]:


# Label Encoding categorical features
for i in range(0, 21):
       df[df.columns[i]] = LabelEncoder().fit_transform(df.iloc[:, i])


# In[6]:


# Allocating the dataframe variables in I/O dataframes.
X = df.iloc[:, 0:20].values  # Assuming columns 0 to 19 are features
y = df.iloc[:, 20].values  # Assuming column 20 is the target


# In[7]:


# spliting the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=1/3)


# In[8]:


# Fitting the data into the model
gnb = GaussianNB()
gnb.fit(X_train, y_train)


# In[9]:


# Model Evaluaton using Accuracy
print('Our Accuracy is %.2f' % gnb.score(X_test, y_test))
# number of mislabeled points
print('Number of mislabeled points out of a total %d points : %d'
% (X_test.shape[0], (y_test != gnb.predict(X_test)).sum()))


# # Various attempts to find the average and increase efficiency.
# 
# The model was tested thoroughly using a variety of methods, like changing the split of data into test and train sets. The number of features was also changed numerous times but the best accuracy with minimum fluctuations was acheived by the above model configuration.

# In[10]:


# Visualizing the model using Scatter plot
fig1, ax1 = plt.subplots()
ax1.scatter(X_test[:,2], y_test, color='blue')
ax1.scatter(X_test[:,2], gnb.predict(X_test), color='red', marker='*')
ax1.scatter(X_test[:,2], gnb.predict_proba(X_test)[:,1], color='green', marker='.')
ax1.set_xlabel('Points per game')
ax1.set_ylabel('Target_5yrs')


# In[ ]:




