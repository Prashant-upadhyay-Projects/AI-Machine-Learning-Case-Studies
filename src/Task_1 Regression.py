#!/usr/bin/env python
# coding: utf-8

# In[1]:


#Importing the Required Libraries
import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O
import matplotlib.pyplot as plt # MATLAB-like way of plotting


# In[2]:


# sklearn package for machine learning in python:
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# In[3]:


# read data 
df = pd.read_csv('D:/Prashant Uni/C & T of AI/houseprice_data.csv') 


# In[4]:


# Printing a snippet of data to understand the nature of data.
print(df.head()) # print first 5 rows of data


# In[5]:


# Allocating the dataframe variables in I/O dataframes.
X = df.iloc[:, 1:].values # inputs 
y = df.iloc[:, 0].values # output price


# In[6]:


# Splitting the data into training and test sets:
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.30)


# In[7]:


# fit the linear regression line to the training data:
regr = LinearRegression()
regr.fit(X_train, y_train)


# In[8]:


# Model evaluation using various coefficients
# The coefficients
print('Coefficients: ', regr.coef_)
# The intercept
print('Intercept: ', regr.intercept_)
# The mean squared error
print('Mean squared error: %.8f'
% mean_squared_error(y_test, regr.predict(X_test)))
# The R^2 value:
print('Coefficient of determination: %.2f'
% r2_score(y_test, regr.predict(X_test)))


# # Various attempts to find the average and increase efficiency.
# 
# 1st attempt: X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 1/3,
# random_state = 0)
# 
# Coefficient of determination: 0.69
# 
# 
# 2nd attempt: X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 1/3)
# 
# Coefficient of determination: 0.70
# 
# 
# 3rd attempt: X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 1/4)
# 
# Coefficient of determination: 0.70
#   
# 4th attempt: X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 1/4, random_state =0)
# 
# Coefficient of determination: 0.69
# 
# 
# 5th attempt: X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.30)
# 
# Coefficient of determination: 0.71
# 
# 6th attempt: X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.20)
# 
# Coefficient of determination: 0.69
# 

# In[9]:


print('Predict single value: ', regr.predict(np.array([[3,1,1180,5650,1,0,0,3,7,1180,0,1955,0,98178,47.5112,-122.257,1340,5650]])))


# In[10]:


#Visualization using 3d plot for multiple linear regression:
fig1 = plt.figure(figsize=(8,16))
ax1 = fig1.add_subplot(111, projection = '3d')
ax1.scatter(X[:,4], X[:,1], y, color = 'blue')
X1, X2 = np.meshgrid(range(0,4), range(0,8))
# plot the plane
Z = regr.coef_[0]*X1+regr.coef_[1]*X2+regr.intercept_
ax1.plot_surface(X1, X2, Z, alpha=0.5)
ax1.azim = 50
ax1.dist = 15
ax1.elev = 10
ax1.set_xlabel('Floors')
ax1.set_ylabel('Bathroom')
ax1.set_zlabel('Prices')
fig1.tight_layout(pad=-2.0)


# In[ ]:




