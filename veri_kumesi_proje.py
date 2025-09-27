# -*- coding: utf-8 -*-
"""
Created on Sat Sep 27 11:43:28 2025

@author: avser
"""

#1.kutuphaneler
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

#2.veri onisleme
#2.1.veri yukleme
veriler = pd.read_csv('odev_tenis.csv')
#pd.read_csv("veriler.csv")
#test
print(veriler)

#eksik veriler
#sci - kit learn



#encoder: Kategorik -> Numeric
outl = veriler.iloc[:,:1].values
print(outl)

from sklearn import preprocessing

le = preprocessing.LabelEncoder()

outl[:,0] = le.fit_transform(veriler.iloc[:,0])

print(outl)

ohe = preprocessing.OneHotEncoder()
outl = ohe.fit_transform(outl).toarray()
print(outl)

#encoder: Kategorik -> Numeric
w = veriler.iloc[:,-2:-1].values
print(w)

from sklearn import preprocessing

le = preprocessing.LabelEncoder()

w[:,0] = le.fit_transform(veriler.iloc[:,-2])

print(w)

ohe = preprocessing.OneHotEncoder()
w = ohe.fit_transform(w).toarray()
print(w)

#encoder: Kategorik -> Numeric
p = veriler.iloc[:,-1:].values
print(p)

from sklearn import preprocessing

le = preprocessing.LabelEncoder()

p[:,-1] = le.fit_transform(veriler.iloc[:,-1])

print(p)

ohe = preprocessing.OneHotEncoder()
p = ohe.fit_transform(p).toarray()
print(p)

havadurumu = pd.DataFrame(data=outl, index = range(14), columns = ["sunny","overcast","rainy"])

sonveriler = pd.concat([havadurumu,veriler.iloc[:,1:3]],axis=1)
wsonuc = pd.DataFrame(data=w[:,:1], index = range(14),columns = ["windy"])
psonuc = pd.DataFrame(data=p[:,:1],index = range(14),columns = ["play"])
sonveriler = pd.concat([wsonuc,sonveriler],axis=1)
sonveriler = pd.concat([wsonuc,psonuc],axis=1)
sonveriler = pd.concat([sonveriler,havadurumu],axis=1)
sonveriler = pd.concat([sonveriler,veriler.iloc[:,1:3]],axis=1)




#verilerin egitim ve test icin bolunmesi
from sklearn.model_selection import train_test_split

x_train, x_test,y_train,y_test = train_test_split(sonveriler.iloc[:,:-1],sonveriler.iloc[:,-1:],test_size=0.33, random_state=0)

from sklearn.linear_model import LinearRegression
regressor = LinearRegression()
regressor.fit(x_train, y_train)

y_pred = regressor.predict(x_test)



import statsmodels.api as sm

X = np.append(arr =np.ones((14,1)).astype(int),values=sonveriler.iloc[:,:-1], axis=1)

X_l = sonveriler.iloc[:,[0,1,2,3,4,5]].values
X_l = np.array(X_l,dtype=float)
model = sm.OLS(sonveriler.iloc[:,-1:],X_l).fit()
print(model.summary())

sonveriler = sonveriler.iloc[:,1:]

X = np.append(arr =np.ones((14,1)).astype(int),values=sonveriler.iloc[:,:-1], axis=1)

X_l = sonveriler.iloc[:,[0,1,2,3,4]].values
X_l = np.array(X_l,dtype=float)
model = sm.OLS(sonveriler.iloc[:,-1:],X_l).fit()
print(model.summary())

x_train = x_train.iloc[:,1:]
x_test = x_test.iloc[:,1:]

regressor.fit(x_train, y_train)

y_pred = regressor.predict(x_test)

'''
ufak bir trick şu kodu kullansak kodumuz acaip kısalıcaktı.

from sklearn import preprocessing

veriler2 = veriler.apply(preprocessing.LabelEncoder().fit_transform())

kodu hepsine uygular

'''
