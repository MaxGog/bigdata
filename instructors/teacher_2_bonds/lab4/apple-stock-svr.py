from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.svm import SVR 
import matplotlib.pyplot as plt

df = pd.read_csv(Path(__file__).resolve().with_name("apple-stock-prices.csv")) #Изменить под свой датасет
df = df.tail(100) #last 100 rows
print(df)

def predict_value(svr_lin: SVR, svr_poly: SVR, svr_rbf: SVR, x):
    x = np.reshape(x, (-1, 1))
    return svr_lin.predict(x)[0], svr_poly.predict(x)[0], svr_rbf.predict(x)[0]

def train(dates, prices):
    """
    SVM - Support Vector Machine (Метод опорных векторов)
    SVR - Support Vector Regression (Регрессия опорных векторов)
    Подробнее о функциях: https://scikit-learn.org/stable/modules/svm.html
    
    """
    dates = np.reshape(dates, (len(dates), 1))
    svr_lin = SVR(kernel='linear', C=1e3) #linear function SVR (Линейная функция)
    svr_poly = SVR(kernel='poly', C=1e3, degree=2) #polynomial function SVR (Полиноминальная функция)
    svr_rbf = SVR(kernel='rbf', C=1e3, gamma=0.1) #radial basis function SVR (Радиальная базисная функция)
    svr_lin.fit(dates, prices)
    svr_poly.fit(dates, prices)
    svr_rbf.fit(dates, prices)
    
    plt.scatter(dates, prices, color='black', label='Data')
    plt.plot(dates, svr_lin.predict(dates), color='red', label='Linear model')
    plt.plot(dates, svr_poly.predict(dates), color='green', label='Polynominal model')
    plt.plot(dates, svr_rbf.predict(dates), color='blue', label='RBF model')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.title('Support Vector Regression')
    plt.legend()
    
    return svr_lin, svr_poly, svr_rbf #trained models
    

#Способы задания координат на оси 'X' #Изменить под свой датасет
df['Date_int'] = df['Date'].apply(lambda x: int(x.split('-')[1] + x.split('-')[2])) #Координаты на оси 'X' как часть даты
#df['Date'] = pd.to_numeric(df['Date'].str.replace('-','')) #Координаты на оси 'X' как полная дата
#df['index_col'] = df.index #Координаты на оси 'X' как pandas dataframe index
print(df)

svr_lin, svr_poly, svr_rbf = train(df['Date_int'], df['High']) #train on data #Изменить под свой датасет

newdate = 618
new_pred = predict_value(svr_lin, svr_poly, svr_rbf, newdate) #predict new points
plt.scatter(newdate, new_pred[0], color='red', label='Data')
plt.scatter(newdate, new_pred[1], color='green', label='Data')
plt.scatter(newdate, new_pred[2], color='blue', label='Data')

from_date = 620 #Изменить под свой датасет
to_date = 630 #Изменить под свой датасет
for i in range(newdate, to_date, 3):
    new_pred = predict_value(svr_lin, svr_poly, svr_rbf, i) #predict new points
    plt.scatter(i, new_pred[0], color='red', label='Data')
    plt.scatter(i, new_pred[1], color='green', label='Data')
    plt.scatter(i, new_pred[2], color='blue', label='Data')

plt.show()