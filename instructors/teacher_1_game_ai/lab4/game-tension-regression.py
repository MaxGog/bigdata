from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.svm import SVR
import matplotlib.pyplot as plt

df = pd.read_csv(Path(__file__).resolve().with_name("game-ai-dialogues.csv"))
df = df.tail(100)
print(df[['id', 'situation', 'tension']])


def predict_value(svr_lin: SVR, svr_poly: SVR, svr_rbf: SVR, x):
    x = np.reshape(x, (-1, 1))
    return svr_lin.predict(x)[0], svr_poly.predict(x)[0], svr_rbf.predict(x)[0]


def train(steps, values):
    """
    SVM - Support Vector Machine (Метод опорных векторов)
    SVR - Support Vector Regression (Регрессия опорных векторов)
    Подробнее: https://scikit-learn.org/stable/modules/svm.html
    """
    steps = np.reshape(steps, (len(steps), 1))
    svr_lin = SVR(kernel='linear', C=1e3)                # линейная функция
    svr_poly = SVR(kernel='poly', C=1e3, degree=2)       # полиномиальная функция
    svr_rbf = SVR(kernel='rbf', C=1e3, gamma=0.1)        # радиальная базисная функция
    svr_lin.fit(steps, values)
    svr_poly.fit(steps, values)
    svr_rbf.fit(steps, values)

    plt.figure(figsize=(10, 6))
    plt.scatter(steps, values, color='black', label='Data')
    plt.plot(steps, svr_lin.predict(steps), color='red', label='Linear model')
    plt.plot(steps, svr_poly.predict(steps), color='green', label='Polynomial model')
    plt.plot(steps, svr_rbf.predict(steps), color='blue', label='RBF model')
    plt.xlabel('Game step (id)')
    plt.ylabel('Tension')
    plt.title('Support Vector Regression: game tension trend')

    return svr_lin, svr_poly, svr_rbf


svr_lin, svr_poly, svr_rbf = train(df['id'], df['tension'])

newstep = 101
new_pred = predict_value(svr_lin, svr_poly, svr_rbf, newstep)
plt.scatter(newstep, new_pred[0], color='red', marker='x', label='Linear prediction')
plt.scatter(newstep, new_pred[1], color='green', marker='x', label='Polynomial prediction')
plt.scatter(newstep, new_pred[2], color='blue', marker='x', label='RBF prediction')
print(f"Шаг {newstep}: linear={new_pred[0]:.1f}, poly={new_pred[1]:.1f}, rbf={new_pred[2]:.1f}")

to_step = 111
for i in range(newstep + 3, to_step, 3):
    new_pred = predict_value(svr_lin, svr_poly, svr_rbf, i)
    plt.scatter(i, new_pred[0], color='red', marker='x')
    plt.scatter(i, new_pred[1], color='green', marker='x')
    plt.scatter(i, new_pred[2], color='blue', marker='x')
    print(f"Шаг {i}: linear={new_pred[0]:.1f}, poly={new_pred[1]:.1f}, rbf={new_pred[2]:.1f}")

plt.legend()
plt.savefig(Path(__file__).resolve().with_name("game-tension-forecast.png"), dpi=150)
plt.show()
