import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import pandas as pd
import os

def train_and_predict(stock):

    if stock == "":
        stock = "AAPL"

    df = yf.download(stock, period="5y")

    if df.empty:
        raise Exception("Invalid stock symbol")

    data = df[['Close']]
    data['Future'] = data['Close'].shift(-30)

    X = data[:-30][['Close']]
    y = data[:-30]['Future']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    model = LinearRegression()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    if not os.path.exists("static"):
        os.makedirs("static")

    plt.figure(figsize=(10,5))
    plt.plot(y_test.values, label="Actual")
    plt.plot(preds, label="Predicted")
    plt.legend()
    plt.savefig("static/plot.png")
    plt.close()

    return "static/plot.png"
