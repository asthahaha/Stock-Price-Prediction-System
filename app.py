from flask import Flask, render_template, request
from model import train_and_predict

app = Flask(__name__)

@app.route("/", methods=["GET","POST"])
def index():
    image = None
    if request.method == "POST":
        stock = request.form.get("stock","AAPL")
        image = train_and_predict(stock)
    return render_template("index.html", image=image)

if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)
