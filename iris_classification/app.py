from flask import Flask, request, render_template
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd

app = Flask(__name__)

# Charger le CSV local
df = pd.read_csv('Iris.csv')

# Supprimer la colonne Id (inutile)
df = df.drop('Id', axis=1)

# Séparer les features et la cible
X = df.drop('Species', axis=1)
y = df['Species']

# Division train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

# Fonction pour le modèle KNN
def get_knn_model(metric='euclidean'):
    model = KNeighborsClassifier(n_neighbors=3, metric=metric)
    model.fit(X_train, y_train)
    return model

@app.route('/')
def index():
    return render_template('form.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        features = [
            float(request.form['sepal_length']),
            float(request.form['sepal_width']),
            float(request.form['petal_length']),
            float(request.form['petal_width'])
        ]
        metric = request.form['metric']
        model = get_knn_model(metric)
        prediction = model.predict([features])[0]
        return render_template('form.html', result=prediction, metric=metric)
    except Exception as e:
        return f"Erreur : {e}"

if __name__ == '__main__':
    app.run(debug=True)
