import os
import numpy as np
from flask import Flask, request, render_template, redirect
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename

# Initialisation de l'application Flask
app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads/'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Charger le modèle CNN sauvegardé
model = load_model("cnn_cifar10_model.h5")

# Classes CIFAR-10
class_names = ['avion', 'automobile', 'oiseau', 'chat', 'cerf',
               'chien', 'grenouille', 'cheval', 'bateau', 'camion']

# Page principale
@app.route('/', methods=['GET', 'POST'])
def upload_and_predict():
    if request.method == 'POST':
        # Récupérer le fichier uploadé
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # Prétraiter l'image
            img = image.load_img(filepath, target_size=(32, 32))
            img_array = image.img_to_array(img) / 255.0  # Normaliser
            img_array = np.expand_dims(img_array, axis=0)

            # Faire la prédiction
            predictions = model.predict(img_array)
            predicted_class = class_names[np.argmax(predictions)]

            # Retourner les résultats
            return render_template('index.html',
                                   image_path=filepath,
                                   prediction=predicted_class)

    return render_template('index.html', image_path=None, prediction=None)


if __name__ == '__main__':
    app.run(debug=True)
