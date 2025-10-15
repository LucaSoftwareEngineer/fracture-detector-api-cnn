import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'
import tensorflow as tf
import numpy as np
import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS, cross_origin
import base64
from io import BytesIO
from PIL import Image

app = Flask(__name__)
model = tf.keras.models.load_model("fracture_detector_model.h5")

@app.route('/api/cnn', methods=['POST'])
def isFrattura():
    if 'fileAnalisiLastra' not in request.files:
        return jsonify({"errore": "Campo 'fileAnalisiLastra' mancante nel form-data"}), 400

    fileAnalisiLastra = request.files['fileAnalisiLastra']

    fileAnalisiLastraApertoInBuffer = Image.open(fileAnalisiLastra.stream)
    fileAnalisiLastraApertoInBuffer = fileAnalisiLastraApertoInBuffer.resize((400, 400))
    fileAnalisiLastraConvertitoInArray = np.array(fileAnalisiLastraApertoInBuffer)
    fileAnalisiLastraPreProcessingPerCnn = fileAnalisiLastraConvertitoInArray / 255.0
    inputModelloCnn = np.expand_dims(fileAnalisiLastraPreProcessingPerCnn, axis=0)
    predictions = model.predict(inputModelloCnn)
    probability = predictions[0][0]
    frattura = False
    if ((probability < 0.5)): #siccome il vettore è [frattura, normale] ed utilizza la funzione sigmoide come output ho indicato di restituire True (cioè frattura rilevata) se e solo se la probabilita è inferiore a 0.5 sull'asse delle y cioè è iù vicina a y=0 che corrisponde alla classe "frattura"
        frattura = True

    return jsonify({
        "frattura": frattura
    }), 200

if __name__ == '__main__':
    app.run(debug=True)