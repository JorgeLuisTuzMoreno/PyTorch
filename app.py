from flask import Flask, request, jsonify
import torch
import torch.nn as nn
import torch.optim as optim

app = Flask(__name__)

# -----------------------------
# 1. Definición del Modelo Autoencoder
# -----------------------------
class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(3, 2),
            nn.Sigmoid()
        )
        self.decoder = nn.Sequential(
            nn.Linear(2, 3),
            nn.Sigmoid()
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat

# -----------------------------
# 2. Entrenar el modelo al encender el servidor
# -----------------------------
print("Entrenando el modelo en memoria...")
model = Autoencoder()
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.5)
x_train = torch.tensor([[1., 0., 1.]])

# Hacemos las 200 iteraciones del profe rápido
for epoch in range(200):
    optimizer.zero_grad()
    output = model(x_train)
    loss = criterion(output, x_train)
    loss.backward()
    optimizer.step()

print("¡Modelo entrenado y listo para la acción!")

# -----------------------------
# 3. La ruta de la API (Para recibir el POST)
# -----------------------------
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        entrada_usuario = data.get('input')
        
        if not entrada_usuario:
            return jsonify({"error": "Falta el campo 'input' en tu JSON"}), 400

        # Convertimos la lista [1,0,1] a un tensor que entienda PyTorch
        input_tensor = torch.tensor([entrada_usuario], dtype=torch.float32)

        # Modo evaluación y predicción
        model.eval()
        with torch.no_grad():
            prediccion = model(input_tensor)

        # Convertir el resultado de vuelta a lista normal
        resultado = prediccion[0].tolist()

        return jsonify({
            "entrada_recibida": entrada_usuario,
            "prediccion": resultado
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)