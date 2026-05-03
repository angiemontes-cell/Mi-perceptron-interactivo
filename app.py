import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

# Título
st.title("🧠 Perceptrón Interactivo")
st.markdown("Ajusta las perillas (pesos) y observa cómo cambia la clasificación.")

# 🎛 Sliders (perillas)
w1 = st.slider("Peso w1", -5.0, 5.0, 0.0)
w2 = st.slider("Peso w2", -5.0, 5.0, 0.0)
bias = st.slider("Bias", -5.0, 5.0, 0.0)

# 📥 Entradas posibles
inputs = [(0,0), (0,1), (1,0), (1,1)]

# 🎯 Etiquetas
st.subheader("Define etiquetas deseadas")
labels = {}

for x1, x2 in inputs:
    labels[(x1,x2)] = st.selectbox(
        f"Salida para ({x1},{x2})",
        [-1, 1],
        key=f"{x1}{x2}"
    )

# 🧠 Función perceptrón
def perceptron(x1, x2):
    suma = w1*x1 + w2*x2 + bias
    salida = 1 if suma >= 0 else -1
    return salida, suma

# 📊 Resultados
st.subheader("Resultados")

correctos = 0

for x1, x2 in inputs:
    pred, suma = perceptron(x1, x2)
    real = labels[(x1,x2)]
    
    if pred == real:
        correctos += 1

    st.write(f"Entrada: ({x1},{x2}) → suma={suma:.2f} → predicción={pred} | deseado={real}")

st.write(f"✅ Correctos: {correctos}/4")

# 📉 Gráfica
st.subheader("Frontera de decisión")

x_vals = np.linspace(-1, 2, 100)

if w2 != 0:
    y_vals = -(w1 * x_vals + bias) / w2
else:
    y_vals = np.zeros_like(x_vals)

fig, ax = plt.subplots()

# Puntos
for x1, x2 in inputs:
    label = labels[(x1,x2)]
    color = 'green' if label == 1 else 'red'
    ax.scatter(x1, x2, color=color, s=100)

# Línea de decisión
ax.plot(x_vals, y_vals)

ax.set_xlim(-1, 2)
ax.set_ylim(-1, 2)
ax.set_xlabel("x1")
ax.set_ylabel("x2")
ax.set_title("Frontera de decisión")

st.pyplot(fig)