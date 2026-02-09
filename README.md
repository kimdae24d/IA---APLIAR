# ============================================================


import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ------------------------------------------------------------
# 0) Semillas (reproducibilidad)
# ------------------------------------------------------------
np.random.seed(42)
tf.random.set_seed(42)


# ------------------------------------------------------------
# 1) Dataset de ejemplo
# X = [horas_estudio_semana, asistencia_pct, tareas_pct]
# y = nota final (0..20)
# ------------------------------------------------------------
X = np.array([
    [2, 55, 40],
    [4, 60, 50],
    [5, 70, 65],
    [6, 75, 60],
    [8, 80, 70],
    [9, 85, 78],
    [10, 88, 82],
    [12, 90, 85],
    [14, 92, 88],
    [15, 95, 90],
    [3, 50, 45],
    [7, 72, 68],
    [11, 89, 84],
    [13, 91, 87],
    [16, 96, 92],
    [1, 45, 30],
    [18, 98, 95],
    [17, 97, 94],
    [6, 65, 58],
    [9, 78, 74],
], dtype=np.float32)


y = np.array([
    8.0, 9.2, 11.0, 11.3, 12.8, 13.9, 14.6, 15.4, 16.2, 17.0,
    8.5, 11.7, 15.0, 15.8, 17.8, 6.8, 18.6, 18.2, 10.7, 13.4
], dtype=np.float32)


# ------------------------------------------------------------
# 2) Enfoque tradicional
# ------------------------------------------------------------
def nota_tradicional(horas: float, asistencia: float, tareas: float) -> float:
    examen_estimado = min(20.0, 5.0 + 0.6 * horas)
    nota = (
        0.4 * examen_estimado +
        0.3 * (tareas * 20.0 / 100.0) +
        0.3 * (asistencia * 20.0 / 100.0)
    )
    return float(np.clip(nota, 0.0, 20.0))


def estado_aprobacion(nota: float) -> str:
    return "APRUEBA" if nota >= 11.0 else "DESAPRUEBA"


# ------------------------------------------------------------
# 3) Split + escalado
# ------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)


x_scaler = MinMaxScaler()
y_scaler = MinMaxScaler()


X_train_s = x_scaler.fit_transform(X_train).astype(np.float32)
X_test_s  = x_scaler.transform(X_test).astype(np.float32)


y_train_s = y_scaler.fit_transform(y_train.reshape(-1, 1)).astype(np.float32)
y_test_s  = y_scaler.transform(y_test.reshape(-1, 1)).astype(np.float32)


X_train_tf = tf.constant(X_train_s, dtype=tf.float32)
y_train_tf = tf.constant(y_train_s, dtype=tf.float32)
X_test_tf  = tf.constant(X_test_s, dtype=tf.float32)


# ------------------------------------------------------------
# 4) Red neuronal simple en TensorFlow puro (sin Keras)
# Arquitectura: 3 -> 8 -> 4 -> 1
# ------------------------------------------------------------
W1 = tf.Variable(tf.random.normal([3, 8], stddev=0.1), name="W1")
b1 = tf.Variable(tf.zeros([8]), name="b1")


W2 = tf.Variable(tf.random.normal([8, 4], stddev=0.1), name="W2")
b2 = tf.Variable(tf.zeros([4]), name="b2")


W3 = tf.Variable(tf.random.normal([4, 1], stddev=0.1), name="W3")
b3 = tf.Variable(tf.zeros([1]), name="b3")


trainable_vars = [W1, b1, W2, b2, W3, b3]


def relu(x):
    return tf.maximum(x, 0.0)


def forward(Xbatch):
    z1 = tf.matmul(Xbatch, W1) + b1
    a1 = relu(z1)


    z2 = tf.matmul(a1, W2) + b2
    a2 = relu(z2)


    out = tf.matmul(a2, W3) + b3  # salida lineal para regresión
    return out


def mse_loss(y_true, y_pred):
    return tf.reduce_mean(tf.square(y_true - y_pred))


optimizer = tf.optimizers.Adam(learning_rate=0.01)


# ------------------------------------------------------------
# 5) Entrenamiento manual + validación + early stopping
# ------------------------------------------------------------
epochs = 1200
best_val = float("inf")
best_weights = None
patience = 80
wait = 0


n_train = X_train_tf.shape[0]
n_val = max(2, int(0.2 * n_train))
idx = np.arange(n_train)
np.random.shuffle(idx)


val_idx = idx[:n_val]
tr_idx = idx[n_val:]


X_val_tf = tf.gather(X_train_tf, val_idx)
y_val_tf = tf.gather(y_train_tf, val_idx)


X_tr_tf = tf.gather(X_train_tf, tr_idx)
y_tr_tf = tf.gather(y_train_tf, tr_idx)


for epoch in range(1, epochs + 1):
    with tf.GradientTape() as tape:
        y_pred = forward(X_tr_tf)
        loss = mse_loss(y_tr_tf, y_pred)


    grads = tape.gradient(loss, trainable_vars)
    optimizer.apply_gradients(zip(grads, trainable_vars))


    val_pred = forward(X_val_tf)
    val_loss = mse_loss(y_val_tf, val_pred).numpy()


    if val_loss < best_val - 1e-8:
        best_val = val_loss
        best_weights = [v.numpy().copy() for v in trainable_vars]
        wait = 0
    else:
        wait += 1
        if wait >= patience:
            break


if best_weights is not None:
    for var, best in zip(trainable_vars, best_weights):
        var.assign(best)


# ------------------------------------------------------------
# 6) Evaluación comparativa en test
# ------------------------------------------------------------
y_pred_ia_s = forward(X_test_tf).numpy().reshape(-1, 1)
y_pred_ia = y_scaler.inverse_transform(y_pred_ia_s).flatten()
y_pred_ia = np.clip(y_pred_ia, 0.0, 20.0)


y_pred_trad = np.array([nota_tradicional(h, a, t) for h, a, t in X_test], dtype=np.float32)


mae_ia = mean_absolute_error(y_test, y_pred_ia)
rmse_ia = np.sqrt(mean_squared_error(y_test, y_pred_ia))


mae_trad = mean_absolute_error(y_test, y_pred_trad)
rmse_trad = np.sqrt(mean_squared_error(y_test, y_pred_trad))


print("========================================")
print("RESULTADOS EN TEST")
print("========================================")
print(f"IA (solo TensorFlow) -> MAE: {mae_ia:.3f} | RMSE: {rmse_ia:.3f}")
print(f"Tradicional          -> MAE: {mae_trad:.3f} | RMSE: {rmse_trad:.3f}")


print("\nMuestras test (REAL | TRAD | IA):")
for real, tr, ia in zip(y_test[:5], y_pred_trad[:5], y_pred_ia[:5]):
    print(f"{real:.2f} | {tr:.2f} | {ia:.2f}")


# ------------------------------------------------------------
# 7) Predicción manual por teclado
# ------------------------------------------------------------
print("\n========================================")
print("PREDICCIÓN MANUAL")
print("========================================")


while True:
    try:
        horas = float(input("\nHoras de estudio por semana: "))
        asistencia = float(input("Asistencia % (0-100): "))
        tareas = float(input("Tareas % (0-100): "))


        if horas < 0:
            print("Error: horas debe ser >= 0.")
            continue
        if not (0 <= asistencia <= 100):
            print("Error: asistencia debe estar entre 0 y 100.")
            continue
        if not (0 <= tareas <= 100):
            print("Error: tareas debe estar entre 0 y 100.")
            continue


        pred_trad = nota_tradicional(horas, asistencia, tareas)


        nuevo = np.array([[horas, asistencia, tareas]], dtype=np.float32)
        nuevo_s = x_scaler.transform(nuevo).astype(np.float32)
        pred_ia_s = forward(tf.constant(nuevo_s)).numpy().reshape(-1, 1)
        pred_ia = y_scaler.inverse_transform(pred_ia_s).flatten()[0]
        pred_ia = float(np.clip(pred_ia, 0.0, 20.0))


        print("\n----- RESULTADO -----")
        print(f"Tradicional: {pred_trad:.2f} -> {estado_aprobacion(pred_trad)}")
        print(f"IA         : {pred_ia:.2f} -> {estado_aprobacion(pred_ia)}")


        seguir = input("\n¿Deseas ingresar otro alumno? (s/n): ").strip().lower()
        if seguir != "s":
            print("Fin del programa.")
            break


    except ValueError:
        print("Error: ingresa solo números.")
