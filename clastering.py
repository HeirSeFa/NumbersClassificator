import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models
import numpy as np
from tensorflow.keras.callbacks import EarlyStopping

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_train = x_train[..., None]
x_test = x_test[..., None]

model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),

    layers.RandomRotation(0.05),     
    layers.RandomTranslation(0.08, 0.08), 
    layers.RandomZoom(0.1),

    layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation="relu", padding="same"),

    layers.Flatten(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(10, activation="softmax"), 
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

x_all = np.concatenate([x_train, x_test], axis=0)
y_all = np.concatenate([y_train, y_test], axis=0)

early = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)

model.fit(
    x_all, y_all,
    epochs=14,
    batch_size=64,
    validation_split=0.1, 
    callbacks=[early]
)


import os
from PIL import Image
from scipy import ndimage

img_dir = "D:\\vs projects\\img" 

def changeFormat(path):
    img = Image.open(path).convert("L")
    arr = np.array(img)

    mask = arr > 50

    labels, n = ndimage.label(mask)
    max_l = np.argmax(ndimage.sum(mask, labels, range(1, n + 1))) + 1
    mask = labels == max_l

    y, x = np.where(mask)

    arr[~mask] = 0
    trim_arr = arr[y.min():y.max()+1, x.min():x.max()+1]

    y, x = trim_arr.shape
    scale = 20.0 / max(x, y)
    new_x = max(1, int(round(x * scale)))
    new_y = max(1, int(round(y * scale)))

    trim_img = Image.fromarray(trim_arr).resize((new_x, new_y), Image.Resampling.LANCZOS)
    trim_arr = np.array(trim_img)

    canvas = np.zeros((28, 28), dtype=np.uint8)
    top = (28 - new_y) // 2
    left = (28 - new_x) // 2
    canvas[top:top+new_y, left:left+new_x] = trim_arr

    return canvas.astype("float32") / 255.0

files = sorted(
    os.path.join(img_dir, f)
    for f in os.listdir(img_dir)
)

input_x = []

for f in files:
    input_x.append(changeFormat(f))

input_x = np.array(input_x)
input_x = input_x[..., None]

preds = model.predict(input_x, batch_size=64, verbose=1) 
labels = preds.argmax(axis=1)                            

counts = {d: int((labels == d).sum()) for d in [0, 1, 2, 3, 4, 5, 6, 7, 8 ,9]}
print(counts)
