"""CPU reproduction of the mlp-shallow preset. Run from the repository root."""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import tensorflow as tf

tf.keras.utils.set_random_seed(42)
tf.config.experimental.enable_op_determinism()
(x, y), (test, labels) = tf.keras.datasets.mnist.load_data()
model = tf.keras.Sequential([
    tf.keras.Input((28, 28, 1)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(x[..., None].astype("float32") / 255, y, batch_size=128,
          validation_split=0.1, epochs=10, verbose=2)
model.evaluate(test[..., None].astype("float32") / 255, labels, verbose=2)
model.save("shallow.keras")
