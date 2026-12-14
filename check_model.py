
import tensorflow as tf

print("TensorFlow:", tf.__version__)

try:
    model = tf.keras.models.load_model(
        "ml_models/fruitlife_model.keras",
        compile=False
    )

    print("MODEL LOADED SUCCESSFULLY")
    print("Input shape:", model.input_shape)
    print("Output names:", model.output_names)

except Exception as error:
    print("MODEL LOADING FAILED")
    print(type(error).__name__, str(error))
