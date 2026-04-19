from tensorflow import keras
from tensorflow.keras import layers

# Neural Network Class
class NeuralNetwork:
    """
      A class to create and manage a Convolutional Neural Network (CNN) model using TensorFlow and Keras.
      """
    def __init__(self):
        """
               Initializes the NeuralNetwork class.

               Attributes:
               ----------
               model : keras.Sequential or None
                   Stores the CNN model. Initially set to None.
        """
        self.model = None

    @classmethod
    def create_cnn_model(cls, dataObj):
        """
        Create a Convolutional Neural Network (CNN) model with configurable optimizer, loss function, and activation functions.

        Parameters:
        -----------
        dataObj : dict
            Data dictionary containing:
                - optimizer (str): Optimizer to compile the model (default: 'adam').
                - activation_fn (str): Activation function for hidden layers (default: 'relu').

        Returns:
        --------
        model : keras.Sequential
            A compiled CNN model.
        """
        # Provide default values if keys are missing
        activation_fn = dataObj.get('activation_fn', 'relu')  # Default: 'relu'
        optimizer = dataObj.get('optimizer', 'adam')  # Default: 'adam'
        loss_fn = dataObj.get('loss_fn', 'sparse_categorical_crossentropy')  # Default loss function

        # Define the CNN model
        cls.model = keras.Sequential([
            layers.Conv2D(32, (3, 3), activation=activation_fn, input_shape=(28, 28, 1)),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation=activation_fn),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation=activation_fn),
            layers.Dense(10, activation='softmax')
        ])
        cls.model.compile(optimizer=optimizer, loss=loss_fn, metrics=['accuracy'])
        return cls.model
