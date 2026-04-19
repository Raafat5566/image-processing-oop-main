import numpy as np

# Training Class
class Training:
    """
    A class to train a neural network model.

    Attributes:
    -----------
    model : object
        The neural network model to be trained.

    Methods:
    --------
    train_nn(dataObj, epochs=10)
        Trains the neural network model on the provided dataset.
    """

    def __init__(self, model):
        """
        Initializes the Training class with a neural network model.

        Parameters:
        -----------
        model : object
            The neural network model to be trained.
        """
        self.model = model

    def train_nn(self, dataObj, epochs=10):
        """
        Trains the neural network model on the provided training data.

        Parameters:
        -----------
        dataObj : dict
            Dictionary containing training data with the following keys:
                - 'X_train' : numpy.ndarray
                    Training dataset features.
                - 'y_train' : numpy.ndarray
                    Training dataset labels.
        epochs : int
            Number of training epochs (default is 10).
        """
         # Train the neural network model
         # Reshape the data to include the channel dimension (28, 28, 1) for CNN
         X_train = dataObj["X_train"]
         y_train = dataObj["y_train"]

         X_train_reshaped = X_train[..., np.newaxis]  # Add channel dimension for CNN

         self.model.fit(X_train_reshaped, y_train, epochs = epochs)
