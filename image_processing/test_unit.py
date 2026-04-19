"""
Unit Testing Module
===================
This module contains unit tests for different components of the image processing project.
It uses the `unittest` framework to validate functionality.

Tests:
------
- `test_model_creation` : Ensures the CNN model is correctly initialized.
- `test_training_process` : Validates the training process of the neural network.
- `test_data_loading` : Checks if data loading works properly.
- `test_evaluation_function` : Confirms that model evaluation functions correctly.
- `test_prediction` : Ensures that model predictions work as expected.

Usage:
------
To run all tests, execute:
    python -m unittest test_unit.py
"""

import unittest
import numpy as np
import tensorflow as tf
from image_processing.nn import NeuralNetwork
from image_processing.train import Training
from image_processing.dataloader import DataLoadingAndPreprocessing
from image_processing.evaluator import Evaluation
from image_processing.test import Testing


class TestImageProcessing(unittest.TestCase):
    """
    A single test class that contains unit tests for the Neural Network, Training,
    Data Loading, Evaluation, and Testing components of the project.
    """

    @classmethod
    def setUpClass(cls):
        """
        Runs once before all test cases.

        This initializes a sample data object containing dummy training and testing data
        and creates a CNN model instance.
        """
        cls.dataObj = {
            "X_train": np.random.rand(100, 28, 28, 1),
            "y_train": np.random.randint(0, 10, 100),
            "X_test": np.random.rand(20, 28, 28, 1),
            "y_test": np.random.randint(0, 10, 20),
            "activation_fn": "relu",
            "optimizer": "adam",
            "loss_fn": "sparse_categorical_crossentropy"
        }
        cls.model = NeuralNetwork.create_cnn_model(cls.dataObj)

    def test_model_creation(self):
        """
        Test if the CNN model is created successfully.

        This function checks:
        - The model instance is of type `tf.keras.Sequential`.
        - The model has exactly 7 layers.
        """
        self.assertIsInstance(self.model, tf.keras.Sequential)
        self.assertEqual(len(self.model.layers), 7)

    def test_training_process(self):
        """
        Test if training runs without errors.

        This function:
        - Initializes a `Training` instance.
        - Runs one epoch of training on dummy data.
        - Catches and handles exceptions to ensure training executes properly.
        """
        trainer = Training(self.model)

        try:
            trainer.train_nn(self.dataObj, epochs=1)
            success = True
        except Exception:
            success = False

        self.assertTrue(success)

    def test_data_loading(self):
        """
        Test if dataset loading works correctly.

        This function:
        - Instantiates the `DataLoadingAndPreprocessing` class.
        - Ensures the object is created successfully.
        """
        loader = DataLoadingAndPreprocessing()
        self.assertIsInstance(loader, DataLoadingAndPreprocessing)

    def test_evaluation_function(self):
        """
        Test if evaluation runs correctly.

        This function:
        - Instantiates the `Evaluation` class with dummy test data.
        - Runs the `evaluate_model()` method by passing the data object.
        - Catches exceptions and ensures evaluation executes properly.
        """
        evaluator = Evaluation(self.model)
        try:
            evaluator.evaluate_model(self.dataObj)
            success = True
        except Exception as e:
            print(f"Evaluation failed with error: {e}")  # Print error for debugging
            success = False

        self.assertTrue(success)

    def test_prediction(self):
        """
        Test if the model makes predictions correctly.

        This function:
        - Instantiates the `Testing` class with dummy test data.
        - Runs the `make_predictions()` method with the test data as an argument.
        - Ensures the model outputs exactly 20 predictions.
        """
        testing = Testing(self.model, self.dataObj)
        preds = testing.make_predictions(self.dataObj["X_test"])
        self.assertEqual(preds.shape[0], 20)  # Ensure 20 predictions are made


if __name__ == '__main__':
    unittest.main()
