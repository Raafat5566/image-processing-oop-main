import argparse
import sys
import unittest
from pathlib import Path
from image_processing.dataloader import DataLoadingAndPreprocessing
from image_processing.nn import NeuralNetwork
from image_processing.train import Training
from image_processing.evaluator import Evaluation
from image_processing.test import Testing
from image_processing.data_object_final import DataObject
from image_processing.test_unit import TestImageProcessing


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description="Run the image-processing OOP pipeline.")
    parser.add_argument(
        "--dataset-zip",
        default=str(PROJECT_ROOT / "image_processing" / "Numbers_images_dataset.zip"),
        help="Path to zipped dataset.",
    )
    parser.add_argument(
        "--dataset-dir",
        default="",
        help="Optional extracted dataset directory (overrides auto-detection).",
    )
    parser.add_argument(
        "--image-path",
        default="",
        help="Optional path to a single image for inference.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Training epochs.",
    )
    parser.add_argument(
        "--skip-tests",
        action="store_true",
        help="Skip running unit tests before pipeline execution.",
    )
    return parser.parse_args()


def run_unit_tests():
    """
    Runs all unit tests from the TestImageProcessing test case.

    Returns
    -------
    bool
        True if all tests pass; otherwise, False.
    """
    suite = unittest.TestLoader().loadTestsFromTestCase(TestImageProcessing)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return result.wasSuccessful()


def resolve_dataset_dir(dataset_zip_path, configured_dir):
    if configured_dir:
        config_path = Path(configured_dir).expanduser().resolve()
        if config_path.exists() and config_path.is_dir():
            return config_path

    zip_path = Path(dataset_zip_path).expanduser().resolve()
    candidates = [
        zip_path.with_suffix(""),
        PROJECT_ROOT / "image_processing" / "Numbers_images_dataset",
        PROJECT_ROOT / "Numbers_images_dataset",
    ]
    for path in candidates:
        if path.exists() and path.is_dir():
            return path

    return zip_path.with_suffix("")


def find_sample_image(dataset_dir):
    if not dataset_dir.exists():
        return None

    for ext in ("*.png", "*.jpg", "*.jpeg"):
        matches = list(dataset_dir.rglob(ext))
        if matches:
            return matches[0]
    return None

# Main Execution Example:
if __name__ == '__main__':
    args = parse_args()

    if not args.skip_tests:
        print("\nRunning Unit Tests...\n")
        if not run_unit_tests():
            sys.exit("Unit tests failed. Exiting system execution.")

        print("\nUnit Testing Completed. Proceeding with Main Execution...\n")
    else:
        print("\nSkipping Unit Tests. Proceeding with Main Execution...\n")

    dataObj = DataObject()
    dataset_zip_path = Path(args.dataset_zip).expanduser().resolve()
    dataset_dir = resolve_dataset_dir(dataset_zip_path, args.dataset_dir)

    dataObj.image_processing["fileio"]["zipFilePath"] = str(dataset_zip_path)
    dataObj.image_processing["fileio"]["isZipped"] = dataset_zip_path.exists()
    dataObj.image_processing["fileio"]["dataDir"] = str(dataset_dir)
    dataObj.image_processing["training_params"]["epochs"] = args.epochs



    # Step 1: Data Loading and Preprocessing
    data_loader = DataLoadingAndPreprocessing()
    data_loader.data_loader(dataObj.image_processing["fileio"])

    # We need to give this to dictionary to the Testing class
    dataObj.image_processing["label_dict"] = data_loader.get_label_dict()

    # Step 2 : Preprocessing the data and split it
    # Test size and random state can be given by the user
    dataObj.image_processing["splits"] = data_loader.split_dataset(dataObj.image_processing["train_test_split"])
    # Show the split to the user.
    # What are the labels

    # Step 3: Create the Neural Network
    # The activation function, loss function and the optimzer can be changed by the user
    dataObj.image_processing["model"] = NeuralNetwork.create_cnn_model(dataObj.image_processing["model_params"])

    # Train the model
    trainer = Training(dataObj.image_processing["model"])
    # Number of epochs can be changed by the user
    trainer.train_nn(dataObj.image_processing['splits'],
                     epochs=dataObj.image_processing["training_params"]["epochs"])

    # Step 4: Evaluate Model

    # Step 5: Make Predictions and Visualize Confusion Matrix
    testing = Testing(dataObj.image_processing['model'],
                      dataObj.image_processing['splits'])
    # Set the label dictionary in the Testing class
    testing.set_label_dict(dataObj.image_processing['label_dict'])

    y_predicted_tuple = testing.get_predicted_tuple()

    # testing.plot_image(y_predicted_tuple, index = 100)

    # Step 5: Visualize Test Image and Prediction
    # These are placeholder functions. Actual method to be implemented by the GUI team
    evaluator = Evaluation(dataObj.image_processing['model'])
    test_loss, test_accuracy = evaluator.evaluate_model(dataObj.image_processing['splits'])
    dataObj.outputs["Image_Processing"]["testLoss"] = test_loss
    dataObj.outputs["Image_Processing"]["testAccuracy"] = test_accuracy
    dataObj.outputs["Image_Processing"]["confusionMatrix"] = evaluator.get_confusion_matrix(
        dataObj.image_processing["splits"],
        pred_tuple=y_predicted_tuple)

    # print(dataObj.outputs["Image_Processing"]["confusionMatrix"])

    sample_image_path = Path(args.image_path).expanduser().resolve() if args.image_path else find_sample_image(dataset_dir)
    if sample_image_path and sample_image_path.exists():
        dataObj.image_processing["image_path"] = str(sample_image_path)

        img = data_loader.load_image(dataObj.image_processing)
        print("Image shape", img.shape)
        pred = testing.make_predictions(img)
        dataObj.outputs["Image_Processing"]["image_predictions"] = testing.get_predicted_result(pred)
        print(dataObj.outputs["Image_Processing"]["image_predictions"])
    else:
        print("No sample image found. Skipping single-image prediction.")
