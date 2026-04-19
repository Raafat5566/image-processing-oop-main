class DataObject:
    """Container for pipeline configuration and outputs."""

    def __init__(self):
        self.image_processing = {
            "fileio": {
                "zipFilePath": "",
                "isZipped": False,
                "dataDir": "",
            },
            "train_test_split": {
                "test_size": 0.2,
                "random_state": 42,
            },
            "model_params": {
                "activation_fn": "relu",
                "optimizer": "adam",
                "loss_fn": "sparse_categorical_crossentropy",
            },
            "training_params": {
                "epochs": 5,
            },
            "splits": {},
            "label_dict": {},
            "model": None,
            "image_path": "",
        }

        self.outputs = {
            "Image_Processing": {
                "testLoss": None,
                "testAccuracy": None,
                "confusionMatrix": None,
                "image_predictions": None,
            }
        }
