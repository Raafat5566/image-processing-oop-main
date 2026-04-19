import sys
import os
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.model_selection import train_test_split



class DataLoadingAndPreprocessing:
    """
    A class to handle data loading and preprocessing.

    Attributes:
    -----------
    image_size : tuple
        Size of images (default is (28, 28)).
    data : DataFrame
        Loaded data as a Pandas DataFrame.
    labels : list
        List of labels.
    label_dict : dict
        Dictionary mapping labels to integers.
    images : list
        List of processed images.

    Methods:
    --------
    data_loader(dataObj)
        Loads and preprocesses image dataset.

    get_label_dict()
        Returns label dictionary.

    encode_labels()
        Encodes labels into numeric values.

    create_labels(folder_name)
        Creates and encodes labels from directory structure.

    unzip_folder(current_path, zipfile_path, data_dir)
        Unzips dataset if necessary.

    normalize_dataset()
        Normalizes dataset to the range [0,1].

    split_dataset(dataObj)
        Splits dataset into training and test sets.
    """

    def __init__(self, image_size=(28, 28)):
        """
        Initializes the data loader.

        Parameters:
        -----------
        image_size : tuple, optional
            The target size of images (default is (28, 28)).
        """
        self.data = None
        self.labels = None
        self.label_dict = None
        self.image_size = image_size
        self.images = []

    def get_label_dict(self):
        """
        Retrieves the label dictionary.

        Returns:
        --------
        dict
            Mapping of label names to numerical values.
        """
        return self.label_dict

    def data_loader(self, dataObj):
        """
        Loads the data from the dataset folder (zipped or unzipped), creates labels, encodes them,
        loads the dataset, and normalizes it.

        Parameters:
        -----------
        dataObj : dict
            Dictionary containing:
                - 'zipFilePath' (str): Path to the zip file.
                - 'isZipped' (bool): Whether the dataset is zipped.
        """
        zipfile_path = Path(dataObj['zipFilePath']).expanduser().resolve()
        is_zipped = dataObj.get('isZipped', False)

        data_dir_name = zipfile_path.stem if zipfile_path.suffix.lower() == ".zip" else zipfile_path.name
        current_path = Path(sys.argv[0]).resolve().parent

        configured_data_dir = dataObj.get('dataDir')
        data_dir_candidates = []
        if configured_data_dir:
            data_dir_candidates.append(Path(configured_data_dir).expanduser().resolve())

        data_dir_candidates.extend([
            current_path / data_dir_name,
            zipfile_path.parent / data_dir_name,
            zipfile_path.parent,
        ])

        data_dir = next((path for path in data_dir_candidates if path.exists() and path.is_dir()),
                        current_path / data_dir_name)

        # Unzip if necessary.
        if is_zipped and not data_dir.exists():
            print("Unzipping the dataset...")
            self.unzip_folder(zipfile_path, data_dir)

        # Create encoded labels and map them to the data
        self.create_labels(str(data_dir))

        for image_path in self.data['path']:
            img = load_img(image_path, target_size=self.image_size, color_mode='grayscale')
            self.images.append(img)

        # Normalize dataset
        self.normalize_dataset()
    
    def load_image(self, dataObj):
        """
        This method loads an image from the given path and returns it as a numpy array.

        Parameters:
        dataObj: dict
            A data object dictionary containing
                image_path: str
                    The path to the image file
        
        Returns:
        numpy.ndarray: The image as a numpy array
        """
        image_path = dataObj['image_path']
        img = load_img(image_path, target_size = (28, 28), color_mode='grayscale')
        img_arr = np.array(img)
        img_arr = np.expand_dims(img_arr, axis = -1)
        img_arr = np.expand_dims(img_arr, axis = 0)
        img_arr = img_arr / 255.0 

        return img_arr
    
    def split_dataset(self, dataObj):
        """
        Splits the dataset into training and testing sets.

        Parameters:
        -----------
        dataObj : dict
            Dictionary containing:
                - 'test_size' (float): Proportion of dataset for testing (default is 0.2).
                - 'random_state' (int): Seed for random number generator.

        Returns:
        --------
        dict
            Dictionary containing:
                - 'X_train', 'y_train': Training images and labels.
                - 'X_test', 'y_test': Test images and labels.
                - 'train_shape', 'test_shape': Shapes of training and test data.
        """
        test_size = dataObj['test_size']
        random_state = dataObj['random_state']

        X_train, X_test, y_train, y_test = train_test_split(self.images,
                                                            self.labels,
                                                            test_size = test_size, 
                                                            random_state = random_state)
        # Now X_train, X_test, y_train, y_test are ready for training
        print(f"Training data shape: {X_train.shape}, Labels shape: {y_train.shape}")
        print(f"Testing data shape: {X_test.shape}, Labels shape: {y_test.shape}")

        return {
            "X_train": X_train,
            "y_train": y_train,
            "X_test": X_test,
            "y_test": y_test,
            "train_shape": X_train.shape,
            "test_shape": X_test.shape,
        }

    def encode_labels(self):
        """
        Encodes the labels into numerical values.

        Assigns a unique integer to each label and maps dataset labels
        to corresponding numerical values.
        """
        self.label_dict = {label: i for i, label in enumerate(self.labels)}
        self.data['label'] = self.data['label'].map(self.label_dict)

    def create_labels(self, data_dir):
        """
        Creates and encodes labels from the dataset folder.

        Assumes that dataset consists of subdirectories named after class labels,
        each containing images.

        Parameters:
        -----------
        data_dir : str
            The folder containing the dataset.
        """
        data = []
        self.labels = os.listdir(data_dir)

        for label in self.labels:
            label_dir = os.path.join(data_dir, label)
            img_files = [
                file for file in os.listdir(label_dir)
                if file.lower().endswith(('.png', '.jpg', '.jpeg'))
            ]

            data.extend({
                "image_name": file,
                "label": label,
                "path": os.path.join(label_dir, file)
            } for file in img_files)

        self.data = pd.DataFrame(data)
        self.encode_labels()

    def unzip_folder(self, zip_path, data_dir):
        """
        Extracts a ZIP file if it is not already unzipped.

        Parameters:
        -----------
        current_path : str
            The script's execution path.
        zipfile_path : str
            Path to the ZIP file.
        data_dir : str
            Directory where the dataset should be extracted.
        """
        if not data_dir.exists():
            if zip_path.exists():
                print(f"Extracting dataset...")
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(data_dir.parent)
                print(f"Dataset extracted to: {data_dir}")
            else:
                print("The dataset ZIP file is not found.")

    def normalize_dataset(self):
        """
        Normalizes the dataset by converting images to numpy arrays and scaling pixel values.

        Ensures that pixel values are in the range [0,1] for better training efficiency.
        """
        self.images = np.array(self.images)
        self.labels = np.array(self.data['label'])

        # Normalize images
        self.images = self.images / 255.0

        print("The Dataset has been Processed Successfully!\n",
              f"Total images:\t {len(self.images)}")
