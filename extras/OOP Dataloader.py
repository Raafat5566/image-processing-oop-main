import pandas as pd
import os
from sklearn.model_selection import train_test_split
from matplotlib import pyplot as plt
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
from tensorflow.keras.utils import to_categorical



class DataLoadingAndPreprocessing:
    def __init__(self, dataset_path):
        #Read the CSV file
        self.data = pd.read_csv(dataset_path)
        self.image_size=(28, 28)
        self.num_classes=10
        self.images = []
        self.labels = []

    def Data_Loader (self):
        #Iterate over the CSV file and load the Image in the array
        for index, row in self.data.iterrows():
            image_path = row['Path']
            label = row['Label']
            # Load image
            img = load_img(image_path, target_size=self.image_size, color_mode='grayscale')

            self.images.append(img)
            self.labels.append(label)



        print("The Dataset has been Loaded Successfully ! "+ str(len(self.images)), "Max",np.max(self.images),"Min",np.min(self.images)  )


    def processing(self):

       self.images = np.array(self.images)
       self.labels = np.array(self.labels)

       #Normalization
       self.images = self.images / 255.0
       # One-hot encode labels
       self.labels = to_categorical(self.labels, num_classes=self.num_classes)

       print("The Dataset has been Processed Successfully ! " + str(len(self.images)), "Max",np.max(self.images),"Min",np.min(self.images) )



    def Split_Dataset (self):

        X_train, X_test, y_train, y_test = train_test_split(self.images, self.labels, test_size=0.2, random_state=42)
        # Now X_train, X_test, y_train, y_test are ready for training
        print(f"Training data shape: {X_train.shape}, Labels shape: {y_train.shape}")
        print(f"Testing data shape: {X_test.shape}, Labels shape: {y_test.shape}")


# Upload the CSV Path and call the functions
Load1= DataLoadingAndPreprocessing("D:\Extra\Programmes\Pycharm\Files\Yadeny\Images.csv")
Load1.Data_Loader()
Load1.processing()
Load1.Split_Dataset()
