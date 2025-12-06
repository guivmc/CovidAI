import os
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
import pandas as pd
#from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator # type: ignore
from tensorflow.keras.models import Sequential # type: ignore
from tensorflow.keras.layers import Dense # type: ignore
from tensorflow.keras.optimizers import Adamax # type: ignore
from keras.callbacks import ModelCheckpoint, EarlyStopping
from ConvidCallbacks import CovidCallback
from CovidPlot import plot_confusion_matrix, plot_training
from DatasetSeparator import split_data
from matplotlib import pyplot as plt
import numpy as np

#region Img
def create_gens (train_df, valid_df, test_df, batch_size):
    img_size = (224, 224)
    channels = 3 # either BGR or Grayscale
    color = 'rgb'
    img_shape = (img_size[0], img_size[1], channels)

    ts_length = len(test_df)
    test_batch_size = max(sorted([ts_length // n for n in range(1, ts_length + 1) if ts_length%n == 0 and ts_length/n <= 80]))
    test_steps = ts_length // test_batch_size

    def scalar(img):
        return img
    
    tr_gen = ImageDataGenerator(preprocessing_function= scalar, horizontal_flip= True)
    ts_gen = ImageDataGenerator(preprocessing_function= scalar)

    train_gen = tr_gen.flow_from_dataframe( train_df, x_col= 'filepaths', y_col= 'labels', target_size= img_size, class_mode= 'categorical',
                                            color_mode= color, shuffle= True, batch_size= batch_size)
    
    valid_gen = ts_gen.flow_from_dataframe(valid_df, x_col= 'filepaths', y_col= 'labels', target_size= img_size, class_mode= 'categorical',
                                            color_mode= color, shuffle= True, batch_size= batch_size)
    
    test_gen = ts_gen.flow_from_dataframe( test_df, x_col= 'filepaths', y_col= 'labels', target_size= img_size, class_mode= 'categorical',
                                        color_mode= color, shuffle= False, batch_size= test_batch_size)

    return train_gen, valid_gen, test_gen

def show_images(gen):
    # return classes , images to be displayed
    g_dict = gen.class_indices        # defines dictionary {'class': index}
    classes = list(g_dict.keys())     # defines list of dictionary's kays (classes), classes names : string
    images, labels = next(gen)        # get a batch size samples from the generator

    # calculate number of displayed samples
    length = len(labels)        # length of batch size
    sample = min(length, 25)    # check if sample less than 25 images

    plt.figure(figsize= (20, 20))

    for i in range(sample):
        plt.subplot(5, 5, i + 1)
        image = images[i] / 255       # scales data to range (0 - 255)
        plt.imshow(image)
        index = np.argmax(labels[i])  # get image index
        class_name = classes[index]   # get class of image
        plt.title(class_name, color= 'blue', fontsize= 12)
        plt.axis('off')

    plt.show()
#endregion

def createModel(class_count):
    img_size = (224, 224)
    channels = 3
    img_shape = (img_size[0], img_size[1], channels)
   
    base_model = tf.keras.applications.densenet.DenseNet169(include_top= False, weights= "imagenet", input_shape= img_shape, pooling= 'max')

    model = Sequential([
        base_model,
        Dense(class_count, activation= 'softmax')
    ])

    model.compile(Adamax(learning_rate= 0.001), loss= 'categorical_crossentropy', metrics= ['accuracy'])

    model.summary()

    return model

def main():
    train_df=pd.read_csv("train_covid.csv")
    valid_df=pd.read_csv("validation_covid.csv")
    test_df=pd.read_csv("test_covid.csv")

    # Get Generators
    batch_size = 16
    train_gen, valid_gen, test_gen = create_gens(train_df, valid_df, test_df, batch_size)

    #show_images(train_gen)

    class_count = len(list(train_gen.class_indices.keys())) # to define number of classes in dense layer

    model = createModel(class_count)

    batch_size = 32   # set batch size for training
    epochs = 100   # number of all epochs in training
    patience = 3   #number of epochs to wait to adjust lr if monitored value does not improve
    stop_patience = 10   # number of epochs to wait before stopping training if monitored value does not improve
    threshold = 0.9   # if train accuracy is < threshold adjust monitor accuracy, else monitor validation loss
    factor = 0.5   # factor to reduce lr by
    batches = int(np.ceil(len(train_gen.labels) / batch_size))    # number of training batch to run per epoch

    early_stop = EarlyStopping(
        monitor='val_loss',      # what to monitor
        patience=5,             # how many epochs with no improvement before stopping
        restore_best_weights=True,  # load best validation weights
        verbose=1
    )

    ckpt = ModelCheckpoint(
        "covid_model.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )

    callbacks = [CovidCallback(model= model, patience= patience, stop_patience= stop_patience, threshold= threshold,
                factor= factor, batches= batches, epochs= epochs), early_stop, ckpt]
    
    history = model.fit(x= train_gen, epochs= epochs, verbose= 1, callbacks= callbacks,
                    validation_data= valid_gen, validation_steps= None, shuffle= False)

    model.save("covid_model.keras")

    plot_training(history)

    ts_length = len(test_df)
    test_batch_size = test_batch_size = max(sorted([ts_length // n for n in range(1, ts_length + 1) if ts_length%n == 0 and ts_length/n <= 80]))
    test_steps = ts_length // test_batch_size

    train_score = model.evaluate(train_gen, steps= test_steps, verbose= 1)
    valid_score = model.evaluate(valid_gen, steps= test_steps, verbose= 1)
    test_score = model.evaluate(test_gen, steps= test_steps, verbose= 1)

    print("Train Loss: ", train_score[0])
    print("Train Accuracy: ", train_score[1])
    print('-' * 20)
    print("Validation Loss: ", valid_score[0])
    print("Validation Accuracy: ", valid_score[1])
    print('-' * 20)
    print("Test Loss: ", test_score[0])
    print("Test Accuracy: ", test_score[1])

    preds = model.predict(test_gen)
    y_pred = np.argmax(preds, axis=1)

    g_dict = test_gen.class_indices
    classes = list(g_dict.keys())

    # Confusion matrix
    cm = confusion_matrix(test_gen.classes, y_pred)
    plot_confusion_matrix(cm= cm, classes= classes, title = 'Confusion Matrix')
    
    # Classification report
    print(classification_report(test_gen.classes, y_pred, target_names= classes))


if __name__ == "__main__":
    main()