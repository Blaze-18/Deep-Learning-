"""
    Consider an example for image classification using FCNN or CNN from a custom image set
    In both cases we need to load classified images into train test and validation sets
    Before we can create a classifier. This can be easily done using the following steps  
        1. Create the directory structure follow the exact folder structure provided
            # dataset/
                # ├── train/
                # │   ├── class1/
                # │   ├── class2/
                # │   └── class2/
                        ...
                # ├── val/
                # │   ├── class1/
                # │   ├── class2/
                # │   └── class3/
                        ...
                # └── test/
                #     ├── class1/
                #     ├── class2/
                #     └── class3/
                        ....              
        
        2. Use the keras.utils.image_dataset_from_directory function to load
            train test and validation dataset
        3. Normalize/rescale the images (Inside the model input layer.....)
"""

from tensorflow import keras

#Load training data (easiest way!)
train_dataset = keras.utils.image_dataset_from_directory(
    'dataset/train/',  # Path to training folder
    image_size=(224, 224),  # Resize all images to this size
    batch_size=32,  # Number of images per batch
    label_mode='categorical',  # For multi-class classification
    shuffle=True  # Shuffle the data
)

#  Load validation data
val_dataset = keras.utils.image_dataset_from_directory(
    'dataset/val/', # path to validation
    image_size=(224, 224),
    batch_size=32,
    label_mode='categorical',
    shuffle=False  # No need to shuffle validation
)

# Load test data
test_dataset = keras.utils.image_dataset_from_directory(
    'dataset/test/',
    image_size=(224, 224),
    batch_size=32,
    label_mode='categorical',
    shuffle=False  # No need to shuffle test
)

# Step 3: Rescaling (Based on the resolution of the image)
model = Sequential([
    layers.Rescaling(1./255, input_shape=(224, 224, 3)),
    # ... other layers ...
])

print("\n=== DATASET INFORMATION ===")
print(f"Class names: {train_dataset.class_names}")
print(f"Number of classes: {len(train_dataset.class_names)}")

# Get the first batch to see what's inside
for images, labels in train_dataset.take(1):
    print(f"\nBatch shape - Images: {images.shape}, Labels: {labels.shape}")
    print(f"Image shape per sample: {images[0].shape}")
    print(f"Label (one-hot encoded): {labels[0].numpy()}")
    
    
