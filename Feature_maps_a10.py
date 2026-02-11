import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.applications import vgg16, resnet50, inception_v3


# 1. FUNCTION: Prepares the image for a specific model
def prepare_image(img_path, size):
    img = tf.keras.preprocessing.image.load_img(img_path, target_size=size)
    x = tf.keras.preprocessing.image.img_to_array(img)
    x = np.expand_dims(x, axis=0) # Add batch dimension
    return x

# 2. FUNCTION: Creates a "Sub-Model" to look at specific layers
def get_feature_maps(model, layer_names, processed_img):
    # Get the actual output of each named layer
    outputs = [model.get_layer(name).output for name in layer_names]
    # Create a new model that starts at the input and ends at those layers
    visual_model = tf.keras.models.Model(inputs=model.input, outputs=outputs)
    return visual_model.predict(processed_img)

# 3. FUNCTION: Plots the maps side-by-side
def plot_maps(model_name, feature_maps, layer_names):
    plt.figure(figsize=(15, 5))
    plt.suptitle(f"Feature Maps for {model_name}")
    
    for i, f_map in enumerate(feature_maps):
        plt.subplot(1, 3, i + 1)
        # We show the 1st filter channel [0, :, :, 0]
        plt.imshow(f_map[0, :, :, 0], cmap='viridis')
        plt.title(layer_names[i])
        plt.axis('off')
    plt.savefig("feature_maps.png")

# 4. MAIN TASK: Runs the logic for a specific model
def run_visualization(model_info, img_path):
    # Load the big model
    model = model_info['func'](weights='imagenet')
    
    # Prepare image
    raw_img = prepare_image(img_path, model_info['size'])
    processed_img = model_info['preprocess'](raw_img)
    
    # Get and Plot maps
    maps = get_feature_maps(model, model_info['layers'], processed_img)
    plot_maps(model_info['name'], maps, model_info['layers'])

def main():
    img_path = 'cat.jpg' # Make sure this file exists!


    
    favorite_models = [
        {
            "name": "VGG16",
            "func": vgg16.VGG16,
            "preprocess": vgg16.preprocess_input,
            "size": (224, 224),
            "layers": ['block1_conv1', 'block3_conv1', 'block5_conv1']
        },
        {
            "name": "ResNet50",
            "func": resnet50.ResNet50,
            "preprocess": resnet50.preprocess_input,
            "size": (224, 224),
            "layers": ['conv1_conv', 'conv3_block1_1_conv', 'conv5_block1_1_conv']
        },
        {
            "name": "InceptionV3",
            "func": inception_v3.InceptionV3,
            "preprocess": inception_v3.preprocess_input,
            "size": (299, 299),
            "layers": ['conv2d', 'mixed3', 'mixed5']
        }
    ]

    for m in favorite_models:
        run_visualization(m, img_path)

if __name__ == "__main__":
    main()

