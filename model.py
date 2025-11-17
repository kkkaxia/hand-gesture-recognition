import torch
import torch.nn as nn
import torchvision.models as models


def load_pretrained_model(num_classes):
    """
    Loads a pre-trained 3D-ResNet-18 model with weights from
    the Kinetics-400 dataset, and replaces the final
    classification layer (the "head") to match our number of classes.

    This is the core of "Transfer Learning" or "Fine-Tuning".

    :param num_classes: The number of output classes for our project (e.g., 12)
    :return: A 3D-ResNet-18 model ready for fine-tuning
    """
    print(f"Loading pre-trained 3D-ResNet-18 model (Kinetics-400 weights)...")

    # Load the model with pre-trained weights
    # R3D_18 = ResNet 3D, 18 layers
    # KINETICS400_V1 = Weights from the Kinetics-400 video dataset
    model = models.video.r3d_18(weights=models.video.R3D_18_Weights.KINETICS400_V1)

    # --- This is the "Head Surgery" ---

    # 1. Get the number of input features for the original final layer
    # 'model.fc' is the name of the final fully-connected (fc) layer in ResNet
    # 'in_features' is the number of neurons coming into it (e.g., 512)
    num_ftrs = model.fc.in_features

    # 2. Replace the final layer
    # We replace 'model.fc' with a brand new, randomly-initialized
    # Linear layer. This new layer has the same input features (num_ftrs)
    # but has 'num_classes' (12) as its output.
    model.fc = nn.Linear(num_ftrs, num_classes)

    # --- End of "Head Surgery" ---

    print("Model loaded and final layer replaced successfully.")
    print(f"New classifier head: Linear(in_features={num_ftrs}, out_features={num_classes})")

    return model


if __name__ == '__main__':
    """
    A simple "self-test" to run when this file is executed directly.
    This ensures our function works and the model has the correct
    output shape.
    """
    print("Running model self-test...")

    NUM_CLASSES_TEST = 12
    BATCH_SIZE_TEST = 4
    CLIP_LENGTH_TEST = 32
    IMG_SIZE_TEST = 112
    CHANNELS_TEST = 3

    model = load_pretrained_model(num_classes=NUM_CLASSES_TEST)

    # Create a "fake" batch of video data
    # Shape: (Batch, Channels, Depth, Height, Width)
    dummy_video_batch = torch.randn(
        BATCH_SIZE_TEST,
        CHANNELS_TEST,
        CLIP_LENGTH_TEST,
        IMG_SIZE_TEST,
        IMG_SIZE_TEST
    )

    print(f"Passing dummy batch with shape: {dummy_video_batch.shape}")

    # Pass the fake data through the model
    with torch.no_grad():  # We don't need gradients for this test
        outputs = model(dummy_video_batch)

    print(f"Model output shape: {outputs.shape}")

    # The output shape should be (Batch Size, Num Classes)
    assert outputs.shape == (BATCH_SIZE_TEST, NUM_CLASSES_TEST)

    print("Model self-test passed!")