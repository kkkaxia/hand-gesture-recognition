import os
import cv2
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

#standard ImageNet normalization constants
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def get_transforms(split, clip_length):
    """
    Defines the image processing and augmentation pipeline.

    For 'train', we apply data augmentation (random flip, random crop).
    For 'val' (validation/test), we use deterministic center cropping.
    """
    if split == 'train':
        return transforms.Compose([
            # 1. Convert PIL Image to PyTorch tensor (0-1 range)
            transforms.ToTensor(),

            # 2. Resize to a standard intermediate size
            # (h=128, w=171) is a common size for 3D-CNNs
            transforms.Resize((128, 171)),

            # 3. Data Augmentation: Randomly change brightness, contrast, etc.
            # This forces the model to ignore color/lighting and
            # focus on shape and motion.
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),

            # 4. Normalize with ImageNet stats
            transforms.Normalize(mean=MEAN, std=STD),

            # 5. Data Augmentation: Randomly flip 50% of clips
            transforms.RandomHorizontalFlip(p=0.5),

            # 6. Data Augmentation: Take a random 112x112 crop
            # This teaches the model to not rely on the gesture
            # being in the exact center of the frame.
            transforms.RandomCrop((112, 112)),
        ])
    else:  # 'val' or 'test'
        return transforms.Compose([
            # 1. Convert PIL Image to PyTorch tensor (0-1 range)
            transforms.ToTensor(),

            # 2. Resize to a standard intermediate size
            transforms.Resize((128, 171)),

            # 3. Normalize with ImageNet stats
            transforms.Normalize(mean=MEAN, std=STD),

            # 4. Deterministic Crop: Take the center 112x112 crop
            # We do this for validation/testing to get a consistent
            # score, not a random one.
            transforms.CenterCrop((112, 112)),
        ])


class GestureDataset(Dataset):
    """
    A custom PyTorch Dataset class to load, process, and serve
    gesture clips from our 'data/processed' folder structure.
    """

    def __init__(self, data_dir, clip_length, split):
        """
        Initializes the dataset by finding all clips and their labels.

        :param data_dir: Path to the 'train' or 'test' directory
                         (e.g., 'data/processed/train')
        :param clip_length: The number of frames per clip (e.g., 32)
        :param split: 'train' or 'val', to determine which transforms to use
        """
        self.data_dir = data_dir
        self.clip_length = clip_length
        self.split = split
        self.transforms = get_transforms(split, clip_length)

        self.clips = []  # List to store (clip_path, label_index) tuples

        # Find all classes (e.g., 'B0A', 'G11', ...) and map them to indices
        self.classes, self.class_to_idx = self._find_classes()

        # Build the master list of all clips
        self._find_all_clips()

    def _find_classes(self):
        """Finds all subdirectories (classes) in the data directory."""
        classes = sorted([d.name for d in os.scandir(self.data_dir) if d.is_dir()])
        class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}
        return classes, class_to_idx

    def _find_all_clips(self):
        """
        Builds a list of all clips. Each item is a tuple:
        (path_to_clip_folder, class_index)
        """
        for class_name in self.classes:
            class_idx = self.class_to_idx[class_name]
            class_path = os.path.join(self.data_dir, class_name)

            for clip_folder in sorted(os.scandir(class_path), key=lambda e: e.name):
                if clip_folder.is_dir():
                    # Add the clip path and its corresponding class index
                    self.clips.append((clip_folder.path, class_idx))

    def __len__(self):
        """Returns the total number of clips in the dataset."""
        return len(self.clips)

    def __getitem__(self, idx):
        """
        Gets a single processed clip and its label.
        This is the "workhorse" function of the dataset.

        :param idx: The index of the clip to fetch.
        :return: A tuple (clip_tensor, label_tensor)
        """
        # Get the path and label for the requested clip
        clip_path, label = self.clips[idx]

        frames = []

        # Loop from 1 to clip_length (e.g., 1 to 32)
        for i in range(1, self.clip_length + 1):
            # Build the path for each frame (e.g., 'frame_0001.jpg')
            frame_filename = f"frame_{i:04d}.jpg"
            frame_path = os.path.join(clip_path, frame_filename)

            # Read the image using OpenCV
            img = cv2.imread(frame_path)
            if img is None:
                print(f"Error reading frame: {frame_path}")
                # As a fallback, use the previous frame or a black image
                if frames:
                    img = frames[-1]
                else:
                    img = Image.new('RGB', (112, 112))  # Fallback black image

            # Convert from OpenCV's BGR format to standard RGB
            # The transforms expect RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Convert from a NumPy array to a PIL Image, which transforms expect
            img_pil = Image.fromarray(img_rgb)

            # Apply the transform "recipe" (resize, crop, normalize)
            transformed_img_tensor = self.transforms(img_pil)
            frames.append(transformed_img_tensor)

        # Stack the list of 32 (C, H, W) tensors into a single (C, D, H, W) tensor
        # C = Channels (3), D = Depth (32), H = Height (112), W = Width (112)
        # We stack on dim=1 to make Depth (clip_length) the second dimension
        clip_tensor = torch.stack(frames, dim=1)

        # Convert the label index (e.g., 5) to a tensor
        label_tensor = torch.tensor(label, dtype=torch.long)

        return clip_tensor, label_tensor