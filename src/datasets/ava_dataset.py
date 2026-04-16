import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
import numpy as np
from torchvision import transforms

class AVADataset(Dataset):
    """
    Dataset for the AVA (A/esthetic Visual Analysis) dataset.
    Calculates a single aesthetic score (0-10) per image using a weighted average.
    """
    def __init__(self, ava_txt_path, images_dir, transform=None):
        """
        Args:
            ava_txt_path (str): Path to the AVA.txt file.
            images_dir (str): Directory where images are stored.
            transform (callable, optional): Transform to be applied on a sample.
        """
        self.images_dir = images_dir
        self.transform = transform
        self.samples = []

        # Load AVA.txt
        # Format: Index, Image_ID, Count_1, ..., Count_10, Tag_ID_1, Tag_ID_2, Challenge_ID
        # We need to calculate the weighted average from columns 3 to 12.

        # Using pandas for efficient parsing
        df = pd.read_csv(
            ava_txt_path,
            sep=r'\s+',
            header=None,
            usecols=range(15)
        )

        for _, row in df.iterrows():
            image_id = str(int(row[1]))

            # Extract counts for ratings 1 to 10
            # row[2] is count for rating 1, row[11] is count for rating 10
            counts = row[2:12].values.astype(float)
            ratings = np.arange(1, 11)

            # Calculate weighted average
            total_votes = np.sum(counts)
            if total_votes > 0:
                weighted_avg = np.sum(ratings * counts) / total_votes

                # Construct image path
                image_path = os.path.join(self.images_dir, f"{image_id}.jpg")

                # We check if the file exists to avoid runtime errors during training
                # Note: In a real scenario, we'd probably want to check this once during init
                # but for the sake of this task, we'll add it to samples and handle in __getitem__
                self.samples.append((image_path, weighted_avg))

        print(f"Loaded {len(self.samples)} potential samples from {ava_txt_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, score = self.samples[idx]

        if not os.path.exists(img_path):
            # In a real training loop, we might want to skip this index or return a sentinel
            # For now, we raise an error to alert the user that the dataset is incomplete
            raise FileNotFoundError(f"Image file not found: {img_path}. Please extract the AVA images archive.")

        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            raise RuntimeError(f"Error loading image {img_path}: {e}")

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(score, dtype=torch.float32)

if __name__ == "__main__":
    # Quick test
    TEST_AVA_TXT = "/home/charles/code/AVA_dataset_ultrasound/AVA.txt" # Using a fallback or checking if it exists
    if not os.path.exists(TEST_AVA_TXT):
         TEST_AVA_TXT = "/home/charles/code/AVA_dataset_full/AVA.txt"

    TEST_IMAGES_DIR = "/home/charles/code/AVA_dataset_full/images/"

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    if os.path.exists(TEST_AVA_TXT):
        try:
            dataset = AVADataset(TEST_AVA_TXT, TEST_IMAGES_DIR, transform=test_transform)
            print(f"Dataset size: {len(dataset)}")
            if len(dataset) > 0:
                # Try to access the first sample, but handle the error if images aren't extracted
                try:
                    img, score = dataset[0]
                    print(f"Sample score: {score.item()}")
                    print(f"Image shape: {img.shape}")
                except FileNotFoundError as e:
                    print(f"Verification skip: {e}")
        except Exception as e:
            print(f"Test failed: {e}")
    else:
        print("Test path not found. Skipping test.")
