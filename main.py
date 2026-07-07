import os
import sys
import zipfile
from pathlib import Path
import re
import math

import numpy as np
import requests
from PIL import Image
# import torch
# import lpips


# CONFIG
PROJECT_DIR = Path(__file__).parent

ZIP_FILE = PROJECT_DIR / "Dataset.zip"  # Path to the downloaded dataset zip
DATASET_DIR = PROJECT_DIR / "dataset"   # Unzipped folder
TEMP_OUT_DIR = PROJECT_DIR / "submission_temp"  # Temporary folder for forged images
FILE_PATH = PROJECT_DIR / "submission.zip"      # Final file to upload

# 1. UNZIP DATASET
if not DATASET_DIR.exists():
    if not os.path.exists(ZIP_FILE):
        raise FileNotFoundError(f"Could not find {ZIP_FILE}. Please download the dataset first.")

    print(f"Unzipping {ZIP_FILE}...")
    with zipfile.ZipFile(ZIP_FILE, "r") as zip_ref:
        zip_ref.extractall(PROJECT_DIR)
else:
    print("Dataset already extracted.")

# Ensure output directory exists
TEMP_OUT_DIR.mkdir(exist_ok=True)


# 2. frequency-based forgery attack
print("Building forgery submission...")

# Map the Dataset structure: (Source_Folder, Target_Start, Target_Stop)
CATEGORIES = [
    ("WM_1", 1, 25),
    ("WM_2", 26, 50),
    ("WM_3", 51, 75),
    ("WM_4", 76, 100),
    ("WM_5", 101, 125),
    ("WM_6", 126, 150),
    ("WM_7", 151, 175),
    ("WM_8", 176, 200),
]


TARGET_PSNR = 35.5
# TARGET_LPIPS = 0.03
# device = "cuda" if torch.cuda.is_available() else "cpu"
# lpips_model = lpips.LPIPS(net="alex").to(device)
# lpips_model.eval()


def load_img(path):
    return np.array(Image.open(path).convert("RGB")).astype(np.float32) / 255.0

def save_img(arr, path):
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)

def psnr(original, forged):
    mse = np.mean((original - forged) ** 2)
    return 99.0 if mse <= 1e-12 else 10.0 * math.log10(1.0 / mse)

# LPIPS helper functions
# def image_to_lpips_tensor(img):
#     tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float()
#     tensor = tensor * 2.0 - 1.0
#     return tensor.contiguous().to(device)
#
# def lpips_distance(original, forged):
#     original_tensor, forged_tensor = image_to_lpips_tensor(original), image_to_lpips_tensor(forged)
#     with torch.no_grad():
#         distance = lpips_model(original_tensor, forged_tensor)
#     return float(distance.item())

# to convert an image into a frequency domain representation
def fft_magnitude(img):
    gray = img.mean(axis=2)
    fft = np.fft.fft2(gray)
    fft = np.fft.fftshift(fft)
    return np.log(np.abs(fft) + 1e-8) # the log magnitude of the frequency values # we take log for better stabality 

# to decide which frequency locations are allowed to receive the estimated watermark pattern
def frequency_mask(shape, low=0.05, high=0.55):
    h, w = shape
    y = np.linspace(-1, 1, h)
    x = np.linspace(-1, 1, w)
    xx, yy = np.meshgrid(x, y)
    radius = np.sqrt(xx ** 2 + yy ** 2)
    mask = ((radius >= low) & (radius <= high)).astype(np.float32)
    return mask

# this estimation is computed by average FFT log-magnitude of watermarked images minus average FFT log-magnitude of the corresponding clean batch
def estimate_watermark(source_wm, target_start, target_stop):
    source_dir = DATASET_DIR / "watermarked_sources" / source_wm
    source_images = sorted(source_dir.glob("*.png"), key=lambda path: int(re.findall(r"\d+", path.stem)[-1]))
    target_dir = DATASET_DIR / "clean_targets"
    target_images = [target_dir / f"{number}.png" for number in range(target_start, target_stop + 1)]

    source_logs = [fft_magnitude(load_img(source_path)) for source_path in source_images]
    target_logs = [fft_magnitude(load_img(target_path)) for target_path in target_images]

    avg_source = np.mean(source_logs, axis=0)
    avg_target = np.mean(target_logs, axis=0)

    estimation = avg_source - avg_target
    estimation = estimation - estimation.mean()
    estimation = estimation / np.percentile(np.abs(estimation), 99)
    estimation = np.clip(estimation, -1.0, 1.0)

    return estimation.astype(np.float32)

# here we forge estimated frequency-domain watermark to a clean target image.
# The phase is kept unchanged to preserve visual content. only the magnitude is modified by the estimated watermark.
def forge(target_img, estimation, beta):
    h, w, _ = target_img.shape

    mask = frequency_mask((h, w), low=0.05, high=0.55)

    forged_img = np.zeros_like(target_img)
    for channel_index in range(3):
        channel = target_img[..., channel_index]

        fft = np.fft.fft2(channel)
        phase = np.angle(fft)
        magnitude = np.abs(fft)
        log_magnitude_shifted = np.fft.fftshift(np.log(magnitude + 1e-8))
        forged_log_magnitude_shifted = log_magnitude_shifted + beta * mask * estimation
        forged_magnitude = np.exp(np.fft.ifftshift(forged_log_magnitude_shifted))

        forged_fft = forged_magnitude * np.exp(1j * phase)
        forged_img[..., channel_index] = np.fft.ifft2(forged_fft).real

    forged_img = np.clip(forged_img, 0, 1)
    return forged_img

# searches for the best possible beta that keeps the forged images close to the clean images with respect to TARGET_PSNR or TARGET_LPIPS
def calc_beta(target_start, target_stop, estimation):
    # sample_numbers = range(target_start, target_stop + 1)
    sample_numbers = [ target_start, target_start + 6, target_start + 12, target_start + 18, target_stop] # 5 representative images from the given group
    sample_numbers = [ number for number in sample_numbers if target_start <= number <= target_stop ]
    low, high = 0.0, 1.5
  
    for _ in range(12):
        mid = (low + high) / 2.0
        scores = []
        for number in sample_numbers:
            target_path = DATASET_DIR / "clean_targets" / f"{number}.png"
            target_img = load_img(target_path)
            forged_img = forge(target_img, estimation, mid)
            scores.append(psnr(target_img, forged_img))
            #scores.append(lpips_distance(target_img, forged_img))

        # mean_lpips = np.mean(scores)
        mean_psnr = np.mean(scores)
        if mean_psnr > TARGET_PSNR:
            # image is still close enough so beta can be stronger
            low = mid
        else:
            # image changed too much so beta is too strong
            high = mid
        # if mean_lpips < TARGET_LPIPS:
            # low = mid
        # else:
            # high = mid
    return low


# this loop is to estimate watermark using the defined funcs and to get beta values
estimations = {}
BETA_BY_GROUP = {}
for source_wm, target_start, target_stop in CATEGORIES:
    estimation = estimate_watermark(source_wm, target_start, target_stop)
    estimations[source_wm] = estimation
    beta = calc_beta(target_start=target_start, target_stop=target_stop, estimation=estimation)
    BETA_BY_GROUP[source_wm] = beta

print("\nBETA_BY_GROUP = {")
for source_wm, beta in BETA_BY_GROUP.items():
    print(f'    "{source_wm}": {beta:.3f},')
print("}")


# forge the estimated watermark to the clean target images
total_processed = 0

for source_wm, target_start, target_stop in CATEGORIES:
    print(f"Processing {source_wm} dataset -> Forging onto images {target_start}.png to {target_stop}.png ...")

    estimation = estimations[source_wm]
    beta = BETA_BY_GROUP[source_wm]

    for number in range(target_start, target_stop + 1):
        target_path = DATASET_DIR / "clean_targets" / f"{number}.png"
        if not target_path.exists():
            raise FileNotFoundError(f"Missing target image: {target_path}")

        # Load target clean image
        target_arr = load_img(target_path)

        # Apply frequency domain watermark forgery
        forged_img = forge(target_arr, estimation, beta)

        out_path = TEMP_OUT_DIR / target_path.name
        save_img(forged_img, out_path)
        total_processed += 1

print(f"\nSuccessfully forged {total_processed} images.")
if total_processed != 200:
    print(f"[WARNING] Expected 200 images, but processed {total_processed}. Your submission may be rejected!")


# 3. PACKAGE INTO FLAT ZIP FILE
print(f"\nPackaging images into {FILE_PATH}...")

with zipfile.ZipFile(FILE_PATH, "w", zipfile.ZIP_DEFLATED) as zipf:
    for img_path in TEMP_OUT_DIR.glob("*.png"):
        zipf.write(img_path, arcname=img_path.name)

print(f"Saved submission file to {FILE_PATH}") 
