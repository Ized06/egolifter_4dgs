import os
import cv2
from tqdm import tqdm
import pdb
import subprocess
from natsort import natsorted
from moviepy.editor import ImageSequenceClip, clips_array
from glob import glob



image_folder = '/home/zxiao10/project/gs/egolifter/adt_processed/Apartment_release_multiskeleton_party_seq121/images'


output_folder = '/home/zxiao10/project/gs/egolifter/adt_processed/Apartment_release_multiskeleton_party_seq121/images_ds2'
if not os.path.exists(output_folder):
    os.makedirs(output_folder)
output_videos = '/home/zxiao10/project/gs/egolifter/adt_processed/Apartment_release_multiskeleton_party_seq121/ds2.mp4'

images = [img for img in os.listdir(image_folder) if img.endswith(".jpg") or img.endswith(".png")]
images.sort()

if not images:
    print("No images found in the specified folder.")
    exit()

first_image = cv2.imread(os.path.join(image_folder, images[0]))
original_height, original_width = first_image.shape[:2]

downsampled_size = (original_width // 2, original_height // 2)


# fourcc = cv2.VideoWriter_fourcc(*'avc1')
# video = cv2.VideoWriter(output_videos, fourcc, 30.0, downsampled_size)

for image in tqdm(images):
    img = cv2.imread(os.path.join(image_folder, image))
    rotated_img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    downsampled_img = cv2.resize(rotated_img, downsampled_size)
    output_path = os.path.join(output_folder, image)
    cv2.imwrite(output_path, downsampled_img)

# # video.release()
# print(f"Video saved as {output_videos}")



print(f"Concating to video")
gt_paths = natsorted(glob(os.path.join(output_folder, f"*.jpg")))
clip_gt = ImageSequenceClip(gt_paths, fps=30)
clip_gt.write_videofile(output_videos)
    

