import os
import cv2
import numpy as np
import shutil

RAW_DATA_DIR = os.path.join('data', 'raw')
VIDEO_DIR = os.path.join(RAW_DATA_DIR, 'videos')
ANNOT_DIR = os.path.join(RAW_DATA_DIR, 'annotations')

OUTPUT_DIR = os.path.join('data', 'processed')

ANNOT_TRAIN_FILE = os.path.join(ANNOT_DIR, 'Annot_TrainList.txt')
ANNOT_TEST_FILE = os.path.join(ANNOT_DIR, 'Annot_TestList.txt')
CLASS_IDX_FILE = os.path.join(ANNOT_DIR, 'classIdx.txt')

CLIP_LENGTH = 32
VIDEO_EXTENSION = '.avi'



def get_classes_to_ignore(class_file):

    ignored_classes = []
    try:
        with open(class_file, 'r') as f:
            for line in f:
                if 'id,label' in line:
                    continue

                parts = line.strip().split(',')
                if not parts or len(parts) < 2:
                    continue

                label_name = parts[1]
                if 'D0X' in label_name:
                    ignored_classes.append(label_name)

    except FileNotFoundError:
        print(f"Warning: {class_file} not found.")
        print("Assuming 'D0X' is the class to ignore.")
        return ['D0X']

    print(f"Found classes to ignore: {ignored_classes}")
    return ignored_classes


def process_annotation_file(file_path, split, classes_to_ignore):

    print(f"\nProcessing {split} set from: {file_path}")

    try:
        with open(file_path, 'r') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"Error: Annotation file not found at {file_path}")
        print("Please make sure your files are in the correct directory structure.")
        return

    total_clips = 0
    processed_clips = 0

    for line in lines:
        line = line.strip()
        if not line or 'video,label' in line:
            continue  # Skip empty lines or header

        total_clips += 1
        try:
            video_name, label_str, label_id, start_frame, end_frame, num_frames = line.split(',')

            if label_str in classes_to_ignore:
                continue

            start_frame = int(start_frame)
            end_frame = int(end_frame)

            video_file_path = os.path.join(VIDEO_DIR, video_name + VIDEO_EXTENSION)

            clip_folder_name = f"{video_name}_{start_frame}"
            output_clip_dir = os.path.join(OUTPUT_DIR, split, label_str, clip_folder_name)

            frames = extract_frames(video_file_path, start_frame, end_frame)
            if not frames:
                print(f"Warning: Could not extract frames for {video_file_path}")
                continue

            resampled_frames = resample_frames(frames, CLIP_LENGTH)
            if not resampled_frames:
                continue

            os.makedirs(output_clip_dir, exist_ok=True)
            save_frames(resampled_frames, output_clip_dir)

            processed_clips += 1
            if processed_clips % 100 == 0:
                print(f"  Processed {processed_clips} clips...")

        except Exception as e:
            print(f"Error processing line: {line}")
            print(f"  Error: {e}")

    print(f"Finished processing {split} set.")
    print(f"  Total lines in file: {total_clips}")
    print(f"  Successfully processed and saved: {processed_clips} clips")


def extract_frames(video_path, start_frame, end_frame):
    frames = []
    if not os.path.exists(video_path):
        print(f"  Video file not found: {video_path}")
        return None

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  Error opening video file: {video_path}")
        return None

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    current_frame = start_frame
    while current_frame <= end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        current_frame += 1

    cap.release()
    return frames


def resample_frames(frames, num_frames_to_sample):
    num_original_frames = len(frames)
    if num_original_frames == 0:
        return None

    indices = np.linspace(0, num_original_frames - 1, num=num_frames_to_sample, dtype=int)

    resampled_frames = [frames[i] for i in indices]
    return resampled_frames


def save_frames(frames, output_dir):
    for i, frame in enumerate(frames):
        frame_filename = f"frame_{i + 1:04d}.jpg"
        frame_path = os.path.join(output_dir, frame_filename)
        cv2.imwrite(frame_path, frame)


def main():
    print("--- Starting Data Preparation ---")

    if not os.path.exists(VIDEO_DIR):
        print(f"Error: Video directory not found: {VIDEO_DIR}")
        print("Please create this folder and put your MP4 files in it.")
        return
    if not os.path.exists(ANNOT_DIR):
        print(f"Error: Annotation directory not found: {ANNOT_DIR}")
        return

    ignored_classes = get_classes_to_ignore(CLASS_IDX_FILE)

    if os.path.exists(OUTPUT_DIR):
        print(f"Found existing output directory. Removing: {OUTPUT_DIR}")
        shutil.rmtree(OUTPUT_DIR)

    print(f"Creating new output directory: {OUTPUT_DIR}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    os.makedirs(os.path.join(OUTPUT_DIR, 'train'), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, 'test'), exist_ok=True)

    process_annotation_file(ANNOT_TRAIN_FILE, 'train', ignored_classes)

    process_annotation_file(ANNOT_TEST_FILE, 'test', ignored_classes)

    print("\n--- Data Preparation Complete! ---")
    print(f"Your processed dataset is now ready in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()