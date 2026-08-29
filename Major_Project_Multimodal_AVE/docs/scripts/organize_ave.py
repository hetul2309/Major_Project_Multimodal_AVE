import os
import csv
import shutil
import argparse

def organize(raw_ave_dir, output_dir, csv_paths):
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Read CSV manifests and build mapping: video_filename -> class_name
    file_to_class = {}
    for csv_path in csv_paths:
        if not os.path.exists(csv_path):
            print(f"Warning: Manifest file not found: {csv_path}")
            continue
        
        with open(csv_path, 'r') as f:
            for row in csv.reader(f, delimiter=','):
                if len(row) < 2:
                    continue
                # row[1] format: "/Class_Name/video_id.mp4"
                parts = row[1].split('/')
                if len(parts) >= 3:
                    class_name = parts[1]
                    filename = parts[2]
                    file_to_class[filename] = class_name
                    
    print(f"Loaded mappings for {len(file_to_class)} videos from CSV manifests.")
    
    if not os.path.exists(raw_ave_dir):
        print(f"Error: Raw videos directory does not exist: {raw_ave_dir}")
        return
        
    # Scan flat raw AVE directory
    raw_files = os.listdir(raw_ave_dir)
    print(f"Found {len(raw_files)} files in raw AVE directory: {raw_ave_dir}")
    
    copied = 0
    skipped = 0
    
    for filename in raw_files:
        if not filename.endswith('.mp4'):
            continue
            
        if filename in file_to_class:
            class_name = file_to_class[filename]
            src_file = os.path.join(raw_ave_dir, filename)
            dst_class_dir = os.path.join(output_dir, class_name)
            os.makedirs(dst_class_dir, exist_ok=True)
            dst_file = os.path.join(dst_class_dir, filename)
            
            # Copy to organized folder
            shutil.copy2(src_file, dst_file)
            copied += 1
        else:
            skipped += 1
            
    print(f"\nSuccessfully organized {copied} videos into: {output_dir}")
    if skipped > 0:
        print(f"Skipped {skipped} files not found in the CSV manifests (unannotated/extra videos).")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Organize raw flat AVE videos into class folders using CSV manifests.")
    parser.add_argument('--raw_dir', type=str, required=True, help="Path to your extracted 'AVE' folder containing all raw .mp4 videos.")
    parser.add_argument('--out_dir', type=str, required=True, help="Destination directory where organized videos will be saved (e.g. 'AVE_organized').")
    args = parser.parse_args()
    
    # We load matching labels from all three manifests
    csv_files = [
        './data/train_AVE.csv',
        './data/val_AVE.csv',
        './data/test_AVE.csv'
    ]
    
    organize(args.raw_dir, args.out_dir, csv_files)
