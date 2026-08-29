import shutil
import subprocess
import os
import argparse
import glob
from PIL import Image

try:
    from moviepy.editor import VideoFileClip
except ImportError:
    from moviepy import VideoFileClip

def extract_frames(video, dst):
    try:
        clip = VideoFileClip(video)
        duration = clip.duration
        fps = 8
        step = 1.0 / fps
        
        frame_idx = 1
        t = 0.0
        while t < duration:
            frame = clip.get_frame(t)
            img = Image.fromarray(frame)
            img.save(os.path.join(dst, f"{frame_idx:06d}.jpg"), quality=90)
            frame_idx += 1
            t += step
        clip.close()
    except Exception as e:
        print(f"Error extracting frames for {video}: {e}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out_dir', dest='out_dir', type=str, default='./data/frames')
    parser.add_argument('--video_path', dest='video_path', type=str, default='./data/AVE_organized')
    args = parser.parse_args()

    vid_list = os.listdir(args.video_path)

    for vid in vid_list:
        vid_pth = os.path.join(args.video_path, vid)
        lis = os.listdir(vid_pth)
        if not os.path.exists(os.path.join(args.out_dir, vid)):
            os.makedirs(os.path.join(args.out_dir, vid))
        print(vid)
        # if vid != "Frying":
        #     continue
        for vid_id in lis:
            if vid_id[-4:] != ".mp4":
                continue
            name = os.path.join(args.video_path, vid, vid_id)
            dst = os.path.join(args.out_dir, vid, vid_id)
            print(dst)
            if not os.path.exists(dst):
                os.makedirs(dst)
            extract_frames(name, dst)
            print("finish video id: " + vid_id)

