import os

try:
    from moviepy.editor import VideoFileClip
except ImportError:
    from moviepy import VideoFileClip

try:
    from moviepy.audio.AudioClip import AudioArrayClip
except ImportError:
    try:
        # pyrefly: ignore [missing-import]
        from moviepy import AudioArrayClip
    except ImportError:
        pass

video_pth = './data/AVE_organized'
sound_list = os.listdir(video_pth)
save_pth = './data/audio'
print(sound_list)

for sound in sound_list:
    audio_pth = os.path.join(video_pth, sound)
    lis = os.listdir(audio_pth)
    if not os.path.exists(os.path.join(save_pth, sound)):
        os.makedirs(os.path.join(save_pth, sound))
    exist_lis = os.listdir(os.path.join(save_pth, sound))
    for audio_id in lis:
        if audio_id[-4:] != ".mp4":
            continue
        name = os.path.join(video_pth, sound, audio_id)
        try:
            video = VideoFileClip(name)
            audio = video.audio
            audio_name = audio_id[:-4] + '.wav'
            if audio_name in exist_lis:
                continue
            audio.write_audiofile(os.path.join(save_pth, sound, audio_name), fps=11000)
            print("finish video id: " + audio_name)
        except:
            print(name)


