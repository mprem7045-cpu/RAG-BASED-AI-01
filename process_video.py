# convert to videos to mp3
import os
import subprocess
import re

ffmpeg_path = r"C:\Users\user\Downloads\ffmpeg-master-latest-win64-gpl-shared\ffmpeg-master-latest-win64-gpl-shared\bin\ffmpeg.exe"

files = os.listdir("videos")
for file in files:
    print(file)
    match = re.search(r'Tutorial_#(\d+)', file)
    tutorial_number = match.group(1) if match else "unknown"
    file_name = file.replace(".mp4", "")
    print(tutorial_number, file_name)
    subprocess.run([ffmpeg_path, "-i", f"videos/{file}", "-q:a", "0", "-map", "a", f"audios/{tutorial_number}_{file_name}.mp3"]) 