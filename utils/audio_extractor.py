import ffmpeg
import os
from config import OUTPUTS_AUDIO
from utils.logger import get_logger
logger = get_logger(__name__)

def extract_audio(video_path, output_folder=str(OUTPUTS_AUDIO)):

    os.makedirs(output_folder, exist_ok=True)

    video_name = os.path.splitext(
        os.path.basename(video_path)
    )[0]

    audio_path = os.path.join(
        output_folder,
        f"{video_name}.mp3"
    )

    try:

        stream = ffmpeg.input(video_path)

        stream = ffmpeg.output(
            stream,
            audio_path,
            format='mp3',
            acodec='libmp3lame'
        )

        ffmpeg.run(stream, overwrite_output=True)

        return {
            "success": True,
            "audio_path": audio_path
        }

    except ffmpeg.Error as e:

        return {
            "success": False,
            "error": e.stderr.decode('utf-8')
            if e.stderr else str(e)
        }

    except Exception as e:
        logger.exception("Audio extraction failed for: %s", video_path)
        return {"success": False, "error": str(e)}