import os
import re
import time

from utils.logger import get_logger

logger = get_logger(__name__)

# Strip path separators and dangerous characters from uploaded filenames, and replace spaces with underscores.
def _sanitize_filename(filename):
    filename = os.path.basename(filename)
    filename = re.sub(r'[<>:"/\\|?*]', '', filename)
    filename = filename.replace(" ", "_")
    filename = re.sub(r'_+', '_', filename)
    filename = filename.strip("_")
    return filename or "upload"


def save_uploaded_file(uploaded_file, save_folder="temp"):

    os.makedirs(save_folder, exist_ok=True)

    safe_name = _sanitize_filename(uploaded_file.name)

    file_path = os.path.join(save_folder, safe_name)

    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    logger.info("Uploaded file saved: %s", file_path)

    return file_path


def cleanup_old_files(folder: str, max_age_hours: float = 2.0):
    """
    Deletes files older than max_age_hours from the given folder.
    Silently skips files it cannot delete.
    """

    if not os.path.isdir(folder):
        return

    cutoff = time.time() - max_age_hours * 3600
    deleted = 0

    for fname in os.listdir(folder):
        fpath = os.path.join(folder, fname)
        try:
            if os.path.isfile(fpath) and os.path.getmtime(fpath) < cutoff:
                os.remove(fpath)
                deleted += 1
                logger.info("Cleaned up old file: %s", fpath)
        except OSError as e:
            logger.warning("Could not delete %s: %s", fpath, e)

    if deleted:
        logger.info("Cleanup complete — removed %d file(s) from %s", deleted, folder)