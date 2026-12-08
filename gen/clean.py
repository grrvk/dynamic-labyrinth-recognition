import os
from pathlib import Path

from gen.paths import FORMATTED_DIR_NAME, REPO_DIR, RESULTS_DIR


def is_folder_empty(folder_path):
    for item in Path(folder_path).iterdir():
        if item.is_file():
            return False
        if item.is_dir() and not is_folder_empty(item):
            return False
    return True


def delete_empty_dataset_folders(root_dir):
    root_path = Path(root_dir)
    deleted_count = 0

    for current_dir in sorted(
        root_path.rglob("*"), key=lambda p: len(p.parts), reverse=True
    ):
        if current_dir.is_dir() and is_folder_empty(current_dir):
            try:
                os.rmdir(current_dir)
                print(f"Deleted empty folder: {current_dir}")
                deleted_count += 1
            except OSError as e:
                print(f"Error deleting {current_dir}: {e}")

    print(f"\nTotal deleted empty folders: {deleted_count}")


if __name__ == "__main__":
    delete_empty_dataset_folders(RESULTS_DIR)
    delete_empty_dataset_folders(REPO_DIR / FORMATTED_DIR_NAME)
