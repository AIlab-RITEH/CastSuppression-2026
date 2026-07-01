import os


def create_directories_if_not_exist(path: str) -> None:
    os.makedirs(path, exist_ok=True)
