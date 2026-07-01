from config.config import project_dir
import os

cache_dir = os.path.join(project_dir, "data_cache")
shards = 20
timeout = 1
size_limit = 3e11
