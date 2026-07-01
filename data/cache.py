import diskcache
import os
from data.image_loader import ImageLoader
from config.cache_config import cache_dir, shards, timeout, size_limit


class Cache:

    def __init__(self, dir: str = "cache"):
        self.cache = diskcache.FanoutCache(
            os.path.join(cache_dir, dir),
            shards=shards,
            timeout=timeout,
            size_limit=size_limit,
        )

    def get_cache_data_file(self, path):
        # Check if the data is already in the cache
        if path in self.cache:
            return self.cache[path]  # Return cached data if available

        # If not in cache, process the image
        file = ImageLoader(path)
        data = file.get_image()

        # Store data in cache
        self.cache[path] = data

        return data
