import torch
from config.config import random_state, device

class ImagePool:

    def __init__(self, pool_size: int):

        self.pool_size = pool_size
        if self.pool_size > 0:
            self.n_images = 0
            self.images = []

    def get(self, images: torch.Tensor) -> torch.Tensor:
        """
        Pool is filled until full.
        There is 50% chance to return image from previous batches.
        """

        if self.pool_size == 0:
            return images
        return_images = []
        for image in images:
            image = torch.unsqueeze(image.data, 0)

            if self.n_images < self.pool_size:
                self.images.append(image)
                return_images.append(image)
                self.n_images += 1
            else:
                p = torch.rand(1, device=device)[0]

                if p < 0.5:
                    id = torch.randint(
                        low=0, high=self.pool_size - 1, size=(1,), device=device
                    )[0]
                    return_images.append(self.images[id].clone())
                    self.images[id] = image
                else:
                    return_images.append(image)

        return_images = torch.cat(return_images, 0)
        return return_images
