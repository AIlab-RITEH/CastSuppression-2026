import matplotlib.image as mpimg
import numpy as np
import torchvision.transforms.functional as f
import cv2
from config.config import image_size


class ImageLoader:

    def __init__(self, path, to_rgb=True, to_tensor=True):
        self.image = self._read_image_opencv(path)
        self._pad_image_()
        if to_rgb:
            self._to_rgb()
        if to_tensor:
            self._to_tensor()

    def _read_image_matplotlib2(self, input_filename: str) -> np.ndarray:
        """
        Read an image file with matplotlib and return a torch.Tensor.
        Almost as fast as reading numpy or tensor directly.
        :param input_filename: Source image file path.
        :return: torch.Tensor of shape (C, H, W).
        """
        # https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.imread.html
        # numpy_array is a numpy.array of shape: (H, W), (H, W, 3), or (H, W, 4)
        # where H = height, W = width
        return mpimg.imread(input_filename)

    def _read_image_opencv(self, input_filename: str) -> np.ndarray:
        """
        Read an image file with matplotlib and return a torch.Tensor.
        Almost as fast as reading numpy or tensor directly.
        :param input_filename: Source image file path.
        :return: np.ndarray.
        """
        return cv2.imread(input_filename, cv2.IMREAD_GRAYSCALE)

    def _pad_image_(self):
        """
        Function for resizing the image to the desired dimensions
        First the image is resized then it is zero-padded to the desired
        size given in the argument
        """
        # Grab the old_size
        _old_size = self.image.shape[:2]  # old_size is in (height, width) format
        # Calculate new size
        _ratio = float(image_size) / max(_old_size)
        _new_size = tuple([int(_x * _ratio) for _x in _old_size])

        # new_size should be in (width, height) format
        self.image = cv2.resize(self.image, (_new_size[1], _new_size[0]))

        # Calculate padding
        _delta_w = image_size - _new_size[1]
        _delta_h = image_size - _new_size[0]
        _top, _bottom = _delta_h // 2, _delta_h - (_delta_h // 2)
        _left, _right = _delta_w // 2, _delta_w - (_delta_w // 2)

        # Pad
        color = [0, 0, 0]

        self.image = cv2.copyMakeBorder(
            self.image, _top, _bottom, _left, _right, cv2.BORDER_CONSTANT, value=color
        )

    def _to_rgb(self):
        self.image = cv2.cvtColor(self.image, cv2.COLOR_GRAY2RGB)

    def _to_tensor(self):
        self.image = f.to_tensor(self.image)

    def get_image(self):
        return self.image
