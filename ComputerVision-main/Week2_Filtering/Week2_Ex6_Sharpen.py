import cv2
import numpy as np

class SharpenProcessor:
    def __init__(self):
        pass

    # =============================================================================
    # STEP 1: IMAGE ENHANCEMENT (Week 2)
    # Topic: Sharpening Filter (kernel-based)
    # =============================================================================
    def apply_sharpen(self, img):
        """Sharpen an image using a 3x3 kernel (as shown in the slides)."""
        if img is None:
            return None

        kernel = np.array([
            [0, 1, 0],
            [1, 5, 1],
            [0, 1, 0]
        ], dtype=np.float32)

        return cv2.filter2D(img, -1, kernel)
