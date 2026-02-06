import cv2
import numpy as np

class ErosionProcessor:
    def __init__(self):
        pass

    # =============================================================================
    # STEP 1: MORPHOLOGICAL FILTERING (Week 2)
    # Topic: Erosion
    # =============================================================================
    def apply_erosion(self, img, kernel_size=(5, 5), iterations: int = 1):
        """Apply erosion to shrink bright regions / remove small white noise."""
        if img is None:
            return None

        # Morphology typically expects a single channel (binary/grayscale)
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        kernel = np.ones(kernel_size, np.uint8)
        return cv2.erode(gray, kernel, iterations=iterations)
