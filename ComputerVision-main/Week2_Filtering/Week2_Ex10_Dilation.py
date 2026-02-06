import cv2
import numpy as np

class DilationProcessor:
    def __init__(self):
        pass

    # =============================================================================
    # STEP 1: MORPHOLOGICAL FILTERING (Week 2)
    # Topic: Dilation
    # =============================================================================
    def apply_dilation(self, img, kernel_size=(5, 5), iterations: int = 1):
        """Apply dilation to expand bright regions / fill small holes."""
        if img is None:
            return None

        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        kernel = np.ones(kernel_size, np.uint8)
        return cv2.dilate(gray, kernel, iterations=iterations)
