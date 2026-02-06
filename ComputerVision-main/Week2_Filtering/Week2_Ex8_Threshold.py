import cv2

class ThresholdProcessor:
    def __init__(self):
        pass

    # =============================================================================
    # STEP 1: BASIC SEGMENTATION (Week 2)
    # Topic: Binary Thresholding
    # =============================================================================
    def apply_binary_threshold(self, img, thresh: int = 128, max_val: int = 255):
        """Convert image to binary using a fixed threshold."""
        if img is None:
            return None

        # Ensure grayscale
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        _, binary = cv2.threshold(gray, thresh, max_val, cv2.THRESH_BINARY)
        return binary
