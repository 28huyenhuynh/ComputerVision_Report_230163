import cv2

class LaplacianProcessor:
    def __init__(self):
        pass

    # =============================================================================
    # STEP 1: EDGE DETECTION (Week 2)
    # Topic: Laplacian (second derivative) edge detection
    # =============================================================================
    def apply_laplacian(self, img):
        """Apply Laplacian edge detection and return 8-bit image."""
        if img is None:
            return None

        # Ensure grayscale
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        lap = cv2.Laplacian(gray, cv2.CV_64F)
        lap = cv2.convertScaleAbs(lap)
        return lap
