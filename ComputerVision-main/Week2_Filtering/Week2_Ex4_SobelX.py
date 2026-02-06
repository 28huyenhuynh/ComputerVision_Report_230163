import cv2

class SobelXProcessor:
    def __init__(self):
        pass

    # =============================================================================
    # STEP 1: EDGE DETECTION (Week 2)
    # Topic: Sobel Edge Detection (X direction)
    # =============================================================================
    def apply_sobel_x(self, img, ksize: int = 3):
        """Compute Sobel gradient in X direction and return 8-bit image."""
        if img is None:
            return None

        # Ensure grayscale for gradient
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
        sobelx = cv2.convertScaleAbs(sobelx)
        return sobelx
