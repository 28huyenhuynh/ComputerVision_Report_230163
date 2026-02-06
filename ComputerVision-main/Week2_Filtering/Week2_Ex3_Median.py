import cv2

class MedianProcessor:
    def __init__(self):
        pass

    # =============================================================================
    # STEP 1: BASIC IMAGE FILTERING (Week 2)
    # Topic: Median Blur (salt & pepper noise removal)
    # =============================================================================
    def apply_median_filter(self, img, ksize: int = 101):
        """Apply median blur to reduce impulse noise."""
        if img is None:
            return None
        # ksize must be odd and > 1
        if ksize % 2 == 0:
            ksize += 1
        return cv2.medianBlur(img, ksize)
