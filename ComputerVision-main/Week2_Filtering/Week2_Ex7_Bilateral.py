import cv2

class BilateralProcessor:
    def __init__(self):
        pass

    # =============================================================================
    # STEP 1: EDGE-PRESERVING SMOOTHING (Week 2)
    # Topic: Bilateral Filter
    # =============================================================================
    def apply_bilateral(self, img, d: int = 9, sigma_color: float = 75, sigma_space: float = 75):
        """Apply bilateral filter (edge-preserving smoothing)."""
        if img is None:
            return None
        return cv2.bilateralFilter(img, d, sigma_color, sigma_space)
