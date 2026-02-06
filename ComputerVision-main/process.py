import time
import cv2
import numpy as np
import os
from Week1_Capturering.Week1_captureSaveImg import CaptureSaveImgProcessor
from Week2_Filtering.Week2_Ex1_Grayscale import GrayscaleProcessor
from Week2_Filtering.Week2_Ex2_Gaussian import GaussianProcessor
from Week2_Filtering.Week2_Ex3_Median import MedianProcessor
from Week2_Filtering.Week2_Ex4_SobelX import SobelXProcessor
from Week2_Filtering.Week2_Ex5_Laplacian import LaplacianProcessor
from Week2_Filtering.Week2_Ex6_Sharpen import SharpenProcessor
from Week2_Filtering.Week2_Ex7_Bilateral import BilateralProcessor
from Week2_Filtering.Week2_Ex8_Threshold import ThresholdProcessor
from Week2_Filtering.Week2_Ex9_Erosion import ErosionProcessor
from Week2_Filtering.Week2_Ex10_Dilation import DilationProcessor



class ImageProcessor:
    """
    Class for processing images from camera feed
    Implements computer vision techniques from ProjectProgress.txt
    """
    
    def __init__(self):
        """Initialize image processor with calibration parameters"""
        self.camera_matrix = None  # Camera calibration matrix
        self.dist_coeffs = None    # Distortion coefficients
        self.homography_matrix = None  # Homography transformation matrix
        self.previous_frame = None  # For motion detection
        self.tracked_objects = []   # For object tracking
        pass
    
    
    # =============================================================================
    # STEP 10: SYSTEM INTEGRATION (Week 14)
    # Topic: All Course Concepts
    # =============================================================================
    
    def process_frame(self, bgr_img):


        if bgr_img is None:
            raise ValueError("Input frame is None")
        
        start_time = time.perf_counter()
        results = {}
        

        
        ###################### WRITE YOUR PROCESS PIPELINE HERE #########################
        saveImg = CaptureSaveImgProcessor()

        # Step 1: Capture and Save Image (original frame)
        saveImg.capture_and_save_image(bgr_img, "test_capture.bmp")

        ######################## IMAGE FILTERING ########################################
        # Change FILTER_MODE to run a different required filter for the assignment.
        # Options: grayscale, gaussian, median, sobelx, laplacian, sharpen, bilateral,
        #          threshold, erosion, dilation
        FILTER_MODE = "dilation"

        if FILTER_MODE == "grayscale":
            processed_img = GrayscaleProcessor().convert_to_grayscale(bgr_img)

        elif FILTER_MODE == "gaussian":
            processed_img = GaussianProcessor().apply_gaussian_filter(bgr_img, kernel_size=(7, 7), sigma=0)

        elif FILTER_MODE == "median":
            processed_img = MedianProcessor().apply_median_filter(bgr_img, ksize=5)

        elif FILTER_MODE == "sobelx":
            processed_img = SobelXProcessor().apply_sobel_x(bgr_img, ksize=3)

        elif FILTER_MODE == "laplacian":
            processed_img = LaplacianProcessor().apply_laplacian(bgr_img)

        elif FILTER_MODE == "sharpen":
            processed_img = SharpenProcessor().apply_sharpen(bgr_img)

        elif FILTER_MODE == "bilateral":
            processed_img = BilateralProcessor().apply_bilateral(bgr_img, d=9, sigma_color=75, sigma_space=75)

        elif FILTER_MODE == "threshold":
            processed_img = ThresholdProcessor().apply_binary_threshold(bgr_img, thresh=128, max_val=255)

        elif FILTER_MODE == "erosion":
            processed_img = ErosionProcessor().apply_erosion(bgr_img, kernel_size=(5, 5), iterations=1)

        elif FILTER_MODE == "dilation":
            processed_img = DilationProcessor().apply_dilation(bgr_img, kernel_size=(5, 5), iterations=1)

        else:
            # Fallback: no processing
            processed_img = bgr_img

        # Save Processed Image
        saveImg.capture_and_save_image(processed_img, "processed_capture.bmp")
        #################################################################################

        process_time_ms = (time.perf_counter() - start_time) * 1000
        return processed_img, results, process_time_ms
    
    def visualize_results(self, bgr_img, results):
        """
        Visualize all processing results on image
        
        Args:
            bgr_img: Original image
            results: Dictionary of results from process_frame
            
        Returns:
            Annotated image
        """

        pass
