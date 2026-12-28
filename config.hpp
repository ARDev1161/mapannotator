#pragma once
#include <string>
#include <vector>

    /** Configuration for the Canny edge detector. */
    struct CannyConfig {
        double lowThreshold = 100; ///< lower hysteresis threshold
        double highThreshold = 150; ///< upper hysteresis threshold
        int apertureSize = 3; ///< Sobel aperture size
        bool L2gradient = false; ///< use more accurate L2 norm
    };

    /** Configuration for the probabilistic Hough transform. */
    struct HoughConfig {
        double rho = 1;                  ///< distance resolution of the accumulator
        double theta = 0.01745;          ///< angle resolution in radians (e.g. CV_PI/180)
        int threshold = 50;              ///< accumulator threshold
        double minLineLength = 50;       ///< minimum line length
        double maxLineGap = 10;          ///< maximum allowed gap between points
    };

    /** Parameters for computing the angle histogram. */
    struct HistogramConfig {
        int resolution = 90;      ///< number of histogram bins
        int windowHalfSize = 2;   ///< half window size for moving average
    };

    /**
     * Configuration for the alignment pipeline. Preprocessing (binarisation,
     * cropping, etc.) is expected to be done outside of this class.
     */
    struct AlignmentConfig {
        bool enable = true;          ///< enable alignment stage
        CannyConfig cannyConfig;     ///< parameters for Canny
        HoughConfig houghConfig;     ///< parameters for Hough transform
        HistogramConfig histogramConfig; ///< histogram parameters
    };

    /** Configuration for the denoising stage (generate_denoised_alone). */
    struct DenoiseConfig {
        double binaryForCropThreshold = 0.2; ///< threshold for cropping mask
        double binaryThreshold = 0.2;        ///< threshold for noise removal
        double compOutMinAreaM2 = 1.0;       ///< obstacle area threshold (m^2); structural geometry may be retained
        double compInMinAreaM2 = 1.0;        ///< minimal size of inner components (m^2)
        double rankBinaryThreshold = 0.9;    ///< final binarisation threshold
    };

    /** Configuration for dilation. */
    struct DilateConfig {
        int kernelSize = 3; ///< kernel size for dilation
        int iterations = 1; ///< number of iterations
    };

    /** Combined configuration for the full segmentation pipeline. */
    struct SegmenterConfig {
        AlignmentConfig alignmentConfig;   ///< alignment parameters
        DenoiseConfig denoiseConfig;       ///< denoising parameters
        DilateConfig dilateConfig;         ///< dilation parameters
    };
