#ifndef DIRECT_METHOD_ADAPTER_H
#define DIRECT_METHOD_ADAPTER_H

#include "feature_detector.h"

namespace fast_livo2 {

/**
 * @brief Adapter for the original direct photometric method
 * 
 * This adapter allows the original direct method to work within
 * the new modular feature detector framework. It doesn't actually
 * detect features but provides compatibility.
 */
class DirectMethodAdapter : public AbstractFeatureDetector {
public:
    DirectMethodAdapter() = default;
    
    // Implement abstract interface
    void detectAndCompute(const cv::Mat& img, 
                         std::vector<cv::KeyPoint>& keypoints,
                         cv::Mat& descriptors) override {
        // Direct method doesn't use traditional keypoints/descriptors
        // This is just a placeholder for compatibility
        keypoints.clear();
        descriptors = cv::Mat();
    }
    
    cv::Ptr<cv::DescriptorMatcher> createMatcher() override {
        // Direct method doesn't use descriptor matching
        return cv::Ptr<cv::DescriptorMatcher>();
    }

    void getMatch(const std::vector<cv::KeyPoint>& pts0, const cv::Mat& desc0, 
        const std::vector<cv::KeyPoint>& pts1, const cv::Mat& desc1, std::vector<cv::DMatch>& matches){
            throw std::runtime_error("DirectMethodAdapter::getMatch function not used");
    }

    void matchImages(const cv::Mat& queryImg,
        const std::vector<cv::Mat>& refImgs,
        std::vector<cv::KeyPoint>& allQueryKpts,
        std::vector<cv::KeyPoint>& allRefKpts,
        std::vector<cv::DMatch>& allMatches)
    {
        throw std::runtime_error("DirectMethodAdapter::matchImages function not used");
    }

    
    std::string getFeatureType() const override { return "DIRECT"; }
    
    int getDescriptorSize() const override { return 0; } // No descriptors
    
    int getDescriptorType() const override { return CV_32F; } // Placeholder
    
    bool isBinaryDescriptor() const override { return false; }
    
    double getMatchingThreshold() const override { return 0.0; } // Not used
    
    void setParameter(const std::string& param, double value) override {
        // Direct method parameters are handled elsewhere
    }
};

} // namespace fast_livo2

#endif // DIRECT_METHOD_ADAPTER_H 