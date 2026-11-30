#pragma once

#include "feature_detector.h"
#include <opencv2/opencv.hpp>


#include "onnx/SuperPoint.hpp"
#include "onnx/Utility.hpp"

#include "onnx/Configuration.h"
#include "onnx/BaseOnnxRunner.h"

namespace fast_livo2 {

using KeyPointAndDesc = std::pair<std::vector<cv::KeyPoint>, cv::Mat>;


class LightGlueDetector : public AbstractFeatureDetector {
public:
    LightGlueDetector(const std::string& extractor_path,
                     const std::string& lightglue_path,
                     const std::string& extractor_type,
                     const std::string& device,
                     bool end2end,
                     int image_size,
                     int border_remove,
                     float confidence_thresh,
                     int dist_thresh,
                     float match_threshold);
    ~LightGlueDetector() override = default;

    void detectAndCompute(const cv::Mat& img,
                          std::vector<cv::KeyPoint>& keypoints,
                          cv::Mat& descriptors) override;

    cv::Ptr<cv::DescriptorMatcher> createMatcher() {
        return nullptr; // NOT USED
    }

    void getMatch(const std::vector<cv::KeyPoint>& pts0,
                                                        const cv::Mat& desc0,
                                                        const std::vector<cv::KeyPoint>& pts1,
                                                        const cv::Mat& desc1,
                                                        std::vector<cv::DMatch>& matches) override;

    virtual void matchImages(
        const cv::Mat& queryImg,
        const std::vector<cv::Mat>& refImgs,
        std::vector<cv::KeyPoint>& allQueryKpts,
        std::vector<cv::KeyPoint>& allRefKpts,
        std::vector<cv::DMatch>& allMatches)
    {
        throw std::runtime_error("[ERROR] LightGlueDetector::matchImages() not implemented for this detector.");
    }
    

    KeyPointAndDesc processOneFrameSuperPoint(const Ort::SuperPoint& superPointOsh, const cv::Mat& inputImg, float* dst,
                                        int borderRemove , float confidenceThresh,
                                        bool alignCorners, int distThresh);


    void normalizeDescriptors(cv::Mat* descriptors);


    std::string getFeatureType() const override { return "LIGHTGLUE"; }
    int getDescriptorSize() const { return 256; }
    int getDescriptorType() const { return CV_32F; }
    bool isBinaryDescriptor() const { return false; }
    double getMatchingThreshold() const { return 0.7; }

    bool isEndToEnd() const override { return isEndtoEnd; }


private:
    std::string extractor_path_;
    std::string lightglue_path_;
    std::string extractor_type_;
    std::string device_;
    bool isEndtoEnd = false;

    int image_size_;
    int border_remove_ = 4;
    float confidence_thresh_;
    int dist_thresh_ = 2;
    float match_threshold_;

    std::vector<float> scales = {1.0f, 1.0f};
    int h_;
    int w_;

    Configuration cfg_; 
    std::shared_ptr<Ort::SuperPoint> superPointOsh_;
    std::shared_ptr<Ort::OrtSessionHandler> lightGlueOsh_; 

};

}