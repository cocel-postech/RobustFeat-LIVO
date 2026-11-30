#pragma once

#include "feature_detector.h"
#include <opencv2/opencv.hpp>

#include "onnx/Utility.hpp"
#include "onnx/SuperPoint.hpp"
#include "onnx/ort_utility/ort_utility.hpp"

namespace fast_livo2 {

using KeyPointAndDesc = std::pair<std::vector<cv::KeyPoint>, cv::Mat>;

class SuperGlueDetector : public AbstractFeatureDetector {
public:
    SuperGlueDetector(const std::string& superpoint_path,
                      const std::string& superglue_path,
                      const std::string& device,
                      bool end2end,
                      int border_remove = 4,
                      float confidence_thresh = 0.015f,
                      int dist_thresh = 2,
                      float match_threshold = 0.7f);

    ~SuperGlueDetector() override = default;

    void detectAndCompute(const cv::Mat& img,
                          std::vector<cv::KeyPoint>& keypoints,
                          cv::Mat& descriptors) override;

    cv::Ptr<cv::DescriptorMatcher> createMatcher() {
        throw std::runtime_error("[ERROR] SuperGlueDetector::createMatcher: SuperGlue does not support matcher extraction. Please use getMatch() instead.");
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
        throw std::runtime_error("[ERROR] SuperGlueDetector::matchImages() not implemented for this detector.");
    }



    KeyPointAndDesc processOneFrameSuperPoint(const Ort::SuperPoint& superPointOsh, const cv::Mat& inputImg, float* dst,
                                            int borderRemove , float confidenceThresh,
                                            bool alignCorners, int distThresh);

    void normalizeDescriptors(cv::Mat* descriptors);


    std::string getFeatureType() const override { return "SUPERGLUE"; }
    int getDescriptorSize() const { return 256; }
    int getDescriptorType() const { return CV_32F; }
    bool isBinaryDescriptor() const { return false; }
    double getMatchingThreshold() const { return 0.7; }

    bool isEndToEnd() const override { return isEndtoEnd_; }

private:
    std::string superpoint_path_;
    std::string superglue_path_;
    std::string device_;
    bool isEndtoEnd_ = false;

    int border_remove_ = 4;
    float confidence_thresh_ = 0.015f; // 0.015f to 0.02f is a good range for SuperGlue
    int dist_thresh_ = 2;
    float match_threshold_;

    int h_;
    int w_;

    std::shared_ptr<Ort::SuperPoint> superPointOsh_;
    std::shared_ptr<Ort::OrtSessionHandler> superGlueOsh_; 

};

}