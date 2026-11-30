#pragma once

#include "feature_detector.h"
#include <opencv2/opencv.hpp>
#include <memory>

#include "onnx/ort_utility/ort_utility.hpp"

namespace fast_livo2 {

using KeyPointAndDesc = std::pair<std::vector<cv::KeyPoint>, cv::Mat>;

class XFeatDetector : public AbstractFeatureDetector {
public:
    static constexpr int64_t IMG_CHANNEL = 3;

    XFeatDetector(const std::string& xfeat_extractor_path,
                  const std::string& xfeat_matcher_path,
                  const std::string& device,
                  int border_remove,
                  float confidence_thresh,
                  int dist_thresh,
                  float match_threshold,
                  int input_width = 640,
                  int input_height = 480);
    ~XFeatDetector() override = default;

    void detectAndCompute(const cv::Mat& img,
                         std::vector<cv::KeyPoint>& keypoints,
                         cv::Mat& descriptors) override;

    cv::Ptr<cv::DescriptorMatcher> createMatcher() override {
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
        std::vector<cv::DMatch>& allMatches) override
    {
        throw std::runtime_error("[ERROR] XFeatDetector::matchImages() not implemented for this detector.");
    }

    KeyPointAndDesc processOneFrameXFeat(const cv::Mat& inputImg, float* dst,
                                        int borderRemove, float confidenceThresh,
                                        bool alignCorners, int distThresh);

    void normalizeDescriptors(cv::Mat* descriptors);
    
    // Matching methods
    std::vector<cv::DMatch> matchWithMNN(const std::vector<cv::KeyPoint>& pts0,
                                         const cv::Mat& desc0,
                                         const std::vector<cv::KeyPoint>& pts1,
                                         const cv::Mat& desc1);

    std::string getFeatureType() const override { return "XFEAT"; }
    int getDescriptorSize() const { return 256; }
    int getDescriptorType() const { return CV_32F; }
    bool isBinaryDescriptor() const { return false; }
    double getMatchingThreshold() const { return match_threshold_; }
    // min cosine similarity for a mutual match
    void setMinCossim(float v) { min_cossim_ = v; }
    // keep the top_k keypoints (<= 0: all)
    void setTopK(int k) { top_k_ = k; }
    
    // XFeat는 end-to-end가 아닌 extractor + matcher 방식
    bool isEndToEnd() const override { return false; }

private:
    std::string xfeat_extractor_path_;
    std::string xfeat_matcher_path_;
    std::string device_;
    int border_remove_;
    float confidence_thresh_;
    int dist_thresh_;
    float match_threshold_;
    float mnn_ratio_test_;
    float mnn_distance_threshold_;
    float min_cossim_ = 0.82f;
    int top_k_ = 0;
    // network input size
    int64_t IMG_W = 640;
    int64_t IMG_H = 480;

    int h_;
    int w_;

    std::shared_ptr<Ort::OrtSessionHandler> xfeatExtractorOsh_;
    std::shared_ptr<Ort::OrtSessionHandler> xfeatMatcherOsh_;
};

} // namespace fast_livo2
