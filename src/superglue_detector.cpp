#include "superglue_detector.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <memory>
#include <iostream>

namespace fast_livo2 {

SuperGlueDetector::SuperGlueDetector(
    const std::string& superpoint_path,
    const std::string& superglue_path,
    const std::string& device,
    bool end2end,
    int border_remove,
    float confidence_thresh,
    int dist_thresh,
    float match_threshold)
    : superpoint_path_(superpoint_path)
    , superglue_path_(superglue_path)
    , device_(device)
    , isEndtoEnd_(end2end)
    , border_remove_(border_remove)
    , confidence_thresh_(confidence_thresh)
    , dist_thresh_(dist_thresh)
    , match_threshold_(match_threshold)
{
    std::cout << "[SuperGlueDetector] SuperPoint model path: " << superpoint_path_ << std::endl;

    // Initialize SuperPoint
    std::optional<size_t> gpuIdx = (device_ == "cuda" || device_ == "gpu") ? std::optional<size_t>(0) : std::nullopt;
    
    superPointOsh_ = std::make_shared<Ort::SuperPoint>(
            superpoint_path_, gpuIdx,
            std::vector<std::vector<int64_t>>{{1, Ort::SuperPoint::IMG_CHANNEL,
                                            Ort::SuperPoint::IMG_H, Ort::SuperPoint::IMG_W}});

    std::cout << "[SuperGlueDetector] SuperPoint model initialized." << std::endl;
    // Initialize SuperGlue
    static const int DUMMY_NUM_KEYPOINTS = 256;
    superGlueOsh_ = std::make_shared<Ort::OrtSessionHandler>(
            superglue_path_, gpuIdx,
            std::vector<std::vector<int64_t>>{
                {4},
                {1, DUMMY_NUM_KEYPOINTS},
                {1, DUMMY_NUM_KEYPOINTS, 2},
                {1, 256, DUMMY_NUM_KEYPOINTS},
                {4},
                {1, DUMMY_NUM_KEYPOINTS},
                {1, DUMMY_NUM_KEYPOINTS, 2},
                {1, 256, DUMMY_NUM_KEYPOINTS},
            });

    std::cout << "[SuperGlueDetector] SuperGlue model initialized." << std::endl;


}

void SuperGlueDetector::detectAndCompute(const cv::Mat& img,
                                         std::vector<cv::KeyPoint>& keypoints,
                                         cv::Mat& descriptors)
{
    if(img.empty())
    {
        throw std::runtime_error("[ERROR] ImageEmptyError");
    }

    h_ = img.rows;
    w_ = img.cols;

    std::vector<float> dst(Ort::SuperPoint::IMG_CHANNEL * Ort::SuperPoint::IMG_H * Ort::SuperPoint::IMG_W);

    auto [pts_f, desc_mat] = processOneFrameSuperPoint(
        *superPointOsh_, img, dst.data(),
        border_remove_, confidence_thresh_, true, dist_thresh_
    );

    normalizeDescriptors(&desc_mat);

    keypoints = std::move(pts_f);
    descriptors = std::move(desc_mat);
}

KeyPointAndDesc SuperGlueDetector::processOneFrameSuperPoint(const Ort::SuperPoint& superPointOsh, const cv::Mat& inputImg, float* dst,
                                          int borderRemove, float confidenceThresh, bool alignCorners, int distThresh)
{

    int origW = inputImg.cols, origH = inputImg.rows;
    cv::Mat scaledImg;
    cv::resize(inputImg, scaledImg, cv::Size(Ort::SuperPoint::IMG_W, Ort::SuperPoint::IMG_H), 0, 0, cv::INTER_CUBIC);
    superPointOsh.preprocess(dst, scaledImg.data, Ort::SuperPoint::IMG_W, Ort::SuperPoint::IMG_H,
                             Ort::SuperPoint::IMG_CHANNEL);

    std::cout << "< - * -------- Superpoint Extractor Inference START -------- * ->" << std::endl;
    // std::cout << "[INFO] Image Size : " << scaledImg.size() << " Channels : " << scaledImg.channels() << std::endl;

    auto time_start = std::chrono::high_resolution_clock::now();
    auto inferenceOutput = superPointOsh({dst});
    auto time_end = std::chrono::high_resolution_clock::now();
    auto diff = std::chrono::duration_cast<std::chrono::milliseconds>(time_end - time_start).count();
    std::cout << "[INFO] SuperPoint inference time: " << diff << " ms" << std::endl;

    std::vector<cv::KeyPoint> keyPoints = superPointOsh.getKeyPoints(inferenceOutput, borderRemove, confidenceThresh);

    std::vector<int> descriptorShape(inferenceOutput[1].second.begin(), inferenceOutput[1].second.end());
    cv::Mat coarseDescriptorMat(descriptorShape.size(), descriptorShape.data(), CV_32F,
                                inferenceOutput[1].first);  // 1 x 256 x H/8 x W/8

    std::vector<int> keepIndices =
        superPointOsh.nmsFast(keyPoints, Ort::SuperPoint::IMG_H, Ort::SuperPoint::IMG_W, distThresh);

    std::vector<cv::KeyPoint> keepKeyPoints;
    keepKeyPoints.reserve(keepIndices.size());
    std::transform(keepIndices.begin(), keepIndices.end(), std::back_inserter(keepKeyPoints),
                   [&keyPoints](int idx) { return keyPoints[idx]; });
    keyPoints = std::move(keepKeyPoints);

    cv::Mat descriptors = superPointOsh.getDescriptors(coarseDescriptorMat, keyPoints, Ort::SuperPoint::IMG_H,
                                                       Ort::SuperPoint::IMG_W, alignCorners);

    for (auto& keyPoint : keyPoints) {
        keyPoint.pt.x *= static_cast<float>(origW) / Ort::SuperPoint::IMG_W;
        keyPoint.pt.y *= static_cast<float>(origH) / Ort::SuperPoint::IMG_H;
    }

    return {keyPoints, descriptors};
}

void SuperGlueDetector::getMatch(
    const std::vector<cv::KeyPoint>& pts0,   // current frame keypoints
    const cv::Mat& desc0,                    // current frame descriptors
    const std::vector<cv::KeyPoint>& pts1,   // map keypoints
    const cv::Mat& desc1,                    // map descriptors
    std::vector<cv::DMatch>& matches)
{

    if (pts0.size() < 5 || pts1.size() < 5) {
        matches.clear();
        return;
    }

    // Keypoint to Point2f
    std::vector<cv::Point2f> pts0_2f, pts1_2f;
    pts0_2f.reserve(pts0.size());
    pts1_2f.reserve(pts1.size());
    for (const auto& kp : pts0) pts0_2f.push_back(kp.pt);
    for (const auto& kp : pts1) pts1_2f.push_back(kp.pt);

    std::array<const std::vector<cv::Point2f>*,2> pts_set{&pts0_2f, &pts1_2f};
    std::array<const std::vector<cv::KeyPoint>*,2> kpts_set{&pts0, &pts1};
    std::array<const cv::Mat*,2> desc_set{&desc0,  &desc1};


    int numKeypoints0 = pts0_2f.size();
    int numKeypoints1 = pts1_2f.size();

    // Fit input shape 
    std::vector<std::vector<int64_t>> inputShapes = {
        {4}, {1, numKeypoints0}, {1, numKeypoints0, 2}, {1, 256, numKeypoints0},
        {4}, {1, numKeypoints1}, {1, numKeypoints1, 2}, {1, 256, numKeypoints1},
    };
    superGlueOsh_->updateInputShapes(inputShapes);

    std::vector<std::vector<float>> imageShapes(2);
    std::vector<std::vector<float>> scores(2);
    std::vector<std::vector<float>> keypoints(2);
    std::vector<std::vector<float>> descriptors(2);

    cv::Mat buffer;
    for (int i = 0; i < 2; ++i) {
        imageShapes[i] = {1, 1, static_cast<float>(h_), static_cast<float>(w_)};

        scores[i].clear();
        scores[i].reserve(pts_set[i]->size());
        for (const auto& p : *kpts_set[i]) {
            scores[i].push_back(p.response);
        }

        keypoints[i].clear();
        keypoints[i].reserve(pts_set[i]->size()*2);
        for (auto &p : *pts_set[i]) {
            keypoints[i].push_back(p.x);
            keypoints[i].push_back(p.y);
        }

        transposeNDWrapper(*desc_set[i], {1, 0}, buffer);
        descriptors[i].clear();
        descriptors[i].reserve(buffer.total());
        std::copy(buffer.begin<float>(), buffer.end<float>(),
                std::back_inserter(descriptors[i]));
        buffer.release();
    }

    // Inference SuperGlue
    std::cout << "< - * -------- SuperGlue Inference START -------- * ->" << std::endl;
    auto time_start = std::chrono::high_resolution_clock::now();

    auto outputs = (*superGlueOsh_)({
        imageShapes[0].data(), scores[0].data(), keypoints[0].data(), descriptors[0].data(),
        imageShapes[1].data(), scores[1].data(), keypoints[1].data(), descriptors[1].data()
    });


    auto time_end = std::chrono::high_resolution_clock::now();

    auto diff = std::chrono::duration_cast<std::chrono::milliseconds>(time_end - time_start).count();
    std::cout << "[INFO] SuperGlue inference time: " << diff << " ms" << std::endl;

    int64_t* rawMatches0 = reinterpret_cast<int64_t*>(outputs[0].first);
    float*   rawScores0  = reinterpret_cast<float*>(outputs[2].first);
    int N0 = static_cast<int>(outputs[0].second[1]);

    matches.clear();
    for (int i = 0; i < N0; ++i) {
        int matchedIdx = static_cast<int>(rawMatches0[i]);
        float score    = rawScores0[i];
        if (matchedIdx >= 0 && score > match_threshold_) {
            cv::DMatch dm;
            dm.queryIdx = i;
            dm.trainIdx = matchedIdx;
            dm.distance = 1.0f - score;
            matches.push_back(dm);
        }
    }

    if (!matches.empty()) {
        float sum = 0;
        for (auto& m : matches) sum += (1.0f - m.distance);
        std::cout << "[INFO] avg matching score: "
                  << (sum / matches.size()) << std::endl;
    }
    std::cout << "[INFO] matches Size : " << matches.size() << std::endl;


}

void SuperGlueDetector::normalizeDescriptors(cv::Mat* descriptors)
{
    // Early return if descriptors is empty (avoid reduce error with empty matrix)
    if (descriptors->empty() || descriptors->rows == 0) {
        std::cerr << "[WARNING] normalizeDescriptors: descriptors is empty, skipping normalization" << std::endl;
        return;
    }
    
    cv::Mat rsquaredSumMat;
    cv::reduce(descriptors->mul(*descriptors), rsquaredSumMat, 1, cv::REDUCE_SUM);
    cv::sqrt(rsquaredSumMat, rsquaredSumMat);
    for (int i = 0; i < descriptors->rows; ++i) {
        float rsquaredSum = std::max<float>(rsquaredSumMat.ptr<float>()[i], 1e-12);
        descriptors->row(i) /= rsquaredSum;
    }
}



} // namespace fast_livo2