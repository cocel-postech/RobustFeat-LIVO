#include "lightglue_detector.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <memory>
#include <iostream>

namespace fast_livo2 {

LightGlueDetector::LightGlueDetector(
    const std::string& extractor_path,
    const std::string& lightglue_path,
    const std::string& extractor_type,
    const std::string& device,
    bool end2end,
    int image_size,
    int border_remove,
    float confidence_thresh,
    int dist_thresh,
    float match_threshold)
    : extractor_path_(extractor_path)
    , lightglue_path_(lightglue_path)
    , extractor_type_(extractor_type)
    , device_(device)
    , isEndtoEnd(end2end)
    , border_remove_(border_remove)
    , confidence_thresh_(confidence_thresh)
    , dist_thresh_(dist_thresh)
    , match_threshold_(match_threshold)

{
    // Initialize SuperPoint
    std::optional<size_t> gpuIdx = (device_ == "cuda" || device_ == "gpu") ? std::optional<size_t>(0) : std::nullopt;
    superPointOsh_ = std::make_shared<Ort::SuperPoint>(
        extractor_path_, gpuIdx,
        std::vector<std::vector<int64_t>>{{1, Ort::SuperPoint::IMG_CHANNEL,
                                        Ort::SuperPoint::IMG_H, Ort::SuperPoint::IMG_W}});


     // Initialize LightGlue 
    static const int DUMMY_NUM_KEYPOINTS = 256;
    lightGlueOsh_ = std::make_shared<Ort::OrtSessionHandler>(
            lightglue_path_, gpuIdx,
            std::vector<std::vector<int64_t>>{
                {1, DUMMY_NUM_KEYPOINTS, 2},
                {1, DUMMY_NUM_KEYPOINTS, 2},
                {1, DUMMY_NUM_KEYPOINTS, 256},
                {1, DUMMY_NUM_KEYPOINTS, 256},
                // {1, 256, DUMMY_NUM_KEYPOINTS},
                // {1, 256, DUMMY_NUM_KEYPOINTS},

            });

}

void LightGlueDetector::detectAndCompute(const cv::Mat& img,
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

KeyPointAndDesc LightGlueDetector::processOneFrameSuperPoint(const Ort::SuperPoint& superPointOsh, const cv::Mat& inputImg, float* dst,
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



void LightGlueDetector::getMatch(
                const std::vector<cv::KeyPoint>& pts0,   // current frame keypoints
                const cv::Mat& desc0,                    // current frame descriptors
                const std::vector<cv::KeyPoint>& pts1,   // map keypoints
                const cv::Mat& desc1,       // map descriptors
                std::vector<cv::DMatch>& matches){


    // Keypoint to Point2f
    std::vector<cv::Point2f> kpts0, kpts1;
    kpts0.reserve(pts0.size());
    kpts1.reserve(pts1.size());
    for (const auto& kp : pts0) kpts0.push_back(kp.pt);
    for (const auto& kp : pts1) kpts1.push_back(kp.pt);

    float *kpts0_data = new float[kpts0.size() * 2];
    float *kpts1_data = new float[kpts1.size() * 2];

    for (size_t i = 0; i < kpts0.size(); ++i)
    {
        kpts0_data[i * 2] = kpts0[i].x / static_cast<float>(w_);
        kpts0_data[i * 2 + 1] = kpts0[i].y / static_cast<float>(h_);
    }
    for (size_t i = 0; i < kpts1.size(); ++i)
    {
        kpts1_data[i * 2] = kpts1[i].x / static_cast<float>(w_);
        kpts1_data[i * 2 + 1] = kpts1[i].y / static_cast<float>(h_);
    }

    float* desc0_f = const_cast<float*>(desc0.ptr<float>());
    float* desc1_f = const_cast<float*>(desc1.ptr<float>());

    // Fit input shape 
    int numKeypoints0 = kpts0.size();
    int numKeypoints1 = kpts1.size();

    std::vector<std::vector<int64_t>> inputShapes = {
        {1, numKeypoints0, 2}, {1, numKeypoints1, 2}, 
        {1, numKeypoints0, 256}, {1, numKeypoints1, 256},
        // {1, 256, numKeypoints0}, {1, 256, numKeypoints1},

    };
    lightGlueOsh_->updateInputShapes(inputShapes);

    // Inference SuperGlue
    std::cout << "< - * -------- LightGlue Inference START -------- * ->" << std::endl;
    auto time_start = std::chrono::high_resolution_clock::now();
    std::vector<Ort::OrtSessionHandler::DataOutputType> lightGlueOrtOutput =
    (*lightGlueOsh_)({kpts0_data, kpts1_data, desc0_f, desc1_f});
    auto time_end = std::chrono::high_resolution_clock::now();
    auto diff = std::chrono::duration_cast<std::chrono::milliseconds>(time_end - time_start).count();
    std::cout << "[INFO] LightGlue inference time: " << diff << " ms" << std::endl;
    // lightGlueOrtOutput[0] is match indices, lightGlueOrtOutput[1] is match scores

    std::vector<cv::DMatch> matche_result;
    try
    {
        // load date from tensor
        std::vector<int64_t> matches_Shape = lightGlueOrtOutput[0].second;
        std::cout << "[DEBUG] Matches shape: (" << matches_Shape[0] << ", " << matches_Shape[1] << ")" << std::endl;
        int64_t* matches = reinterpret_cast<int64_t*>(lightGlueOrtOutput[0].first);
        float* matchScores = reinterpret_cast<float*>(lightGlueOrtOutput[1].first);

        // Process kpts0 and kpts1
        std::vector<cv::Point2f> kpts0_f, kpts1_f;
        kpts0_f.reserve(kpts0.size());
        kpts1_f.reserve(kpts1.size());
        for (int i = 0; i < kpts0.size(); i++)
        {
            kpts0_f.emplace_back(cv::Point2f(
                (kpts0[i].x + 0.5) / scales[0] - 0.5, (kpts0[i].y + 0.5) / scales[0] - 0.5));
        }
        for (int i = 0; i < kpts1.size(); i++)
        {
            kpts1_f.emplace_back(cv::Point2f(
                (kpts1[i].x + 0.5) / scales[1] - 0.5, (kpts1[i].y + 0.5) / scales[1] - 0.5));
        }

        // get the good match
        std::vector<cv::Point2f> m_kpts0, m_kpts1;
        m_kpts0.reserve(matches_Shape[0]);
        m_kpts1.reserve(matches_Shape[0]);
        for (int i = 0; i < matches_Shape[0]; i++)
        {
            if (matchScores[i] > match_threshold_)
            {
                int qi = static_cast<int>(matches[i*2 + 0]);    // queryIdx
                int ti = static_cast<int>(matches[i*2 + 1]);    // trainIdx
                float dist = 1.0f - matchScores[i];   


                m_kpts0.emplace_back(kpts0_f[qi]);
                m_kpts1.emplace_back(kpts1_f[ti]);

                matche_result.emplace_back(qi, ti, dist);
            }
        }
        std::cout << "[INFO] matches Size : " << m_kpts1.size() << std::endl;
        

    }
    catch (const std::exception &ex)
    {
        std::cerr << "[ERROR] LightGlue::PostProcess failed : " << ex.what() << std::endl;
    }
    matches.clear();
    matches = std::move(matche_result);

    

}

void LightGlueDetector::normalizeDescriptors(cv::Mat* descriptors)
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