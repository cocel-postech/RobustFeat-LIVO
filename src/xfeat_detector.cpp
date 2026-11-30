#include "xfeat_detector.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <memory>
#include <iostream>
#include <chrono>
#include <limits>
#include <algorithm>
#include <Eigen/Dense>

namespace fast_livo2 {

XFeatDetector::XFeatDetector(
    const std::string& xfeat_extractor_path,
    const std::string& xfeat_matcher_path,
    const std::string& device,
    int border_remove,
    float confidence_thresh,
    int dist_thresh,
    float match_threshold,
    int input_width,
    int input_height)
    : xfeat_extractor_path_(xfeat_extractor_path)
    , xfeat_matcher_path_(xfeat_matcher_path)
    , device_(device)
    , border_remove_(border_remove)
    , confidence_thresh_(confidence_thresh)
    , dist_thresh_(dist_thresh)
    , match_threshold_(match_threshold)
    , IMG_W(input_width)
    , IMG_H(input_height)
{
    // Initialize XFeat
    std::optional<size_t> gpuIdx = (device_ == "cuda" || device_ == "gpu") ? std::optional<size_t>(0) : std::nullopt;
    
    // XFeat extractor input shape: [1, 3, H, W] for RGB images
    xfeatExtractorOsh_ = std::make_shared<Ort::OrtSessionHandler>(
        xfeat_extractor_path_, gpuIdx,
        std::vector<std::vector<int64_t>>{{1, IMG_CHANNEL, IMG_H, IMG_W}});
    
    xfeatMatcherOsh_ = std::make_shared<Ort::OrtSessionHandler>(
        xfeat_matcher_path_, gpuIdx);
    std::cout << "[XFeatDetector] XFeat matcher initialized from: " << xfeat_matcher_path_ << std::endl;
    
    std::cout << "[XFeatDetector] XFeat extractor initialized from: " << xfeat_extractor_path_ << std::endl;
}

void XFeatDetector::detectAndCompute(const cv::Mat& img,
                                    std::vector<cv::KeyPoint>& keypoints,
                                    cv::Mat& descriptors)
{
    if(img.empty())
    {
        throw std::runtime_error("[ERROR] ImageEmptyError");
    }

    h_ = img.rows;
    w_ = img.cols;

    std::vector<float> dst(IMG_CHANNEL * IMG_H * IMG_W);

    auto [pts_f, desc_mat] = processOneFrameXFeat(
        img, dst.data(),
        border_remove_, confidence_thresh_, true, dist_thresh_
    );

    normalizeDescriptors(&desc_mat);

    keypoints = std::move(pts_f);
    descriptors = std::move(desc_mat);
}

KeyPointAndDesc XFeatDetector::processOneFrameXFeat(const cv::Mat& inputImg, float* dst,
                                                    int borderRemove, float confidenceThresh, 
                                                    bool alignCorners, int distThresh)
{
    int origW = inputImg.cols, origH = inputImg.rows;
    cv::Mat scaledImg;
    cv::resize(inputImg, scaledImg, cv::Size(IMG_W, IMG_H), 0, 0, cv::INTER_CUBIC);
    
    // Convert BGR to RGB if needed (XFeat expects RGB)
    if (scaledImg.channels() == 3) {
        cv::cvtColor(scaledImg, scaledImg, cv::COLOR_BGR2RGB);
    }
    
    // Normalize to [0, 1] range
    scaledImg.convertTo(scaledImg, CV_32F, 1.0/255.0);
    
    // Copy to dst buffer as planar CHW
    if (scaledImg.channels() == 3) {
        std::vector<cv::Mat> planes(3);
        for (int c = 0; c < 3; c++) planes[c] = cv::Mat(IMG_H, IMG_W, CV_32F, dst + c * IMG_H * IMG_W);
        cv::split(scaledImg, planes);
    } else {
        cv::Mat gray32 = scaledImg.channels() == 1 ? scaledImg : scaledImg.reshape(1, IMG_H);
        for (int c = 0; c < IMG_CHANNEL; c++) std::memcpy(dst + c * IMG_H * IMG_W, gray32.data, IMG_H * IMG_W * sizeof(float));
    }

    std::cout << "< - * -------- XFeat Extractor Inference START -------- * ->" << std::endl;
    
    auto time_start = std::chrono::high_resolution_clock::now();
    auto inferenceOutput = (*xfeatExtractorOsh_)({dst});
    auto time_end = std::chrono::high_resolution_clock::now();
    auto diff = std::chrono::duration_cast<std::chrono::milliseconds>(time_end - time_start).count();
    std::cout << "[INFO] XFeat inference time: " << diff << " ms" << std::endl;

    // Process XFeat output
    // XFeat model outputs: [kpts, desc, score]
    std::vector<cv::KeyPoint> keyPoints;
    cv::Mat descriptors;
    
    if (inferenceOutput.size() >= 3) {
        // Extract keypoints from first output
        auto kptsTensor = inferenceOutput[0];
        auto kptsShape = kptsTensor.second;
        float* kptsData = kptsTensor.first;
        
        // Extract descriptors from second output  
        auto descTensor = inferenceOutput[1];
        auto descShape = descTensor.second;
        float* descData = descTensor.first;
        
        // Extract scores from third output
        auto scoreTensor = inferenceOutput[2];
        auto scoreShape = scoreTensor.second;
        float* scoreData = scoreTensor.first;
        
        // std::cout << "[DEBUG] XFeat output shapes - kpts: (" << kptsShape[0] << ", " << kptsShape[1] 
        //           << "), desc: (" << descShape[0] << ", " << descShape[1] 
        //           << "), score: (" << scoreShape[0] << ")" << std::endl;
        
        // Debug score distribution
        float minScore = scoreData[0], maxScore = scoreData[0];
        for (int i = 1; i < scoreShape[0]; i++) {
            minScore = std::min(minScore, scoreData[i]);
            maxScore = std::max(maxScore, scoreData[i]);
        }
        // std::cout << "[DEBUG] Score range: [" << minScore << ", " << maxScore << "], threshold: " << confidenceThresh << std::endl;
        
        int numKeypoints = kptsShape[0];
        int descDim = descShape[1];
        
        if (numKeypoints > 0 && descDim > 0) {
            // Create keypoints using cv::Mat for proper indexing
            cv::Mat kptsMat = cv::Mat(numKeypoints, 2, CV_32F, kptsData).clone();
            
            keyPoints.reserve(numKeypoints);
            for (int i = 0; i < numKeypoints; i++) {
                float x = kptsMat.at<float>(i, 0);
                float y = kptsMat.at<float>(i, 1);
                float score = scoreData[i];
                
                // Apply confidence threshold (더 낮게 설정하여 더 많은 feature 추출)
                if (score >= confidenceThresh && x >= 0 && x < IMG_W && y >= 0 && y < IMG_H) {  // 0.015 → 0.001로 낮춤
                    cv::KeyPoint kp(x, y, 1.0f, -1, score);
                    keyPoints.push_back(kp);
                }
            }
            
            // Create descriptors matrix only for valid keypoints
            if (keyPoints.size() > 0) {
                descriptors = cv::Mat(keyPoints.size(), descDim, CV_32F);
                int validIdx = 0;
                for (int i = 0; i < numKeypoints; i++) {
                    float score = scoreData[i];
                    float x = kptsMat.at<float>(i, 0), y = kptsMat.at<float>(i, 1);
                    if (score >= confidenceThresh && x >= 0 && x < IMG_W && y >= 0 && y < IMG_H) {
                        // Copy descriptor for this valid keypoint
                        for (int j = 0; j < descDim; j++) {
                            descriptors.at<float>(validIdx, j) = descData[i * descDim + j];
                        }
                        validIdx++;
                    }
                }
            } else {
                descriptors = cv::Mat();
            }
            // top_k: output is sorted by score
            if (top_k_ > 0 && (int)keyPoints.size() > top_k_) {
                keyPoints.resize(top_k_);
                descriptors = descriptors.rowRange(0, top_k_).clone();
            }
            
            std::cout << "[DEBUG] XFeat extracted " << keyPoints.size() << " keypoints and " 
                      << descriptors.rows << "x" << descriptors.cols << " descriptors" << std::endl;
        }
    } else {
        std::cout << "[WARNING] XFeat model output size < 3, got " << inferenceOutput.size() << std::endl;
    }

    // Rescale keypoints to the input resolution
    for (auto& keyPoint : keyPoints) {
        keyPoint.pt.x *= static_cast<float>(origW) / IMG_W;
        keyPoint.pt.y *= static_cast<float>(origH) / IMG_H;
    }

    return {keyPoints, descriptors};
}

void XFeatDetector::getMatch(const std::vector<cv::KeyPoint>& pts0,
    const cv::Mat& desc0,
    const std::vector<cv::KeyPoint>& pts1,
    const cv::Mat& desc1,
    std::vector<cv::DMatch>& matches)
{
    if (pts0.empty() || pts1.empty() || desc0.empty() || desc1.empty()) {
        matches.clear();
        return;
    }

    // Mutual nearest neighbour matching
    matches = matchWithMNN(pts0, desc0, pts1, desc1);
}


std::vector<cv::DMatch> XFeatDetector::matchWithMNN(const std::vector<cv::KeyPoint>& pts0,
                            const cv::Mat& desc0,
                            const std::vector<cv::KeyPoint>& pts1,
                            const cv::Mat& desc1)
{
    // Mutual nearest neighbour on cosine similarity
    std::vector<cv::DMatch> matches;
    if (pts0.empty() || pts1.empty() || desc0.empty() || desc1.empty()) return matches;
    if (desc0.cols != desc1.cols || desc0.type() != CV_32F || desc1.type() != CV_32F) {
        std::cout << "[ERROR] XFeat MNN: descriptor layout mismatch (" << desc0.rows << "x" << desc0.cols
                  << " vs " << desc1.rows << "x" << desc1.cols << ")" << std::endl;
        return matches;
    }
    const int n0 = desc0.rows, n1 = desc1.rows;
    if (n0 != (int)pts0.size() || n1 != (int)pts1.size()) {
        std::cout << "[ERROR] XFeat MNN: keypoint/descriptor count mismatch" << std::endl;
        return matches;
    }

    auto l2norm = [](const cv::Mat& d) {
        cv::Mat out = d.clone();
        for (int i = 0; i < out.rows; i++) {
            double n = cv::norm(out.row(i));
            if (n > 1e-12) out.row(i) /= n;
        }
        return out;
    };
    cv::Mat d0 = l2norm(desc0), d1 = l2norm(desc1);
    // n0 x n1 cosine similarities
    using RowMat = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    Eigen::Map<const RowMat> e0(d0.ptr<float>(), n0, d0.cols), e1(d1.ptr<float>(), n1, d1.cols);
    // Row blocks in parallel; first maximum wins
#ifdef MP_PROC_NUM
    const int T = std::max(1, std::min(MP_PROC_NUM, n0));
#else
    const int T = 1;
#endif
    std::vector<int> nn12(n0), nn21(n1, -1);
    std::vector<float> best12(n0), best21(n1, -std::numeric_limits<float>::max());
    std::vector<std::vector<float>> tb(T, std::vector<float>(n1, -std::numeric_limits<float>::max()));
    std::vector<std::vector<int>> tbi(T, std::vector<int>(n1, -1));
    #pragma omp parallel for num_threads(T) schedule(static, 1)
    for (int t = 0; t < T; t++) {
        const int a = (int)((long)n0 * t / T), b = (int)((long)n0 * (t + 1) / T);
        if (a >= b) continue;
        RowMat blk = e0.middleRows(a, b - a) * e1.transpose();
        float* cb = tb[t].data(); int* ci = tbi[t].data();
        for (int r = 0; r < b - a; r++) {
            const float* row = blk.data() + (size_t)r * n1;
            int bj = 0;
            for (int j = 1; j < n1; j++) if (row[j] > row[bj]) bj = j;
            nn12[a + r] = bj; best12[a + r] = row[bj];
            for (int j = 0; j < n1; j++) if (row[j] > cb[j]) { cb[j] = row[j]; ci[j] = a + r; }
        }
    }
    for (int t = 0; t < T; t++)
        for (int j = 0; j < n1; j++)
            if (tb[t][j] > best21[j]) { best21[j] = tb[t][j]; nn21[j] = tbi[t][j]; }
    for (int i = 0; i < n0; i++) {
        int j = nn12[i];
        if (nn21[j] != i) continue;                 // not mutual
        float cs = best12[i];
        if (cs < min_cossim_) continue;
        if (cs <= -1.5f) continue;                  // only out-of-window candidates
        matches.emplace_back(i, j, 1.0f - cs);
    }
    return matches;
}

void XFeatDetector::normalizeDescriptors(cv::Mat* descriptors)
{
    if (descriptors->empty()) return;
    
    // 각 descriptor (64차원)에 대해 L2 정규화
    // 원본 XFeat의 F.normalize(feats, dim=-1)와 동일
    for (int i = 0; i < descriptors->rows; i++) {
        float* row = descriptors->ptr<float>(i);
        float sum_sq = 0.0f;
        
        // L2 norm 계산 (64차원에 대해)
        for (int j = 0; j < descriptors->cols; j++) {
            sum_sq += row[j] * row[j];
        }
        
        float norm = std::sqrt(sum_sq);
        if (norm > 1e-12) {
            // 정규화
            for (int j = 0; j < descriptors->cols; j++) {
                row[j] /= norm;
            }
        }
    }
}


} // namespace fast_livo2

