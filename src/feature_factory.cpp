#include "feature_factory.h"
#include "direct_method_adapter.h"
#include "orb_detector.h"
#include "lightglue_detector.h"
#include "superglue_detector.h"
#include "xfeat_detector.h"
#include <stdexcept>
#include <algorithm>

// model paths relative to the package root
static std::string resolvePath(const std::string &p) { return (!p.empty() && p[0] != '/') ? std::string(ROOT_DIR) + p : p; }

namespace fast_livo2 {

std::unique_ptr<AbstractFeatureDetector> 
FeatureFactory::createDetector(FeatureType type, const ros::NodeHandle& nh) {
    switch (type) {
        case FeatureType::ORB:
            return createORBDetector(nh);
        
        case FeatureType::DIRECT:
            return std::make_unique<DirectMethodAdapter>();

        case FeatureType::LIGHTGLUE:
            return createLightGlueDetector(nh);

        case FeatureType::SUPERGLUE:
            return createSuperGlueDetector(nh);

        case FeatureType::XFEAT:
            return createXFeatDetector(nh);

        default:
            throw std::runtime_error("Unknown feature type requested");
    }
}

FeatureType FeatureFactory::stringToFeatureType(const std::string& type_str) {
    std::string upper_str = type_str;
    std::transform(upper_str.begin(), upper_str.end(), upper_str.begin(), ::toupper);
    
    if (upper_str == "ORB") {
        return FeatureType::ORB;
    } else if (upper_str == "DIRECT") {
        return FeatureType::DIRECT;
    } else if (upper_str == "LIGHTGLUE") {
        return FeatureType::LIGHTGLUE;
    } else if (upper_str == "SUPERGLUE") {
        return FeatureType::SUPERGLUE;
    } else if (upper_str == "XFEAT") {
        return FeatureType::XFEAT;
    } else {
        throw std::runtime_error("Unknown feature type: " + type_str);
    }
}

std::string FeatureFactory::featureTypeToString(FeatureType type) {
    switch (type) {
        case FeatureType::ORB:
            return "ORB";
        case FeatureType::DIRECT:
            return "DIRECT";
        case FeatureType::LIGHTGLUE:
            return "LIGHTGLUE";
        case FeatureType::SUPERGLUE:
            return "SUPERGLUE";
        case FeatureType::XFEAT:
            return "XFEAT";
        default:
            return "UNKNOWN";
    }
}

bool FeatureFactory::isFeatureTypeAvailable(FeatureType type) {
    switch (type) {
        case FeatureType::ORB:
        case FeatureType::DIRECT:
            return true;  // Always available in OpenCV
        
        case FeatureType::LIGHTGLUE:
        case FeatureType::SUPERGLUE:
        case FeatureType::XFEAT:
            // TODO: Add checks for these custom detectors
            return false;

        default:
            return false;
    }
}

std::vector<std::string> FeatureFactory::getAvailableFeatureTypes() {
    std::vector<std::string> available;
    
    for (auto type : {FeatureType::ORB, FeatureType::DIRECT,
                      FeatureType::LIGHTGLUE, FeatureType::SUPERGLUE,
                      FeatureType::XFEAT}) {
        if (isFeatureTypeAvailable(type)) {
            available.push_back(featureTypeToString(type));
        }
    }
    
    return available;
}

std::unique_ptr<AbstractFeatureDetector> 
FeatureFactory::createORBDetector(const ros::NodeHandle& nh) {
    // Read ORB parameters from ROS
    int nfeatures = nh.param<int>("orb/nfeatures", 1000);
    float scale_factor = nh.param<float>("orb/scale_factor", 1.2f);
    int nlevels = nh.param<int>("orb/nlevels", 8);
    int edge_threshold = nh.param<int>("orb/edge_threshold", 31);
    int first_level = nh.param<int>("orb/first_level", 0);
    int WTA_K = nh.param<int>("orb/WTA_K", 2);
    int score_type = nh.param<int>("orb/score_type", cv::ORB::HARRIS_SCORE);
    int patch_size = nh.param<int>("orb/patch_size", 31);
    int fast_threshold = nh.param<int>("orb/fast_threshold", 20);
    bool end2end = nh.param<bool>("lightglue/end2end", false);

    return std::make_unique<ORBDetector>(
        nfeatures, scale_factor, nlevels, edge_threshold,
        first_level, WTA_K, static_cast<cv::ORB::ScoreType>(score_type),
        patch_size, fast_threshold, end2end
    );
}

std::unique_ptr<AbstractFeatureDetector>
FeatureFactory::createLightGlueDetector(const ros::NodeHandle& nh) {
    std::string extractor_path = resolvePath(nh.param<std::string>("lightglue/extractor_path", "/root/onnx_runtime_cpp/superpoint.onnx"));
    std::string lightglue_path = resolvePath(nh.param<std::string>("lightglue/lightglue_path", "/root/onnx_runtime_cpp/superpoint_lightglue.trt.onnx"));
    std::string extractor_type = nh.param<std::string>("lightglue/extractor_type", "superpoint");
    std::string device = nh.param<std::string>("lightglue/device", "cpu");
    bool end2end = nh.param<bool>("lightglue/end2end", false);
    int image_size = nh.param<int>("lightglue/image_size", 512);
    int border_remove = nh.param<int>("lightglue/border_remove", 4);
    float confidence_thresh = nh.param<float>("lightglue/confidence_thresh", 0.015f);
    int dist_thresh = nh.param<int>("lightglue/dist_thresh", 2);
    float match_threshold = nh.param<float>("lightglue/match_threshold", 0.1f);

    return std::make_unique<LightGlueDetector>(
        extractor_path,
        lightglue_path,
        extractor_type,
        device,
        end2end,
        image_size,
        border_remove,
        confidence_thresh,
        dist_thresh,
        match_threshold
    );
}

std::unique_ptr<AbstractFeatureDetector>
FeatureFactory::createSuperGlueDetector(const ros::NodeHandle& nh) {
    std::string superpoint_path = resolvePath(nh.param<std::string>("superglue/superpoint_path", "/root/onnx_runtime_cpp/super_point.onnx"));
    std::string superglue_path = resolvePath(nh.param<std::string>("superglue/superglue_path", "/root/onnx_runtime_cpp/super_glue.onnx"));
    std::string device = nh.param<std::string>("superglue/device", "cpu");
    bool end2end = nh.param<bool>("superglue/end2end", false);
    int border_remove = nh.param<int>("superglue/border_remove", 4);
    float confidence_thresh = nh.param<float>("superglue/confidence_thresh", 0.015f);
    int dist_thresh = nh.param<int>("superglue/dist_thresh", 2);
    float match_threshold = nh.param<float>("superglue/match_threshold", 0.1f);

    return std::make_unique<SuperGlueDetector>(
        superpoint_path,
        superglue_path,
        device,
        end2end,
        border_remove,
        confidence_thresh,
        dist_thresh,
        match_threshold
    );
}

std::unique_ptr<AbstractFeatureDetector>
FeatureFactory::createXFeatDetector(const ros::NodeHandle& nh) {
    std::string xfeat_extractor_path = resolvePath(nh.param<std::string>("xfeat/extractor_path", "/root/onnx_runtime_cpp/xfeat.onnx"));
    std::string xfeat_matcher_path = resolvePath(nh.param<std::string>("xfeat/matcher_path", "/root/onnx_runtime_cpp/xfeat_matcher.onnx"));
    std::string device = nh.param<std::string>("xfeat/device", "cpu");
    int border_remove = nh.param<int>("xfeat/border_remove", 4);
    float confidence_thresh = nh.param<float>("xfeat/confidence_thresh", 0.015f);
    int dist_thresh = nh.param<int>("xfeat/dist_thresh", 2);
    float match_threshold = nh.param<float>("xfeat/match_threshold", 0.1f);

    auto det = std::make_unique<XFeatDetector>(
        xfeat_extractor_path,
        xfeat_matcher_path,
        device,
        border_remove,
        confidence_thresh,
        dist_thresh,
        match_threshold,
        nh.param<int>("xfeat/input_width", 640),
        nh.param<int>("xfeat/input_height", 480)
    );
    det->setMinCossim(nh.param<float>("xfeat/min_cossim", 0.82f));
    det->setTopK(nh.param<int>("xfeat/top_k", 0));
    return det;
}

} // namespace fast_livo2 