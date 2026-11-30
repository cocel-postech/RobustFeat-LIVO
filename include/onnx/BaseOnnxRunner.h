/**
 * @file main.cpp
 * @author letterso
 * @brief modified form OroChippw/LightGlue-OnnxRunner
 * @version 0.5
 * @date 2023-11-20
 *
 * @copyright Copyright (c) 2023
 *
 */

#pragma once

#ifndef BASEONNXRUNNER_H
#define BASEONNXRUNNER_H

#include <iostream>
#include <algorithm>
#include <chrono>
#include <string.h>
#include <stdlib.h>
#include <thread>
#include <memory>
#include <onnxruntime_cxx_api.h>

#include "onnx/Configuration.h"

class BaseFeatureMatchOnnxRunner
{
public:
    virtual int InitOrtEnv(Configuration cfg)
    {
        return EXIT_SUCCESS;
    }

    virtual float GetMatchThresh()
    {
        return 0.0f;
    }

    virtual void SetMatchThresh(float thresh) {}

    virtual double GetTimer(std::string name = "matcher")
    {
        return 0.0f;
    }

    virtual std::pair<std::vector<cv::Point2f>, std::vector<cv::Point2f>> InferenceImage(Configuration cfg,
                                                                                         const cv::Mat &srcImage, const cv::Mat &destImage)
    {
        return std::pair<std::vector<cv::Point2f>, std::vector<cv::Point2f>>();
    };

    virtual std::pair<std::vector<cv::Point2f>, std::vector<cv::Point2f>> GetKeypointsResult()
    {
        return std::pair<std::vector<cv::Point2f>, std::vector<cv::Point2f>>();
    };


    // virtual cv::Mat Extractor_PreProcess(Configuration, const cv::Mat&, float&) = 0;
    // virtual std::vector<Ort::Value> Extractor_Inference(Configuration, const cv::Mat&) = 0;
    // virtual std::pair<std::vector<cv::Point2f>, float*> Extractor_PostProcess(Configuration, std::vector<Ort::Value>) = 0;


    // virtual std::vector<cv::Point2f> Matcher_PreProcess(std::vector<cv::Point2f> kpts, int h, int w) = 0;
    // virtual int Matcher_Inference(Configuration cfg, std::vector<cv::Point2f> kpts0, std::vector<cv::Point2f> kpts1, float *desc0, float *desc1) = 0;
    // virtual std::pair<std::vector<cv::Point2f>, std::vector<cv::Point2f>> Matcher_PostProcess(Configuration cfg, std::vector<cv::Point2f> kpts0, std::vector<cv::Point2f> kpts1) = 0;


};

#endif // BASEONNXRUNNER_H