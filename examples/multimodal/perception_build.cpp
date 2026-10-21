/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "builder/perceptionBuilder.h"
#include "common/logger.h"

#include <cstdlib>
#include <fstream>
#include <getopt.h>
#include <iostream>
#include <string>

using namespace trt_edgellm;

enum PerceptionBuildOptionId : int
{
    HELP = 711,
    ONNX_DIR = 712,
    ENGINE_DIR = 713,
    DEBUG = 714
};

struct PerceptionBuildArgs
{
    std::string onnxDir;
    std::string engineDir;
    bool help{false};
    bool debug{false};
};

static void printUsage(char const* programName)
{
    std::cerr << "Usage: " << programName << " [--help] <--onnxDir str> <--engineDir str> [--debug]" << std::endl;
    std::cerr << "Options:" << std::endl;
    std::cerr << "  --help        Display this help message" << std::endl;
    std::cerr << "  --onnxDir     Directory containing the perception config.json and the "
                 "view_transform/ and heads/ ONNX sub-directories. Required."
              << std::endl;
    std::cerr << "  --engineDir   Output directory. Engines will be saved to "
                 "<engineDir>/view_transform.engine and <engineDir>/heads.engine"
              << std::endl;
    std::cerr << "  --debug       Enable verbose logging" << std::endl;
}

static bool parsePerceptionBuildArgs(PerceptionBuildArgs& args, int argc, char* argv[])
{
    static struct option options[] = {{"help", no_argument, 0, PerceptionBuildOptionId::HELP},
        {"onnxDir", required_argument, 0, PerceptionBuildOptionId::ONNX_DIR},
        {"engineDir", required_argument, 0, PerceptionBuildOptionId::ENGINE_DIR},
        {"debug", no_argument, 0, PerceptionBuildOptionId::DEBUG}, {0, 0, 0, 0}};

    int opt;
    while ((opt = getopt_long(argc, argv, "", options, nullptr)) != -1)
    {
        switch (opt)
        {
        case PerceptionBuildOptionId::HELP: args.help = true; return true;
        case PerceptionBuildOptionId::ONNX_DIR:
            if (optarg)
                args.onnxDir = optarg;
            else
            {
                LOG_ERROR("--onnxDir requires an argument.");
                return false;
            }
            break;
        case PerceptionBuildOptionId::ENGINE_DIR:
            if (optarg)
                args.engineDir = optarg;
            else
            {
                LOG_ERROR("--engineDir requires an argument.");
                return false;
            }
            break;
        case PerceptionBuildOptionId::DEBUG: args.debug = true; break;
        default: LOG_ERROR("Invalid argument"); return false;
        }
    }
    return true;
}

int main(int argc, char** argv)
{
    PerceptionBuildArgs args;
    if ((argc < 2) || (!parsePerceptionBuildArgs(args, argc, argv)))
    {
        LOG_ERROR("Unable to parse builder args.");
        printUsage(argv[0]);
        return EXIT_FAILURE;
    }
    if (args.help)
    {
        printUsage(argv[0]);
        return EXIT_SUCCESS;
    }

    if (args.debug)
    {
        gLogger.setLevel(nvinfer1::ILogger::Severity::kVERBOSE);
    }
    else
    {
        gLogger.setLevel(nvinfer1::ILogger::Severity::kINFO);
    }

    std::string configPath = args.onnxDir + "/config.json";
    std::ifstream configFile(configPath);
    if (!configFile.good())
    {
        LOG_ERROR("config.json not found in onnx directory: %s", args.onnxDir.c_str());
        return EXIT_FAILURE;
    }
    configFile.close();

    builder::PerceptionBuilder perceptionBuilder(args.onnxDir, args.engineDir);
    if (!perceptionBuilder.build())
    {
        LOG_ERROR("Failed to build the Qwen-Drive perception engines.");
        return EXIT_FAILURE;
    }

    LOG_INFO("Perception engines built successfully.");
    return EXIT_SUCCESS;
}
