// Copyright (c) 2024-2026 Qualcomm Technologies, Inc. and/or its subsidiaries.
// SPDX-License-Identifier: BSD-3-Clause

#include <jni.h>

#include <string>

#include "android_utils.h"
#include "geniex.h"
#include "jniutils.h"

using namespace jniutils;
using namespace geniex_android_sdk;

static std::string string_field(JNIEnv* env, jobject obj, jclass cls, const char* name) {
    jfieldID fid = env->GetFieldID(cls, name, "Ljava/lang/String;");
    if (!fid) {
        env->ExceptionClear();
        return {};
    }
    auto        jstr = (jstring)env->GetObjectField(obj, fid);
    std::string s    = jstr ? jstring2str(env, jstr) : std::string();
    if (jstr) env->DeleteLocalRef(jstr);
    return s;
}

static void free_asr_result(geniex_AsrResult& r) {
    if (r.unit_texts) {
        for (int32_t i = 0; i < r.unit_count; ++i) geniex_free(r.unit_texts[i]);
        geniex_free(r.unit_texts);
    }
    geniex_free(r.transcript);
    geniex_free(r.timestamps);
    geniex_free(r.confidence_scores);
}

extern "C" JNIEXPORT jlong JNICALL Java_com_geniex_sdk_jni_Asr_create(JNIEnv* env, jobject, jobject inputObj) {
    if (!inputObj) {
        throw_runtime_exception(env, "ASR create failed: input is null");
        return 0;
    }
    jclass cls = env->GetObjectClass(inputObj);

    const std::string model_path = string_field(env, inputObj, cls, "model_path");
    const std::string runtime_id = string_field(env, inputObj, cls, "runtime_id");
    const std::string compute    = string_field(env, inputObj, cls, "compute_unit");

    geniex_AsrCreateInput input{};
    input.model_path = model_path.c_str();
    input.plugin_id  = runtime_id.empty() ? nullptr : runtime_id.c_str();

    jfieldID fid = env->GetFieldID(cls, "config", "Lcom/geniex/sdk/bean/ModelConfig;");
    if (fid) {
        jobject configObj = env->GetObjectField(inputObj, fid);
        input.config      = extract_model_config(env, configObj);
        if (configObj) env->DeleteLocalRef(configObj);
    }
    env->DeleteLocalRef(cls);

    ResolvedDevice dev        = resolve_device(input.plugin_id, nullptr, compute, input.config.n_gpu_layers);
    input.device_id           = dev.device_id.empty() ? nullptr : dev.device_id.c_str();
    input.config.n_gpu_layers = dev.ngl;

    geniex_ASR* handle = nullptr;
    int32_t     ret    = geniex_asr_create(&input, &handle);
    if (ret != GENIEX_SUCCESS || !handle) {
        LOGe("[JNI] ASR create() failed, error code: %d", ret);
        throw_runtime_exception(
            env, "ASR create() failed: %s", geniex_get_error_message(static_cast<geniex_ErrorCode>(ret)));
        return 0;
    }
    return reinterpret_cast<jlong>(handle);
}

extern "C" JNIEXPORT jint JNICALL Java_com_geniex_sdk_jni_Asr_destroy(JNIEnv*, jobject, jlong handle) {
    return handle ? geniex_asr_destroy(reinterpret_cast<geniex_ASR*>(handle)) : 0;
}

extern "C" JNIEXPORT jobject JNICALL Java_com_geniex_sdk_jni_Asr_transcribe(
    JNIEnv* env, jobject, jlong handle, jobject inputObj) {
    if (!handle || !inputObj) {
        throw_runtime_exception(env, "ASR transcribe failed: invalid handle or input");
        return nullptr;
    }
    jclass            cls        = env->GetObjectClass(inputObj);
    const std::string audio_path = string_field(env, inputObj, cls, "audioPath");
    const std::string language   = string_field(env, inputObj, cls, "language");
    const std::string timestamps = string_field(env, inputObj, cls, "timestamps");
    geniex_AsrConfig  config{};
    config.timestamps = timestamps.empty() ? nullptr : timestamps.c_str();
    config.beam_size  = env->GetIntField(inputObj, env->GetFieldID(cls, "beamSize", "I"));
    env->DeleteLocalRef(cls);

    geniex_AsrTranscribeInput input{};
    input.audio_path = audio_path.c_str();
    input.language   = language.empty() ? nullptr : language.c_str();
    input.config     = &config;

    geniex_AsrTranscribeOutput output{};
    int32_t                    ret = geniex_asr_transcribe(reinterpret_cast<geniex_ASR*>(handle), &input, &output);
    if (ret != GENIEX_SUCCESS) {
        free_asr_result(output.result);
        throw_runtime_exception(
            env, "ASR transcribe failed: %s", geniex_get_error_message(static_cast<geniex_ErrorCode>(ret)));
        return nullptr;
    }

    const geniex_AsrResult& r        = output.result;
    jclass                  unitCls  = env->FindClass("com/geniex/sdk/bean/AsrUnit");
    jmethodID               unitCtor = env->GetMethodID(unitCls, "<init>", "(Ljava/lang/String;FFF)V");
    const int32_t           n        = r.unit_texts ? r.unit_count : 0;
    jobjectArray            units    = env->NewObjectArray(n, unitCls, nullptr);
    for (int32_t i = 0; i < n; ++i) {
        jstring text = env->NewStringUTF(r.unit_texts[i] ? r.unit_texts[i] : "");
        jobject unit = env->NewObject(unitCls,
            unitCtor,
            text,
            (jfloat)r.timestamps[2 * i],
            (jfloat)r.timestamps[2 * i + 1],
            (jfloat)r.confidence_scores[i]);
        env->SetObjectArrayElement(units, i, unit);
        env->DeleteLocalRef(unit);
        env->DeleteLocalRef(text);
    }

    jstring   transcript = env->NewStringUTF(r.transcript ? r.transcript : "");
    jobject   profile    = extract_profiling_data(env, output.profile_data);
    jclass    resultCls  = env->FindClass("com/geniex/sdk/bean/AsrTranscribeResult");
    jmethodID ctor       = env->GetMethodID(
        resultCls, "<init>", "(Ljava/lang/String;[Lcom/geniex/sdk/bean/AsrUnit;Lcom/geniex/sdk/bean/ProfilingData;)V");
    jobject result = env->NewObject(resultCls, ctor, transcript, units, profile);
    free_asr_result(output.result);
    return result;
}

extern "C" JNIEXPORT jobjectArray JNICALL Java_com_geniex_sdk_jni_Asr_listSupportedLanguages(
    JNIEnv* env, jobject, jlong handle) {
    geniex_AsrListSupportedLanguagesOutput output{};
    int32_t ret = geniex_asr_list_supported_languages(reinterpret_cast<geniex_ASR*>(handle), nullptr, &output);
    if (ret != GENIEX_SUCCESS) {
        throw_runtime_exception(
            env, "ASR listSupportedLanguages failed: %s", geniex_get_error_message(static_cast<geniex_ErrorCode>(ret)));
        return nullptr;
    }
    jobjectArray arr = env->NewObjectArray(output.language_count, env->FindClass("java/lang/String"), nullptr);
    for (int32_t i = 0; i < output.language_count; ++i) {
        jstring s = env->NewStringUTF(output.language_codes[i]);
        env->SetObjectArrayElement(arr, i, s);
        env->DeleteLocalRef(s);
    }
    geniex_free(output.language_codes);
    return arr;
}
