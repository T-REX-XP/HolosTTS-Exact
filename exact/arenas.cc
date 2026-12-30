// Give each independent ORT GPU session its own growth-limited allocator.
// Only use during construction, single-threaded in a fresh laboratory process.
#include "onnxruntime_c_api.h"
#include <string>
static const OrtApi* api=nullptr;
extern "C" OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions*,const OrtApiBase* base){
    api=base->GetApi(ORT_API_VERSION);
    return nullptr;
}
extern "C" const char* unregister_pool(){
    if(!api)return "ORT C API unavailable";
    static std::string msg;
    OrtMemoryInfo* info=nullptr;
    OrtEnv* env=nullptr;
    auto err=api->CreateEnv(ORT_LOGGING_LEVEL_ERROR,"lab",&env);
    if(!err)err=api->CreateMemoryInfo("Cuda",OrtArenaAllocator,0,OrtMemTypeDefault,&info);
    if(!err)err=api->UnregisterAllocator(env,info);
    if(info)api->ReleaseMemoryInfo(info);
    if(env)api->ReleaseEnv(env);
    if(!err)return nullptr;
    msg=api->GetErrorMessage(err);
    api->ReleaseStatus(err);
    return msg.c_str();
}
