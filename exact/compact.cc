#include <climits>
#include <map>
#include <memory>
#include <atomic>
// Single-session experimental indirection to the built-in ORT GPU Conv implementation.
// No raw GPU access. The original tensors, dimensions, strides and weights are passed to ORT.
#include "onnxruntime_c_api.h"
#include <array>
#include <mutex>
#include <new>
#include <cstdint>
#include <cstdio>

// Retain only a finalized cuDNN backend plan per shape. Linux, RTX 3090.
#include <cuda.h>
#define __CUDA_RUNTIME_API_H__
using cudaStream_t=CUstream;
using cudaGraph_t=CUgraph;
using cudaGraphExec_t=CUgraphExec;
using cudaEvent_t=CUevent;
#include <cudnn_ops.h>
#include <stdexcept>
#include <string>
#include <vector>
#include <initializer_list>
using Desc=cudnnBackendDescriptor_t;
static void ck(cudnnStatus_t status,int line){
    if(status!=CUDNN_STATUS_SUCCESS)throw std::runtime_error(std::to_string(line)+" "+cudnnGetErrorString(status));
}
#define CK(x) ck((x),__LINE__)
struct Item{
    Desc d=nullptr;
    Item(const Item&)=delete;
    explicit Item(cudnnBackendDescriptorType_t t){CK(cudnnBackendCreateDescriptor(t,&d));}
    ~Item(){if(d)cudnnBackendDestroyDescriptor(d);}
    void set(cudnnBackendAttributeName_t attr,cudnnBackendAttributeType_t kind,int64_t n,const void* data){CK(cudnnBackendSetAttribute(d,attr,kind,n,data));}
    void ints(cudnnBackendAttributeName_t attr,std::initializer_list<int64_t> v){set(attr,CUDNN_TYPE_INT64,v.size(),v.begin());}
    void link(cudnnBackendAttributeName_t attr,Item& v){set(attr,CUDNN_TYPE_BACKEND_DESCRIPTOR,1,&v.d);}
    void done(){CK(cudnnBackendFinalize(d));}
    void tensor(int64_t uid,int64_t n,int64_t c,int64_t h){
        auto dtype=CUDNN_DATA_FLOAT;
        set(CUDNN_ATTR_TENSOR_DATA_TYPE,CUDNN_TYPE_DATA_TYPE,1,&dtype);
        ints(CUDNN_ATTR_TENSOR_DIMENSIONS,{n,c,h,1});
        ints(CUDNN_ATTR_TENSOR_STRIDES,{c*h,h,1,1});
        ints(CUDNN_ATTR_TENSOR_UNIQUE_ID,{uid});
        ints(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT,{16});
        done();
    }
};
struct RawPlan{
    Item plan{CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR};
    int64_t bytes=0;
    RawPlan(cudnnHandle_t handle,int64_t n,int64_t c,int64_t co,int64_t ci,int64_t k){
        Item x(CUDNN_BACKEND_TENSOR_DESCRIPTOR),w(CUDNN_BACKEND_TENSOR_DESCRIPTOR),y(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
        x.tensor(1,1,c,n);
        w.tensor(2,co,ci,k);
        y.tensor(3,1,co,n);
        Item conv(CUDNN_BACKEND_CONVOLUTION_DESCRIPTOR);
        auto dtype=CUDNN_DATA_FLOAT;
        auto mode=CUDNN_CROSS_CORRELATION;
        conv.set(CUDNN_ATTR_CONVOLUTION_COMP_TYPE,CUDNN_TYPE_DATA_TYPE,1,&dtype);
        conv.set(CUDNN_ATTR_CONVOLUTION_CONV_MODE,CUDNN_TYPE_CONVOLUTION_MODE,1,&mode);
        conv.ints(CUDNN_ATTR_CONVOLUTION_SPATIAL_DIMS,{2});
        conv.ints(CUDNN_ATTR_CONVOLUTION_PRE_PADDINGS,{k/2,0});
        conv.ints(CUDNN_ATTR_CONVOLUTION_POST_PADDINGS,{k/2,0});
        conv.ints(CUDNN_ATTR_CONVOLUTION_DILATIONS,{1,1});
        conv.ints(CUDNN_ATTR_CONVOLUTION_FILTER_STRIDES,{1,1});
        conv.done();
        Item op(CUDNN_BACKEND_OPERATION_CONVOLUTION_FORWARD_DESCRIPTOR);
        op.link(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_X,x);
        op.link(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_W,w);
        op.link(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_Y,y);
        op.link(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_CONV_DESC,conv);
        float one=1,zero=0;
        op.set(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_ALPHA,CUDNN_TYPE_FLOAT,1,&one);
        op.set(CUDNN_ATTR_OPERATION_CONVOLUTION_FORWARD_BETA,CUDNN_TYPE_FLOAT,1,&zero);
        op.done();
        Item graph(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
        graph.set(CUDNN_ATTR_OPERATIONGRAPH_HANDLE,CUDNN_TYPE_HANDLE,1,&handle);
        graph.link(CUDNN_ATTR_OPERATIONGRAPH_OPS,op);
        graph.done();
        Item heur(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
        auto a=CUDNN_HEUR_MODE_A;
        heur.link(CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH,graph);
        heur.set(CUDNN_ATTR_ENGINEHEUR_MODE,CUDNN_TYPE_HEUR_MODE,1,&a);
        heur.done();
        int64_t got=0;
        Item cfg(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
        CK(cudnnBackendGetAttribute(heur.d,CUDNN_ATTR_ENGINEHEUR_RESULTS,CUDNN_TYPE_BACKEND_DESCRIPTOR,1,&got,&cfg.d));
        if(got<1)throw std::runtime_error("No cuDNN algorithm");
        plan.link(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,cfg);
        plan.set(CUDNN_ATTR_EXECUTION_PLAN_HANDLE,CUDNN_TYPE_HANDLE,1,&handle);
        plan.done();
        CK(cudnnBackendGetAttribute(plan.d,CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,CUDNN_TYPE_INT64,1,&got,&bytes));
        if(got!=1 || bytes<0 || bytes>(1LL<<28))throw std::runtime_error("Invalid workspace");
    }
};
namespace {
const OrtApi* api=nullptr;
std::mutex lock;
struct Op:OrtCustomOp {
    const char* label;
    int nargs;
    Op(const char* name,int n);
};
OrtStatus* fail(const char* msg){return api->CreateStatus(ORT_FAIL,msg);}
#define TRY(expr) do{if(auto e_=(expr))return e_;}while(0)
struct Handle{
    cudnnHandle_t h=nullptr;
    cudnnTensorDescriptor_t bias=nullptr,output=nullptr;
    ~Handle(){
        if(output)cudnnDestroyTensorDescriptor(output);
        if(bias)cudnnDestroyTensorDescriptor(bias);
        if(h)cudnnDestroy(h);
    }
    void setup(cudaStream_t stream){
        if(!h)CK(cudnnCreate(&h));
        if(!bias)CK(cudnnCreateTensorDescriptor(&bias));
        if(!output)CK(cudnnCreateTensorDescriptor(&output));
        CK(cudnnSetStream(h,stream));
    }
};
struct Bank{
    int count=0;
    int64_t limit=0,group=0,pad=0;
    std::mutex run;
    Handle handle;
    std::map<int64_t,std::unique_ptr<RawPlan>> plans;
    OrtStatus* init(const OrtKernelInfo* raw,int n){
        count=n;
        TRY(api->KernelInfoGetAttribute_int64(raw,"max_length",&limit));
        TRY(api->KernelInfoGetAttribute_int64(raw,"groups",&group));
        TRY(api->KernelInfoGetAttribute_int64(raw,"pad",&pad));
        return nullptr;
    }
    OrtStatus* call(OrtKernelContext* ctx)try{
        std::lock_guard<std::mutex> guard(run);
        const OrtValue* in[3]={};
        void* ptr[4]={};
        for(int i=0;i<count;i++){
            TRY(api->KernelContext_GetInput(ctx,i,&in[i]));
            TRY(api->GetTensorMutableData(const_cast<OrtValue*>(in[i]),&ptr[i==2?3:i]));
        }
        int64_t d[2][3]={};
        for(int j=0;j<2;j++){
            OrtTensorTypeAndShapeInfo* t=nullptr;
            TRY(api->GetTensorTypeAndShape(in[j],&t));
            auto rc=api->GetDimensions(t,d[j],3);
            api->ReleaseTensorTypeAndShapeInfo(t);
            if(rc)return rc;
        }
        auto n=d[0][2],c=d[0][1],co=d[1][0],ci=d[1][1],k=d[1][2];
        if(d[0][0]!=1 || n<1 || n>INT_MAX || ci*group!=c || k!=pad*2+1 || co<1)return fail("Unsupported geometry");
        int64_t shape[3]={1,co,n};
        OrtValue* out=nullptr;
        TRY(api->KernelContext_GetOutput(ctx,0,shape,3,&out));
        TRY(api->GetTensorMutableData(out,&ptr[2]));
        void* stream=nullptr;
        TRY(api->KernelContext_GetGPUComputeStream(ctx,&stream));
        handle.setup(static_cast<cudaStream_t>(stream));
        auto& cache=plans[n<=limit?n:0];
        if(!cache || n>limit)cache=std::make_unique<RawPlan>(handle.h,n,c,co,ci,k);
        void* ws=nullptr;
        const OrtMemoryInfo* info=nullptr;
        TRY(api->GetTensorMemoryInfo(in[0],&info));
        OrtAllocator* mem=nullptr;
        Item pack(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
        pack.ints(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS,{1,2,3});
        pack.set(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS,CUDNN_TYPE_VOID_PTR,3,ptr);
        if(cache->bytes){
            TRY(api->KernelContext_GetAllocator(ctx,info,&mem));
            if(auto err=api->AllocatorAlloc(mem,cache->bytes,&ws)){
                api->ReleaseAllocator(mem);return err;
            }
        }
        struct Release{
            OrtAllocator* mem;void* ws;
            ~Release(){if(mem){if(auto s=api->AllocatorFree(mem,ws))api->ReleaseStatus(s);api->ReleaseAllocator(mem);}}
        } guard_ws{mem,ws};
        pack.set(CUDNN_ATTR_VARIANT_PACK_WORKSPACE,CUDNN_TYPE_VOID_PTR,1,&ws);
        pack.done();
        CK(cudnnBackendExecute(handle.h,cache->plan.d,pack.d));
        if(count==3){
            float one=1;
            CK(cudnnSetTensor4dDescriptor(handle.bias,CUDNN_TENSOR_NCHW,CUDNN_DATA_FLOAT,1,co,1,1));
            CK(cudnnSetTensor4dDescriptor(handle.output,CUDNN_TENSOR_NCHW,CUDNN_DATA_FLOAT,1,co,n,1));
            CK(cudnnAddTensor(handle.h,&one,handle.bias,ptr[3],&one,handle.output,ptr[2]));
        }
        return nullptr;
    }catch(const std::exception& e){return fail(e.what());}
};
// Groups exist only while the kernels of one model session are alive.
struct Kernel{
    std::shared_ptr<Bank> bank;
    OrtStatus* init(const OrtKernelInfo* raw,int n) {
        int64_t family;
        TRY(api->KernelInfoGetAttribute_int64(raw,"family",&family));
        static std::map<int64_t,std::weak_ptr<Bank>> banks;
        std::lock_guard<std::mutex> guard(lock);
        for(auto it=banks.begin();it!=banks.end();){
            if(it->second.expired())it=banks.erase(it);else ++it;
        }
        bank=banks[family].lock();
        if(bank)return nullptr;
        bank=std::make_shared<Bank>();
        TRY(bank->init(raw,n));
        banks[family]=bank;
        return nullptr;
    }
    OrtStatus* call(OrtKernelContext* ctx){return bank->call(ctx);}
};
Op::Op(const char* name,int n):OrtCustomOp{},label(name),nargs(n){
    version=ORT_API_VERSION;
    GetName=[](const OrtCustomOp* s){return static_cast<const Op*>(s)->label;};
    GetExecutionProviderType=[](const OrtCustomOp*){return "CUDAExecutionProvider";};
    GetInputType=[](const OrtCustomOp*,size_t){return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;};
    GetOutputType=GetInputType;
    GetInputTypeCount=[](const OrtCustomOp* s)->size_t{return static_cast<const Op*>(s)->nargs;};
    GetOutputTypeCount=[](const OrtCustomOp*)->size_t{return 1;};
    GetInputCharacteristic=[](const OrtCustomOp*,size_t){return INPUT_OUTPUT_REQUIRED;};
    GetOutputCharacteristic=GetInputCharacteristic;
    GetInputMemoryType=[](const OrtCustomOp*,size_t){return OrtMemTypeDefault;};
    GetVariadicInputMinArity=[](const OrtCustomOp*){return 1;};
    GetVariadicInputHomogeneity=GetVariadicInputMinArity;
    GetVariadicOutputMinArity=GetVariadicInputMinArity;
    GetVariadicOutputHomogeneity=GetVariadicInputMinArity;
    GetStartVersion=[](const OrtCustomOp*){return 1;};
    GetEndVersion=[](const OrtCustomOp*){return INT_MAX;};

    CreateKernelV2=[](const OrtCustomOp* op,const OrtApi*,const OrtKernelInfo* info,void** out)->OrtStatus*{
        Kernel* k=new(std::nothrow) Kernel{};
        if(!k)return fail("No kernel");
        if(auto rc=k->init(info,static_cast<const Op*>(op)->nargs)){delete k;return rc;}
        *out=k;
        return nullptr;
    };
    KernelComputeV2=[](void* obj,OrtKernelContext* ctx){return static_cast<Kernel*>(obj)->call(ctx);};
    KernelDestroy=[](void* obj){delete static_cast<Kernel*>(obj);};
}
}
extern "C" OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options,const OrtApiBase* base){
    static Op with_bias("PlanConv3",3), plain("PlanConv2",2);
    static OrtCustomOpDomain* domain=nullptr;
    std::lock_guard<std::mutex> guard(lock);
    if(!api)api=base->GetApi(ORT_API_VERSION);
    if(!domain){
        TRY(api->CreateCustomOpDomain("lab.plans",&domain));
        TRY(api->CustomOpDomain_Add(domain,&with_bias));
        TRY(api->CustomOpDomain_Add(domain,&plain));
    }
    return api->AddCustomOpDomain(options,domain);
}
