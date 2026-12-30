// Trial ORT GPU custom ops for batch-one HolosTTS. No global changes to CUDA settings.
#include "onnxruntime_c_api.h"
#include <cuda.h>
#include <array>
#include <mutex>
#include <new>
#include <string>
#include <climits>
#include <cstdint>

static const unsigned char cubin[]={
#include "epilogue.inc"
};
namespace {
const OrtApi* api=nullptr;
CUmodule module=nullptr;
std::mutex lock;
struct Op:OrtCustomOp {
    const char* label;
    int nargs; int nout; bool custom;
    Op(const char* name,int n,int m=1,bool fused=false);
};
struct Kernel{
    int count, dilation;
    CUfunction fn; bool custom; CUfunction cached[9]{};
};
OrtStatus* fail(const char* msg){return api->CreateStatus(ORT_FAIL,msg);}
#define TRY(expr) do{if(auto err=(expr))return err;}while(0)
#define CU(expr) do{CUresult rc=(expr);if(rc!=CUDA_SUCCESS){const char*msg=nullptr;cuGetErrorString(rc,&msg);return fail(msg?msg:"CUDA error");}}while(0)

struct Data {
    const float* in[15];
    float* out[3];
    int C,T,d;
    float exponent;
};
static_assert(sizeof(Data)==160);

OrtStatus* secondary(Kernel *k, OrtKernelContext *ctx){
    const bool window=k->dilation==3;
    Data r{};
    r.d=k->dilation;
    for(int j=0;j<3;j++){
        const OrtValue* v=nullptr;
        TRY(api->KernelContext_GetInput(ctx,j,&v));
        const void* ptr=nullptr;
        TRY(api->GetTensorData(v,&ptr));
        r.in[j]=static_cast<const float*>(ptr);
        OrtTensorTypeAndShapeInfo* s=nullptr;
        TRY(api->GetTensorTypeAndShape(v,&s));
        int64_t a[3]={};
        size_t ndim=0;
        auto e=api->GetDimensionsCount(s,&ndim);
        if(!e && ndim==3)e=api->GetDimensions(s,a,3);
        api->ReleaseTensorTypeAndShapeInfo(s);
        if(e)return e;
        if(ndim!=3)return fail("Bad shape");
        if(j==0){
            if(a[0]!=1 || a[1]!=(window?1090:r.d==1?256:128) || a[2]<1 || a[2]>100000)return fail("Unsupported shape");
            r.C=a[1];r.T=a[2];
        }else if(window){
            if(a[0]!=1090 || a[1]!=(j==1?3:1) || a[2]!=2)return fail("Bad window shape");
        }else if(a[0]!=1 || a[1]!=r.C || a[2]!=r.T)return fail("Residual size mismatch");
    }
    int64_t dims[]={1,r.C,r.T,2};
    OrtValue *v=nullptr;
    void *ptr=nullptr,*stream=nullptr;
    TRY(api->KernelContext_GetOutput(ctx,0,dims,window?4:3,&v));
    TRY(api->GetTensorMutableData(v,&ptr));
    r.out[0]=static_cast<float*>(ptr);
    TRY(api->KernelContext_GetGPUComputeStream(ctx,&stream));
    if(!k->fn){
        std::lock_guard<std::mutex> guard(lock);
        if(!module){CU(cuModuleLoadData(&module,cubin));}
        CU(cuModuleGetFunction(&k->fn,module,window?"window3":"blend"));
    }
    void* args[]={&r};
    CU(cuLaunchKernel(k->fn,(r.C*r.T+255)/256,1,1,256,1,1,0,(CUstream)stream,args,nullptr));
    return nullptr;
}

OrtStatus* combined(Kernel *k,OrtKernelContext* ctx){
    Data r{};
    r.d=k->dilation;
    r.exponent=2.f;
    bool triple=k->count>=9;
    int n=triple?3:1;
    bool point=(k->count==5 || k->count==15);
    int fields=k->count/n;
    int mode=fields==3?0:fields==4?1:fields==7?2:fields==8?3:0;
    int kernel=0;
    if(r.d!=1 && r.d!=3 && r.d!=5)return fail("Unsupported dilation");
    for(int i=0;i<k->count;i++){
        const OrtValue* v=nullptr;
        TRY(api->KernelContext_GetInput(ctx,i,&v));
        const void* data=nullptr;
        TRY(api->GetTensorData(v,&data));
        r.in[i]=static_cast<const float*>(data);
        OrtTensorTypeAndShapeInfo* info=nullptr;
        TRY(api->GetTensorTypeAndShape(v,&info));
        int64_t shape[3]={};
        size_t rank=0;
        auto err=api->GetDimensionsCount(info,&rank);
        if(!err && rank<=3)err=api->GetDimensions(info,shape,rank);
        api->ReleaseTensorTypeAndShapeInfo(info);
        if(err)return err;
        if(i==0){
            if(rank!=3||shape[0]!=1||(shape[1]!=128 && shape[1]!=256)||shape[2]<1||shape[2]>100000)return fail("Bad feature shape");
            r.C=shape[1];r.T=shape[2];
        }
        int j=i%fields;
        if(j==0||(!point && j==3 && (mode==1||mode==3))){
            if(rank!=3 || shape[0]!=1 || shape[1]!=r.C || shape[2]!=r.T)return fail("Bad residual shape");
        }else if(!point && j==1){
            kernel=shape[1];
            if(rank!=3 || shape[0]!=r.C || shape[2]!=r.C || (kernel!=3 && kernel!=7 && kernel!=11)||
               (triple && kernel!=3+4*(i/fields)) || reinterpret_cast<uintptr_t>(data)%16)return fail("Bad kernel shape");
        }else if(!point && j==2){
            if(rank!=1 || shape[0]!=r.C)return fail("Bad bias shape");
        }else if(rank!=3 || shape[0]!=1 || shape[1]!=r.C || shape[2]!=1)return fail("Bad affine shape");
    }
    int64_t shape[3]={1,r.C,r.T};
    for(int j=0;j<(mode==3?2:n);++j){
        OrtValue *v=nullptr;
        void *data=nullptr;
        TRY(api->KernelContext_GetOutput(ctx,j,shape,3,&v));
        TRY(api->GetTensorMutableData(v,&data));
        r.out[j]=static_cast<float*>(data);
    }
    void* stream=nullptr;
    TRY(api->KernelContext_GetGPUComputeStream(ctx,&stream));
    int L=r.C==128 ? 128:96;

    if(triple && !point){
        if(r.C==256)L=r.T<=1280?64:r.T<=1640?112:r.T<=2960?80:r.T<=3240?96:r.T<=3620?112:128;
        else L=(r.T>=5200 && r.T<=7500)?112:128;
    }
    CUfunction& fn=k->cached[L/16];
    if(!fn){
        std::lock_guard<std::mutex> guard(lock);
        if(!module){CU(cuModuleLoadData(&module,cubin));}
        std::string name=point ? "point"+std::to_string(n) :
          (triple?"trip"+std::to_string(mode):"merge"+std::to_string(mode)+"_"+std::to_string(kernel))+"_"+std::to_string(L);
        CU(cuModuleGetFunction(&fn,module,name.c_str()));
    }
    void* args[]={&r};
    if(point){
        CU(cuLaunchKernel(fn,(r.C*r.T+255)/256,1,n,256,1,1,0,(CUstream)stream,args,nullptr));
    }else{
        int B=(kernel==3)?4:2;
        int bytes=2*((B*(kernel*64+L+(kernel-1)*5)*4+15)/16*16);
        CU(cuLaunchKernel(fn,(r.T+L-1)/L,r.C/64,n,128,1,1,bytes,(CUstream)stream,args,nullptr));
    }
    return nullptr;
}
OrtStatus* compute(void* raw,OrtKernelContext* ctx){
    auto* k=static_cast<Kernel*>(raw);
    if(k->custom && k->count==3)return secondary(k,ctx);
    if(k->custom)return combined(k,ctx);
    const void* in[6]={};
    int64_t d[6][3]={};
    for(int i=0;i<k->count;i++){
        const OrtValue* val=nullptr;
        TRY(api->KernelContext_GetInput(ctx,i,&val));
        TRY(api->GetTensorData(val,&in[i]));
        OrtTensorTypeAndShapeInfo* shape=nullptr;
        TRY(api->GetTensorTypeAndShape(val,&shape));
        size_t rank=0;
        auto rc=api->GetDimensionsCount(shape,&rank);
        if(!rc && rank<=3)rc=api->GetDimensions(shape,d[i],rank);
        api->ReleaseTensorTypeAndShapeInfo(shape);
        if(rc)return rc;
        if(rank>3) return fail("Bad input rank");
    }
    int C=d[0][1],T=d[0][2],M=C,depth=0;
    if(d[0][0]!=1||C<=0||T<=0||T>(C==1 ? 600128 : 100000)||C>2048)return fail("Unexpected input");
    int width=T;
    if(k->count==4){
        if(k->dilation==1 && C==1 && d[1][0]==1 && d[1][1]==1 && d[1][2]==3 && d[2][0]==1) width=(T+1)/2;
        else if(k->dilation==2 && C==1 && d[1][0]==42 && d[1][1]==1 && d[1][2]==40 && T>=40){
            width=(T-40)/10+1;
            M=42;
        }else if(k->dilation==3 && (C==1||C==42) && d[1][0]==C && d[1][1]==1 && d[1][2]==40){
            M=1;
            width=T*10+30;
        }else return fail("Unexpected edge operator inputs");
    }else if(k->count==3){
        depth=d[1][1]; M=d[1][2];
        if(depth==10)width=(T+1)/5;
        if(d[1][0]!=C||M<=0||M>2048||M%64||d[2][0]*(depth==2?k->dilation:1)!=M||
           (depth!=1&&depth!=2&&depth!=3&&depth!=7&&depth!=10&&depth!=11)||
           (depth==2 ? ((k->dilation!=5 && k->dilation!=6)||M%k->dilation) : (k->dilation<1||k->dilation>5))||
           reinterpret_cast<uintptr_t>(in[1])%16) return fail("Bad Conv dimensions");
    } else {
        for(int i=1;i<k->count;i++){
            if(d[i][0]!=1||d[i][1]!=C||d[i][2]!=1)return fail("Bad affine dimensions");
        }
    }
    int stride=depth==2?k->dilation:1;
    int64_t shape[]={1,M/stride,depth==2?(T+1)*stride-2*(stride/2):width};
    OrtValue* y=nullptr; void *out=nullptr,*stream=nullptr;
    TRY(api->KernelContext_GetOutput(ctx,0,shape,3,&y));
    TRY(api->GetTensorMutableData(y,&out));
    TRY(api->KernelContext_GetGPUComputeStream(ctx,&stream));
    int tile=depth==10?32:depth<=2?64:(C>=512?32:(C==128?128:96));

    bool lead=depth==3 && C>=512;
    if(lead){
        int blocks=(T+31)/32*(M/64);
        int wide=(T+47)/48*(M/64);
        if((blocks+81)/82>(wide+81)/82)tile=48;
    }
    CUfunction& fn=k->cached[tile/16];
    if(!fn){
        std::lock_guard<std::mutex> guard(lock);
        if(!module){CU(cuModuleLoadData(&module,cubin));}
        std::string sym=lead?"lead"+std::to_string(tile):k->count==3?"conv"+std::to_string(depth)+"_"+std::to_string(tile):(k->count==4?"edges":"point");
        CU(cuModuleGetFunction(&fn,module,sym.c_str()));
    }
    if(k->count==4){
        void* args[]={&in[0],&in[1],&in[2],&out,&T,&C,&k->dilation,&width};
        CU(cuLaunchKernel(fn,(M*width+255)/256,1,1,256,1,1,0,(CUstream)stream,args,nullptr));
    }else if(k->count==3){
        void* args[]={&in[0],&in[1],&in[2],&out,&C,&T,&M,&k->dilation};
        CU(cuLaunchKernel(fn,(width+(depth==2)+tile-1)/tile,M/64,1,128,1,1,0,(CUstream)stream,args,nullptr));
    }else{
        int N=T*C;
        void* args[]={&in[0],&in[1],&in[2],&in[3],&in[4],&out,&T,&N};
        CU(cuLaunchKernel(fn,(N+255)/256,1,1,256,1,1,0,(CUstream)stream,args,nullptr));
    }
    return nullptr;
}

Op::Op(const char* name,int n,int m,bool f):OrtCustomOp{},label(name),nargs(n),nout(m),custom(f){
    version=ORT_API_VERSION;
    GetName=[](const OrtCustomOp* s){return static_cast<const Op*>(s)->label;};
    GetExecutionProviderType=[](const OrtCustomOp*){return "CUDAExecutionProvider";};
    GetInputType=[](const OrtCustomOp*,size_t){return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;};
    GetOutputType=GetInputType;
    GetInputTypeCount=[](const OrtCustomOp* s)->size_t{return static_cast<const Op*>(s)->nargs;};
    GetOutputTypeCount=[](const OrtCustomOp* s)->size_t{return static_cast<const Op*>(s)->nout;};
    GetInputCharacteristic=[](const OrtCustomOp*,size_t){return INPUT_OUTPUT_REQUIRED;};
    GetOutputCharacteristic=GetInputCharacteristic;
    GetInputMemoryType=[](const OrtCustomOp*,size_t){return OrtMemTypeDefault;};
    GetVariadicInputMinArity=[](const OrtCustomOp*){return 1;};
    GetVariadicInputHomogeneity=GetVariadicInputMinArity;
    GetVariadicOutputMinArity=GetVariadicInputMinArity;
    GetVariadicOutputHomogeneity=GetVariadicInputMinArity;
    GetStartVersion=[](const OrtCustomOp*){return 1;};
    GetEndVersion=[](const OrtCustomOp*){return INT_MAX;};
    CreateKernelV2=[](const OrtCustomOp* op,const OrtApi* a,const OrtKernelInfo* info,void** out)->OrtStatus*{
        int count=static_cast<const Op*>(op)->nargs;
        int64_t dl=1;
        if(count!=5 && count!=15)TRY(a->KernelInfoGetAttribute_int64(info,"dilation",&dl));
        *out=new(std::nothrow) Kernel{count,(int)dl,nullptr,static_cast<const Op*>(op)->custom};
        return *out?nullptr:fail("Cannot create kernel");
    };
    KernelComputeV2=compute;
    KernelDestroy=[](void* raw){delete static_cast<Kernel*>(raw);};
}
}
extern "C" OrtStatus* ORT_API_CALL RegisterCustomOps(OrtSessionOptions* options,const OrtApiBase* base){
    api=base->GetApi(ORT_API_VERSION);
    static Op conv("Ckt",3), point("AffineSin",5),edge("Edge",4);
    static OrtCustomOpDomain* domain=nullptr;
    std::lock_guard<std::mutex> guard(lock);
    static Op fResidual("Residual",4,1,true);
    static Op fConvAct("ConvAct",7,1,true);
    static Op fConvAddAct("ConvAddAct",8,2,true);
    static Op fTrip("Trip",9,3,true);
    static Op fTripAdd("TripAdd",12,3,true);
    static Op fTripleAct("TripleAct",15,3,true);
    static Op fSingleAct("SingleAct",5,1,true);
    static Op second("BranchFinish",3,1,true);
    if(!domain){
        TRY(api->CreateCustomOpDomain("lab.holos",&domain));
        TRY(api->CustomOpDomain_Add(domain,&conv));
        TRY(api->CustomOpDomain_Add(domain,&point));
        TRY(api->CustomOpDomain_Add(domain,&fResidual));
        TRY(api->CustomOpDomain_Add(domain,&fConvAct));
        TRY(api->CustomOpDomain_Add(domain,&fConvAddAct));
        TRY(api->CustomOpDomain_Add(domain,&fTrip));
        TRY(api->CustomOpDomain_Add(domain,&fTripAdd));
        TRY(api->CustomOpDomain_Add(domain,&fTripleAct));
        TRY(api->CustomOpDomain_Add(domain,&fSingleAct));
        TRY(api->CustomOpDomain_Add(domain,&second));
        TRY(api->CustomOpDomain_Add(domain,&edge));
    }
    return api->AddCustomOpDomain(options,domain);
}
