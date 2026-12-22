// Single-threaded harness for kernels.S. Only the assembly calls are timed.
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sched.h>

enum { K=1024, ROUNDS=21 };
typedef void kernel(const void*,const void*,float*,unsigned);
extern kernel fp1,fp4,q1,q4,q1p,q4p;
#ifdef TUNE
extern kernel q4d256,q4d512,q4d1088,q4d2048,q4d4096,q4d8192,q4s1,q4s2,q4s4,q4s8;
#endif
typedef struct { kernel *run; const char *name; int chains, distance; } case_t;
static const case_t cases[]={
#ifdef TUNE
    {q4,"q4",4,0},{q4d256,"q4d256",4,256},{q4d512,"q4d512",4,512},
    {q4p,"q4p",4,1024},{q4d1088,"q4d1088",4,1088},
    {q4d2048,"q4d2048",4,2048},{q4d4096,"q4d4096",4,4096},
    {q4d8192,"q4d8192",4,8192},{q4s1,"q4s1",4,2112},
    {q4s2,"q4s2",4,3200},{q4s4,"q4s4",4,5376},{q4s8,"q4s8",4,9728}
#else
    {fp1,"fp1",1,0},{fp4,"fp4",4,0},
    {q1,"q1",1,0},{q4,"q4",4,0},{q1p,"q1p",1,1024},{q4p,"q4p",4,1024}
#endif
};

typedef struct { int8_t q[K]; uint16_t scale[K/32]; } Row;
typedef struct { int8_t q[K]; float scale[K/32]; } Input;
_Static_assert(sizeof(Row)==1088 && sizeof(Input)==1152,"layout mismatch");

static uint32_t state=1;
static uint32_t rng(void){
    uint32_t x=state;
    x^=x<<13; x^=x>>17; x^=x<<5;
    return state=x;
}
static void *allocate(size_t n){
    void *p=NULL;
    if(posix_memalign(&p,64,n)!=0){fprintf(stderr,"allocation failed\n");exit(1);}
    memset(p,0,n);
    return p;
}
static uint64_t now(void){
    struct timespec t;
    if(clock_gettime(CLOCK_MONOTONIC_RAW,&t)){perror("clock");exit(1);}
    return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;
}
// Exact dyadic inputs keep even the worst-case partial sums below 2^24
// in units of the smallest product scale, including all reorderings.
static void generate(int is_q,unsigned n,void *matrix,void *in,float *gold){
    if(!is_q){
        float *a=matrix,*x=in;
        for(unsigned k=0;k<K;k++) x[k]=(int)(rng()%63)-31;
        for(unsigned i=0;i<n;i++){
            int32_t dot=0;
            for(unsigned k=0;k<K;k++){
                int w=(int)(rng()%255)-127;
                a[(size_t)i*K+k]=w;
                dot+=w*(int)x[k];
            }
            gold[i]=(float)dot;
        }
    }else{
        Row *a=matrix; Input *x=in;
        for(unsigned k=0;k<K;k++) x->q[k]=(int)(rng()%63)-31;
        for(unsigned b=0;b<K/32;b++) x->scale[b]=(rng()&1)?0x1p-5f:0x1p-6f;
        for(unsigned i=0;i<n;i++){
            int32_t exact=0;
            for(unsigned b=0;b<K/32;b++){
                int factor=1+(rng()&1);
                a[i].scale[b]=(factor==1)?0x2000:0x2400; // binary16: 1/128 or 1/64
                int32_t dot=0;
                for(unsigned j=0;j<32;j++){
                    unsigned k=32*b+j;
                    int w=(int)(rng()%255)-127;
                    a[i].q[k]=w;
                    dot+=w*x->q[k];
                }
                exact+=dot*factor*(x->scale[b]==0x1p-5f?2:1);
            }
            gold[i]=exact*0x1p-13f;
        }
    }
}
static void check(int quant,int big){
    unsigned n=quant?(big?131072:16):(big?32768:4);
    size_t stride=quant?sizeof(Row):sizeof(float)*K;
    unsigned repeats=big?2:(quant?24576:65536);
#ifdef TUNE
    void *a=allocate((n+9)*stride);
#else
    void *a=allocate((n+1)*stride);
#endif
    void *x=allocate(quant?sizeof(Input):sizeof(float)*K);
    float *out=allocate(n*sizeof(float)),*gold=allocate(n*sizeof(float));
    generate(quant,n,a,x,gold);
#ifdef TUNE
    enum { count=sizeof(cases)/sizeof(cases[0]) };
    int order[count];
    for(int i=0;i<count;i++) order[i]=i;
#else
    int count=quant?4:2;
    int order[4]={quant?2:0,quant?3:1,4,5};
#endif
    for(int i=0;i<count;i++){
        const case_t *c=cases+order[i];
        memset(out,0xff,n*sizeof(float));
        c->run(a,x,out,n);
        for(unsigned r=0;r<n;r++){
            if(out[r]!=gold[r]){
                fprintf(stderr,"%s failed: row %u got %g expected %g\n",c->name,r,out[r],gold[r]);
                exit(2);
            }
        }
    }
    fprintf(stderr,"%s %s: %d kernels x %u rows verified.\n",quant?"Q8":"FP32",big?"stream":"small",count,n);
    for(int round=0;round<=ROUNDS;round++){
        for(int i=count-1;i>0;i--){
            int j=rng()%(i+1), tmp=order[j];order[j]=order[i];order[i]=tmp;
        }
        for(int pos=0;pos<count;pos++){
            const case_t *c=cases+order[pos];
            uint64_t begin=now();
            for(unsigned t=0;t<repeats;t++) c->run(a,x,out,n);
            uint64_t dt=now()-begin;
            if(round) printf("%s,%s,%s,%d,%d,%u,%zu,%u,%d,%d,%llu,%.6f\n",
                quant?"Q8":"FP32",big?"stream":"small",c->name,c->chains,c->distance,
                n,n*stride,repeats,round,pos,(unsigned long long)dt,(double)dt/n/repeats);
        }
    }
    free(a);free(x);free(out);free(gold);
}
int main(int argc,char **argv){
    if(!__builtin_cpu_supports("avx2")||!__builtin_cpu_supports("fma")||!__builtin_cpu_supports("f16c")){
        fprintf(stderr,"This test requires x86-64 AVX2, FMA and F16C.\n"); return 1;
    }
    int cpu=sched_getcpu();
    if(argc==2){
        char *end;
        long value=strtol(argv[1],&end,10);
        if(end==argv[1]||*end||value<0||value>=CPU_SETSIZE) return 1;
        cpu=(int)value;
    }
    if(cpu<0||cpu>=CPU_SETSIZE||argc>2) return 1;
    cpu_set_t set; CPU_ZERO(&set);CPU_SET(cpu,&set);
    if(sched_setaffinity(0,sizeof(set),&set)){perror("sched_setaffinity");return 1;}
    fprintf(stderr,"Pinned to logical CPU %d. %d timed rounds per variant.\n",cpu,ROUNDS);
    puts("format,workset,variant,accumulators,prefetch_bytes,rows,weight_bytes,repeats,round,order,elapsed_ns,ns_per_row");
#ifdef TUNE
    check(1,1);
#else
    check(0,0);check(0,1);check(1,0);check(1,1);
#endif
    return 0;
}
