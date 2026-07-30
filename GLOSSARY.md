# 용어집 (Glossary)

MLOps Research 문서에서 사용하는 핵심 용어를 알파벳/가나다 순으로 정리함. 각 용어는 정의 + 상세 설명 문서 링크로 구성됨.

---

## ㄱ

### GPU Architecture (GPU 아키텍처)
GPU의 하드웨어 구조. SM(Streaming Multiprocessor), Tensor Core, VRAM 버스폭 등이 성능 결정. V100/A100/H100 등 세대별 특징 다름.
- **참조**: [GPU_Infra/GPU_CUDA_PyTorch_Basics.md#2-nvidia-v100이란](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#2-nvidia-v100이란)

### GPU Memory (GPU 메모리 / VRAM)
GPU 전용 고속 메모리. Model Weights, KV Cache, Activations, Communication Buffers 등으로 분할 사용.
- **참조**: [GPU_Infra/GPU_CUDA_PyTorch_Basics.md#vram---gpu-메모리-구성](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#vram---gpu-메모리-구성)

---

## ㄴ

### NVIDIA Driver
GPU 하드웨어와 OS/CUDA Runtime 사이 통신을 담당하는 커널 모듈. CUDA 버전별 최소 드라이버 버전 요구사항 있음.
- **참조**: [GPU_Infra/GPU_CUDA_PyTorch_Basics.md#4-nvidia-driver란](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#4-nvidia-driver란)

---

## ㄷ

### Decode 단계 (Decode Phase)
LLM이 Prefill 이후 다음 토큰을 하나씩 순차 생성하는 단계. 기존 KV Cache 참조, ITL(Inter-Token Latency) 지표 중요.
- **참조**: [LLM/vLLM.md#1-llm이-답변을-생성하는-과정](../LLM/vLLM.md#1-llm이-답변을-생성하는-과정), [LLM/vLLM.md#2-prefill과-decode](../LLM/vLLM.md#2-prefill과-decode)

---

## ㄹ

### VRAM (Video RAM)
GPU Memory와 동일 용어. 모델 가중치·KV Cache·Activation 등이 적재되는 GPU 전용 메모리.
- **참조**: [GPU_Infra/GPU_CUDA_PyTorch_Basics.md#vram---gpu-메모리-구성](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#vram---gpu-메모리-구성)

---

## A

### Activation (활성화 값 / 중간 연산 결과)
Forward/Backward Pass 중 레이어 간 전달되는 텐서. Training 시 큼, Inference에서는 Prefill 단계에 피크 발생.
- **참조**: [GPU_Infra/GPU_CUDA_PyTorch_Basics.md#vram---gpu-메모리-구성](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#vram---gpu-메모리-구성)

### Attention (어텐션)
Query, Key, Value 행렬 곱으로 문맥 정보 계산. MHA/GQA/MQA 구조에 따라 KV Cache 크기 달라짐.
- **참조**: [LLM/KV_Cache.md#2-attention과-kv-cache-크기](../LLM/KV_Cache.md#2-attention과-kv-cache-크기)

---

## B

### BF16 (BFloat16)
FP32와 같은 지수부(8비트), 가수부 7비트. FP16보다 수치 안정성 높음. Ampere(A100) 이상에서 하드웨어 가속.
- **참조**: [GPU_Infra/GPU_CUDA_PyTorch_Basics.md#7-precision](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#7-precision)

---

## C

### Chunked Prefill (청크드 프리필)
긴 Prefill을 작은 청크로 분할해 Decode와 번갈아 실행. GPU 메모리 피크 완화, 공정성 확보.
- **참조**: [LLM/vLLM.md#35-chuncked-prefill](../LLM/vLLM.md#35-chuncked-prefill)

### Compute Capability (컴퓨트 캐퍼빌리티)
GPU 세대별 기능·명령어 집합 버전(SM 버전). 예: V100=7.0, A100=8.0, H100=9.0. PyTorch/CUDA 최소 요구 버전 결정.
- **참조**: [GPU_Infra/GPU_CUDA_PyTorch_Basics.md#3-compute-capability란](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#3-compute-capability란)

### Continuous Batching (연속 배칭 / Dynamic Batching)
Prefill/Decode 구분 없이 토큰 단위로 요청을 배치에 추가/제거. Static Batching 대비 GPU 이용률·처리량 향상.
- **참조**: [LLM/vLLM.md#34-continuous-batching](../LLM/vLLM.md#34-continuous-batching)

### CUDA (Compute Unified Device Architecture)
NVIDIA GPU 병렬 컴퓨팅 플랫폼. Driver, Runtime, Toolkit, Kernel로 구성.
- **참조**: [GPU_Infra/GPU_CUDA_PyTorch_Basics.md#5-cuda란](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#5-cuda란)

### CUDA Graph
커널 실행 그래프를 캡처해 드라이버 오버헤드 제거. vLLM에서 Decode 단계 고정 모양 연산에 적용.
- **참조**: [GPU_Infra/GPU_CUDA_PyTorch_Basics.md#vram---gpu-메모리-구성](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#vram---gpu-메모리-구성)

### CUDA Runtime
애플리케이션이 GPU 커널을 실행·관리하는 라이브러리(`libcudart`). Driver와 별도 버전 관리.
- **참조**: [GPU_Infra/GPU_CUDA_PyTorch_Basics.md#6-cuda-toolkit과-cuda-runtime의-차이](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#6-cuda-toolkit과-cuda-runtime의-차이)

### CUDA Toolkit
컴파일러(nvcc), 라이브러리(cuBLAS, cuDNN), 디버거 등 개발 도구 모음. Runtime과 별개로 버전 관리.
- **참조**: [GPU_Infra/GPU_CUDA_PyTorch_Basics.md#6-cuda-toolkit과-cuda-runtime의-차이](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#6-cuda-toolkit과-cuda-runtime의-차이)

---

## E

### E2E Latency (End-to-End Latency)
요청 전송부터 마지막 토큰 수신까지 총 소요 시간. TTFT + (생성 토큰 수 - 1) × ITL.
- **참조**: [LLM/vLLM.md#1-llm이-답변을-생성하는-과정](../LLM/vLLM.md#1-llm이-답변을-생성하는-과정)

---

## F

### FlashAttention
I/O-aware Attention 커널. HBM 읽기/쓰기 최소화로 속도·메모리 효율 향상. Hopper(H100)에서 FlashAttention-2/3 지원.
- **참조**: [GPU_Infra/GPU_CUDA_PyTorch_Basics.md#8-cuda-kernel--optimization-library](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#8-cuda-kernel--optimization-library)

### FP16 (Half Precision)
16비트 부동소수점(지수 5비트, 가수 10비트). 학습 시 수치 불안정 가능, 추론에서는 표준.
- **참조**: [GPU_Infra/GPU_CUDA_PyTorch_Basics.md#7-precision](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#7-precision)

### FP32 (Single Precision)
32비트 부동소수점. 학습 기본 정밀도, 추론 시 FP16/BF16으로 양자화해 사용.
- **참조**: [GPU_Infra/GPU_CUDA_PyTorch_Basics.md#7-precision](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#7-precision)

---

## G

### GQA (Grouped-Query Attention)
Query Head 수 > Key/Value Head 수. 여러 Query Head가 Key/Value Head 그룹 공유. MHA 대비 KV Cache 감소, 품질 유지.
- **참조**: [LLM/KV_Cache.md#24-attention-구조에-따른-kv-cache-크기-차이](../LLM/KV_Cache.md#24-attention-구조에-따른-kv-cache-크기-차이)

---

## I

### ITL (Inter-Token Latency)
첫 토큰 이후 다음 토큰 생성까지 평균 간격. 낮을수록 부드러운 생성. TPS = 1 / ITL.
- **참조**: [LLM/vLLM.md#1-llm이-답변을-생성하는-과정](../LLM/vLLM.md#1-llm이-답변을-생성하는-과정)

---

## K

### KV Cache (Key-Value Cache)
Decoder-only Transformer에서 이미 계산된 Key, Value를 저장해 Decode 단계 재계산 방지. 시퀀스 길이·레이어 수·Head 수·dtype에 비례해 증가.
- **참조**: [LLM/KV_Cache.md#1-kv-cache가-필요한-이유](../LLM/KV_Cache.md#1-kv-cache가-필요한-이유), [GPU_Infra/GPU_CUDA_PyTorch_Basics.md#vram---gpu-메모리-구성](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#vram---gpu-메모리-구성)

### KV Cache Block (KV 캐시 블록)
PagedAttention에서 KV Cache를 고정 크기(예: 16 토큰) 블록으로 분할한 단위. Physical/Logical Block 매핑으로 단편화 해결.
- **참조**: [LLM/KV_Cache.md#53-vllm의-kv-cache-block](../LLM/KV_Cache.md#53-vllm의-kv-cache-block)

### KV Cache Pool
vLLM 시작 시 프로파일링 후 확보하는 고정 크기 KV Cache 메모리 풀. `gpu_memory_utilization` 파라미터로 조절.
- **참조**: [LLM/KV_Cache.md#32-vllm의-kv-cache-pool](../LLM/KV_Cache.md#32-vllm의-kv-cache-pool)

---

## M

### MHA (Multi-Head Attention)
모든 Head가 독립적인 Key, Value 보유. KV Cache 가장 큼. 표준 Transformer 구조.
- **참조**: [LLM/KV_Cache.md#24-attention-구조에-따른-kv-cache-크기-차이](../LLM/KV_Cache.md#24-attention-구조에-따른-kv-cache-크기-차이)

### MQA (Multi-Query Attention)
모든 Query Head가 단일 Key/Value Head 공유. KV Cache 최소, 품질 저하 가능.
- **참조**: [LLM/KV_Cache.md#24-attention-구조에-따른-kv-cache-크기-차이](../LLM/KV_Cache.md#24-attention-구조에-따른-kv-cache-크기-차이)

### Model Weights (모델 가중치)
학습된 파라미터. FP16/BF16/INT4 등 양자화 적용 시 크기 감소. 로드 후 VRAM에서 고정.
- **참조**: [GPU_Infra/GPU_CUDA_PyTorch_Basics.md#vram---gpu-메모리-구성](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#vram---gpu-메모리-구성)

---

## N

### NCCL (NVIDIA Collective Communications Library)
Multi-GPU 통신(All-Reduce, Broadcast 등) 라이브러리. Tensor/Pipeline Parallel 시 통신 버퍼 VRAM 점유.
- **참조**: [GPU_Infra/GPU_CUDA_PyTorch_Basics.md#vram---gpu-메모리-구성](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#vram---gpu-메모리-구성)

---

## P

### PagedAttention (페이지드 어텐션)
OS 가상 메모리 아이디어를 KV Cache에 적용. 고정 크기 블록으로 분할해 외부/내부 단편화 해결, Prefix Caching 가능.
- **참조**: [LLM/KV_Cache.md#5-pagedattention](../LLM/KV_Cache.md#5-pagedattention)

### Prefill 단계 (Prefill Phase)
입력 프롬프트 전체를 한 번에 처리해 모든 토큰의 K, V 계산·저장. 병렬 처리 가능, TTFT 지표 중요.
- **참조**: [LLM/vLLM.md#1-llm이-답변을-생성하는-과정](../LLM/vLLM.md#1-llm이-답변을-생성하는-과정), [LLM/vLLM.md#2-prefill과-decode](../LLM/vLLM.md#2-prefill과-decode)

### Prefix Caching (프리픽스 캐싱)
공통 프롬프트 접두사(System Prompt, RAG 문서 등)의 KV Cache 재사용. PagedAttention 블록 공유로 구현.
- **참조**: [LLM/KV_Cache.md#5-pagedattention](../LLM/KV_Cache.md#5-pagedattention), [LLM/vLLM.md#31-scheduler의-역할](../LLM/vLLM.md#31-scheduler의-역할)

### PyTorch
딥러닝 프레임워크. CUDA Runtime 위에서 GPU 연산 수행. 버전별 CUDA/Python 호환성 매트릭스 존재.
- **참조**: [GPU_Infra/GPU_CUDA_PyTorch_Basics.md#9-pytorch란](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#9-pytorch란)

---

## Q

### Q / K / V (Query / Key / Value)
Attention 연산의 세 입력 행렬. Q: 현재 토큰 질문, K/V: 과거 토큰 키/값. KV Cache는 K, V만 저장.
- **참조**: [LLM/KV_Cache.md#21-query-key-value](../LLM/KV_Cache.md#21-query-key-value)

---

## S

### Scheduler (스케줄러)
vLLM에서 요청별 토큰 수, KV Cache Block 가용량, Token Budget 고려해 배치 구성. Unified Scheduler가 Prefill/Decode 통합 관리.
- **참조**: [LLM/vLLM.md#31-scheduler의-역할](../LLM/vLLM.md#31-scheduler의-역할)

### SM (Streaming Multiprocessor)
GPU 연산 핵심 단위. CUDA Core, Tensor Core, Shared Memory, Register File 포함. Compute Capability별 SM 수·구성 다름.
- **참조**: [GPU_Infra/GPU_CUDA_PyTorch_Basics.md#96-gpu-architecture](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#96-gpu-architecture)

### Static Batching (정적 배칭)
요청 전체가 완료될 때까지 배치 고정. Prefill 길이가 다르면 패딩·대기 발생, GPU 이용률 저하.
- **참조**: [LLM/vLLM.md#34-continuous-batching](../LLM/vLLM.md#34-continuous-batching)

---

## T

### Tensor Core
행렬 곱셈 전용 하드웨어 유닛. FP16/BF16/TF32/INT8 지원. Hopper(H100)에서 FP8 추가.
- **참조**: [GPU_Infra/GPU_CUDA_PyTorch_Basics.md#96-gpu-architecture](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#96-gpu-architecture)

### Token Budget
한 실행 단계(Iteration)에서 처리할 총 토큰 수 제한. Scheduler가 Prefill/Decode 토큰 수 합이 이하가 되도록 배치 구성.
- **참조**: [LLM/vLLM.md#31-scheduler의-역할](../LLM/vLLM.md#31-scheduler의-역할)

### TTFT (Time to First Token)
요청 전송부터 첫 출력 토큰 생성까지 시간. Prefill 단계 소요 시간과 직결. 사용자 체감 지연 지표.
- **참조**: [LLM/vLLM.md#1-llm이-답변을-생성하는-과정](../LLM/vLLM.md#1-llm이-답변을-생성하는-과정)

### TPS (Tokens Per Second)
초당 생성 토큰 수. TPS = 1 / ITL. 처리량 지표.
- **참조**: [LLM/vLLM.md#1-llm이-답변을-생성하는-과정](../LLM/vLLM.md#1-llm이-답변을-생성하는-과정)

---

## V

### vLLM
PagedAttention, Continuous Batching, Chunked Prefill, Prefix Caching으로 KV Cache 효율 극대화한 LLM 추론·서빙 엔진.
- **참조**: [LLM/vLLM.md](../LLM/vLLM.md)

---

## 업데이트 가이드

- 새 용어 추가 시: 알파벳/가나다 순서 유지, 정의 1~2문장 + **참조** 링크 1개 이상 필수
- 기존 용어 수정 시: 링크가 깨지지 않도록 앵커(`#섹션명`) 확인 후 수정
- 문서 간 링크는 상대 경로(`../`) 사용