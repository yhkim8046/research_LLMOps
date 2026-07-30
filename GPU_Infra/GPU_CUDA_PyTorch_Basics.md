# GPU / CUDA / PyTorch 기초

AI 모델을 GPU 서버에 배포하기 위해서는 단순히 GPU의 VRAM 용량만 확인해서는 안 됨.

모델이 실제 서버에서 정상적으로 실행되는지 판단하려면 다음과 같은 계층 구조를 이해할 필요가 있음.

```text
Model
  ↓
PyTorch / Diffusers
  ↓
CUDA Runtime
  ↓
NVIDIA Driver
  ↓
GPU
  ↓
VRAM
```

또한 모델이 GPU에서 연산을 수행할 때 다음 요소들이 성능과 호환성에 영향을 줌.

```text
FP32 / FP16 / BF16
Attention / FlashAttention
Compute Capability
VRAM
```

결국 GPU 서버에서 AI 모델을 운영할 때 가장 중요한 질문은 다음과 같음.

> 이 모델이 현재 GPU 서버에서 왜 실행 가능하며, 실행되지 않는다면 어느 계층에서 문제가 발생하는가?

---

## 1. GPU가 AI 연산에 중요한 이유

CPU와 GPU는 모두 연산을 수행하는 장치이지만 설계 목적에 차이가 있음.

CPU는 상대적으로 적은 수의 강력한 코어를 사용하여 복잡한 작업을 빠르게 처리하는 데 적합함.

```text
CPU

적은 수의 강력한 작업자
→ 복잡하고 다양한 작업 처리에 적합함
```

반면 GPU는 많은 수의 연산 유닛을 이용하여 동일하거나 유사한 계산을 병렬로 처리하는 데 특화되어 있음.

```text
GPU

많은 수의 연산 작업자
→ 대량의 유사 연산을 병렬 처리하는 데 적합함
```

딥러닝 모델에서는 대부분 대규모 행렬 연산이 수행됨.

예를 들어 다음과 같은 행렬 곱셈이 있다고 가정함.

```text
[0.2  0.8]     [0.4]
[0.5  0.1]  ×  [0.7]
```

실제 AI 모델에서는 이러한 연산이 매우 큰 행렬을 대상으로 반복적으로 발생함.

CPU에서 이를 순차적으로 처리하는 것보다 GPU의 다수 연산 유닛을 활용하여 병렬 처리하는 것이 훨씬 효율적임.

따라서 딥러닝 학습과 추론에서 GPU가 널리 사용됨.

---

## 2. NVIDIA V100이란?

NVIDIA Tesla V100은 데이터센터 및 AI 연산을 위해 설계된 NVIDIA GPU임.

V100은 **Volta 아키텍처**를 기반으로 하며 Compute Capability는 다음과 같음.

```text
NVIDIA Tesla V100

Architecture        : Volta
Compute Capability  : 7.0
SM                   : SM70
```

여기서 중요한 개념은 다음 두 가지임.

```text
GPU Architecture
Compute Capability
```

### GPU Architecture

Architecture는 NVIDIA GPU의 세대를 의미함.

CPU에 다음과 같은 세대가 존재하는 것과 유사함.

```text
Intel Skylake
Intel Ice Lake
Intel Sapphire Rapids
```

NVIDIA GPU에도 다음과 같은 아키텍처 세대가 존재함.

```text
Volta
Turing
Ampere
Ada Lovelace
Hopper
Blackwell
```

대표적인 GPU와 아키텍처를 대응하면 다음과 같음.

| GPU  | Architecture |
| ---- | ------------ |
| V100 | Volta        |
| A100 | Ampere       |
| H100 | Hopper       |

GPU 세대가 변경되면서 Tensor Core 기능, 지원 데이터 타입, 명령어, 메모리 구조 등도 변화함.

이 차이가 이후 설명할 **BF16**, **FlashAttention**, CUDA Kernel 호환성과 직접적으로 연결됨.

---

## 3. Compute Capability란?

Compute Capability는 NVIDIA GPU가 지원하는 CUDA 기능과 하드웨어 특성을 구분하기 위한 버전임.

예를 들어 다음과 같음.

```text
V100 → Compute Capability 7.0 → SM70
A100 → Compute Capability 8.0 → SM80
H100 → Compute Capability 9.0 → SM90
```

CUDA 라이브러리나 특정 GPU Kernel은 최소 Compute Capability를 요구하는 경우가 있음.

예를 들어 어떤 라이브러리가 다음과 같은 조건을 요구한다고 가정함.

```text
Minimum GPU Architecture: SM80
```

이 경우 다음과 같이 판단할 수 있음.

```text
V100 (SM70) → 사용 불가
A100 (SM80) → 사용 가능
H100 (SM90) → 사용 가능
```

여기서 중요한 점은 **VRAM 용량과 Compute Capability는 별개의 조건**이라는 것임.

예를 들어 V100 32GB가 충분한 VRAM을 가지고 있더라도 특정 CUDA Kernel이 SM80 이상의 GPU를 요구한다면 해당 기능을 사용할 수 없음.

즉 모델 배포 시 다음 두 가지를 별도로 확인해야 함.

```text
1. 모델이 요구하는 VRAM을 충족하는가?
2. 모델 또는 라이브러리가 요구하는 GPU Architecture를 충족하는가?
```

---

## 4. NVIDIA Driver란?

GPU는 하드웨어임.

예를 들어 서버에 V100이 장착되어 있다고 하더라도 Linux 운영체제가 GPU를 직접 제어하는 것은 아님.

중간에서 NVIDIA Driver가 하드웨어와 운영체제 간의 통신을 담당함.

```text
Linux
  ↓
NVIDIA Driver
  ↓
V100
```

NVIDIA Driver는 쉽게 표현하면 운영체제 및 CUDA 애플리케이션과 GPU 사이의 인터페이스 역할을 함.

예를 들어 PyTorch에서 GPU 연산을 요청하면 최종적으로 Driver를 통해 GPU에 명령이 전달됨.

개념적으로 다음과 같이 볼 수 있음.

```text
PyTorch

"GPU에서 이 연산을 수행해야 함"

        ↓

CUDA

"GPU 연산 요청"

        ↓

NVIDIA Driver

"실제 GPU에 명령 전달"

        ↓

GPU

"연산 수행"
```

따라서 Driver는 GPU 서버에서 AI 모델을 실행하기 위한 핵심 구성 요소임.

---

## 5. CUDA란?

CUDA는 NVIDIA GPU에서 범용 병렬 연산을 수행할 수 있도록 제공되는 플랫폼 및 프로그래밍 환경임.

GPU는 원래 그래픽 처리 목적이 강한 하드웨어였으나 CUDA를 통해 다음과 같은 범용 연산에 활용할 수 있게 됨.

```text
행렬 연산
딥러닝
과학 계산
영상 처리
시뮬레이션
```

AI 환경을 단순화하여 비유하면 다음과 같음.

```text
GPU      = 계산을 수행하는 공장

Driver   = 운영체제와 공장을 연결하는 관리 시스템

CUDA     = GPU에서 병렬 계산을 수행하기 위한 기술과 실행 환경

PyTorch  = CUDA를 이용하기 쉽게 만들어주는 AI 프레임워크

Model    = 실제 실행하려는 AI 모델
```

---

## 6. CUDA Toolkit과 CUDA Runtime의 차이

CUDA를 이해할 때 가장 많이 혼동되는 부분 중 하나임.

일반적으로 모두 "CUDA 버전"이라고 표현하지만 실제로는 CUDA Toolkit과 CUDA Runtime을 구분할 필요가 있음.

### CUDA Toolkit

CUDA 프로그램을 개발하고 컴파일하기 위한 개발 도구 묶음임.

대표적으로 다음 요소들이 포함됨.

```text
nvcc
CUDA Headers
CUDA Libraries
Profiler
Debugger
기타 개발 도구
```

즉 CUDA 프로그램을 만들기 위한 전체 개발 환경이라고 볼 수 있음.

다음 명령으로 확인되는 버전은 일반적으로 설치된 CUDA Toolkit의 `nvcc` compiler 버전을 의미함.

```bash
nvcc --version
```

---

### CUDA Runtime

이미 만들어진 CUDA 애플리케이션을 GPU에서 실행하는 데 필요한 실행 환경임.

대표적인 CUDA 관련 라이브러리는 다음과 같음.

```text
libcudart
cuBLAS
cuDNN
NCCL
```

단, 위 라이브러리 모두가 CUDA Runtime 자체라는 의미는 아니며, CUDA 기반 AI 애플리케이션에서 함께 사용되는 주요 GPU 라이브러리라고 이해하는 것이 적절함.

PyTorch Wheel이나 NVIDIA CUDA 기반 Docker Image에는 필요한 CUDA 라이브러리가 함께 포함되는 경우가 많음.

따라서 Host OS에 전체 CUDA Toolkit이 설치되어 있지 않더라도 GPU 기반 PyTorch inference가 가능한 환경을 구성할 수 있음.

예를 들어 다음과 같은 구조가 가능함.

```text
Host
├── Linux
├── NVIDIA Driver
└── Docker
      ├── PyTorch
      ├── CUDA Runtime / Libraries
      └── Model
```

즉 **Host CUDA Toolkit 설치 여부와 Container 내부 CUDA Runtime 버전은 별도로 확인해야 함.**

---

## 7. NVIDIA Driver와 CUDA 버전 호환성

GPU 모델을 배포할 때 매우 중요한 호환성 조건임.

구조를 다시 보면 다음과 같음.

```text
PyTorch
  ↓
CUDA Runtime
  ↓
NVIDIA Driver
  ↓
GPU
```

PyTorch가 특정 CUDA Runtime을 기반으로 동작하더라도 Host의 NVIDIA Driver가 해당 CUDA Runtime을 지원하지 못하면 GPU를 정상적으로 사용할 수 없음.

CUDA major version별 Driver compatibility 기준을 단순화하면 다음과 같음.

```text
CUDA 11.x → Driver 450 계열 이상
CUDA 12.x → Driver 525 계열 이상
CUDA 13.x → Driver 580 계열 이상
```

단, 실제 호환성 판단 시에는 **사용 중인 CUDA minor 버전과 NVIDIA 공식 Driver compatibility matrix를 확인하는 것이 필요함.**

예를 들어 서버 환경이 다음과 같다고 가정함.

```text
GPU    : NVIDIA V100
Driver : 450.102
```

Container가 다음 환경이라면 문제가 발생할 가능성이 높음.

```text
CUDA Runtime : 12.8
```

구조상 다음 구간에서 호환성 문제가 발생함.

```text
PyTorch
  ↓
CUDA Runtime 12.8
  ↓
NVIDIA Driver 450.102
  ↓
V100
```

즉 GPU가 V100인지 여부와 별개로 **CUDA Runtime과 NVIDIA Driver 간 호환성이 먼저 충족되어야 함.**

---

## 8. Docker에 최신 CUDA를 설치하면 해결되는가?

해결되지 않을 수 있음.

GPU Container 환경을 처음 구성할 때 흔히 발생하는 오해임.

Container 내부에 CUDA Runtime을 설치하더라도 GPU 접근에는 Host의 NVIDIA Driver가 사용됨.

개념적으로 다음과 같은 구조임.

```text
HOST
┌─────────────────────────────┐
│ Linux                       │
│                             │
│ NVIDIA Driver               │
│                             │
│ Docker                      │
│ ┌─────────────────────────┐ │
│ │ CUDA Runtime            │ │
│ │ PyTorch                 │ │
│ │ AI Model                │ │
│ └─────────────────────────┘ │
│            ↓                │
│      NVIDIA Driver          │
│            ↓                │
│           GPU               │
└─────────────────────────────┘
```

Container는 Host와 사용자 공간의 라이브러리 환경을 분리할 수 있지만 Host Kernel과 GPU Driver까지 완전히 분리하는 것은 아님.

따라서 다음과 같은 구성이 있다고 가정함.

```text
Container CUDA Runtime : 12.8
Host NVIDIA Driver     : 450.102
```

Container에 CUDA 12.8을 설치했다고 해서 Driver 450 환경이 CUDA 12.8 호환 환경으로 변경되는 것은 아님.

즉 Docker는 애플리케이션 환경을 격리할 수 있지만 GPU 하드웨어 및 Driver 호환성 제약을 제거하지는 못함.

---

## 9. PyTorch란?

PyTorch는 딥러닝 모델의 개발, 학습, 추론을 위한 AI 프레임워크임.

CUDA를 직접 사용하여 AI 모델을 구현하려면 다음과 같은 작업을 개발자가 직접 처리해야 할 수 있음.

```text
GPU Memory Allocation
CUDA Kernel 실행
행렬 연산
Gradient 계산
Tensor 관리
Device 관리
```

PyTorch는 이러한 작업을 추상화하여 개발자가 Tensor 연산 중심으로 GPU를 사용할 수 있도록 함.

예를 들어 다음 코드가 있음.

```python
import torch

a = torch.randn(1000, 1000, device="cuda")
b = torch.randn(1000, 1000, device="cuda")

c = a @ b
```

개발자가 작성한 코드는 단순히 행렬 곱셈임.

```text
c = a × b
```

하지만 내부에서는 대략 다음과 같은 계층을 거쳐 GPU 연산이 수행됨.

```text
PyTorch
   ↓
CUDA Library / Kernel
   ↓
NVIDIA Driver
   ↓
GPU
```

따라서 PyTorch는 CUDA와 GPU를 직접 다루어야 하는 복잡성을 상당 부분 추상화해주는 역할을 함.

---

## 10. 전체 구조 정리

AI 모델이 GPU에서 실행되는 전체 계층을 단순화하면 다음과 같음.

```text
AI Model
   ↓
PyTorch / Diffusers
   ↓
CUDA Runtime / CUDA Libraries
   ↓
NVIDIA Driver
   ↓
GPU Architecture
   ↓
VRAM / Compute Resources
```

각 계층의 역할은 다음과 같이 정리할 수 있음.

### Model

실제로 실행하려는 AI 모델임.

```text
"이 입력을 기반으로 영상을 생성해야 함"
```

### PyTorch

모델의 연산 그래프와 Tensor 연산을 실행함.

```text
"이 Tensor 연산들을 수행해야 함"
```

### CUDA

GPU에서 해당 연산을 실행할 수 있도록 CUDA Kernel 및 GPU 라이브러리를 사용함.

```text
"이 연산을 GPU에서 병렬로 처리함"
```

### NVIDIA Driver

CUDA 애플리케이션과 실제 GPU 하드웨어 사이의 통신을 담당함.

```text
"GPU에 실제 명령을 전달함"
```

### GPU

실제 계산을 수행함.

```text
V100 / A100 / H100 등
```

### VRAM / GPU 메모리 구성

GPU VRAM은 모델 실행 시 다음 영역으로 나뉘어 사용됨.

```text
GPU Memory (VRAM)
├── Model Weights
│   └─ 모델 파라미터 (FP16/BF16/INT4 등 quantized 포함)
│   └─ 로드 후 크기 고정
│
├── KV Cache
│   └─ 요청별 Sequence 길이 × Layer 수 × Head 수 × Head Dim × dtype
│   └─ 동시 요청 수, max_tokens, Attention 구조(MHA/GQA/MQA)에 비례
│
├── Activations / Temporary Buffers
│   └─ Forward/Backward 중간 계산 결과 (Training 시 더 큼)
│   └─ Inference에서는 Prefill 단계에 집중적으로 사용
│
├── CUDA Graph Capture Buffers
│   └─ vLLM 등에서 CUDA Graph 사용 시 고정 할당
│
├── Communication Buffers (NCCL / Gloo)
│   └─ Tensor/ Pipeline/ Data Parallel 시 All-Reduce 버퍼
│
├── CUDA Runtime / Driver Overhead
│   └─ Context, Module, Stream 관리용 메모리
│
└── Fragmentation / 예약 영역
    └─ 할당기 단편화, Alignment 패딩, 워크스페이스 예약
```

**LLM 서빙 관점 핵심 포인트**

| 영역 | 특성 | 서빙 영향 |
|---|---|---|
| **Model Weights** | 고정 | 모델 크기 결정 → 배포 가능 GPU 선정에 직접 영향 |
| **KV Cache** | 동적 (요청 길이·개수 비례) | 동시 처리량(Throughput)의 주 병목, PagedAttention/Continuous Batching으로 관리 |
| **Activations** | Prefill 시 피크 | Chunked Prefill로 피크 완화 |
| **Communication** | 병렬화 시만 발생 | Multi-GPU 서빙 시 추가 VRAM 필요 |

> 이 구성을 이해하면 **"모델 크기가 VRAM보다 작아도 OOM 나는 이유"**를 KV Cache·Activation·단편화 관점에서 설명 가능함.

> **관련 문서**: [LLM/KV_Cache.md#31-llm-서빙의-gpu-메모리-구성](../LLM/KV_Cache.md#31-llm-서빙의-gpu-메모리-구성) (KV Cache 상세), [LLM/vLLM.md#31-scheduler의-역할](../LLM/vLLM.md#31-scheduler의-역할) (vLLM의 KV Cache 관리)

---

## 11. 모델 배포 시 확인해야 할 핵심 항목

새로운 AI 모델을 GPU 서버에 배포할 때 다음 순서로 확인하면 문제 원인을 찾기 쉬움.

```text
1. GPU Architecture
   └─ V100 / A100 / H100 등

2. Compute Capability
   └─ SM70 / SM80 / SM90 등

3. VRAM
   └─ 모델 및 추론에 필요한 GPU Memory를 충족하는지 확인함

4. NVIDIA Driver
   └─ 사용할 CUDA Runtime을 지원하는지 확인함

5. CUDA Runtime
   └─ PyTorch 및 모델에서 요구하는 버전인지 확인함

6. PyTorch
   └─ CUDA 및 Python 버전과 호환되는지 확인함

7. Precision
   └─ FP32 / FP16 / BF16 지원 여부를 확인함

8. CUDA Kernel / Optimization Library
   └─ FlashAttention, xFormers 등 GPU Architecture 제약을 확인함
```

즉 다음과 같은 이유로 모델 실행에 실패할 수 있음.

```text
VRAM 부족
GPU Architecture 미지원
Compute Capability 미충족
NVIDIA Driver 버전 부족
CUDA Runtime 불일치
PyTorch 버전 불일치
BF16 미지원
FlashAttention Kernel 미지원
```

따라서 단순히 다음과 같이 판단하면 안 됨.

```text
V100 32GB
→ 모델 크기 30GB
→ 실행 가능
```

실제 판단은 다음과 같이 이루어져야 함.

```text
Model Requirements
        ↓
Framework Requirements
        ↓
CUDA Requirements
        ↓
Driver Compatibility
        ↓
GPU Architecture
        ↓
VRAM
```

이 구조를 이해하는 것이 GPU 기반 AI 모델 서빙 환경을 분석하는 첫 단계임.
