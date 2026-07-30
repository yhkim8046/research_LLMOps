# vLLM

> 사전 지식: [GPU_Infra/GPU_CUDA_PyTorch_Basics.md#vram---gpu-메모리-구성](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#vram---gpu-메모리-구성) (GPU 메모리 구성), [LLM/KV_Cache.md](../LLM/KV_Cache.md) (KV Cache 기초, PagedAttention)

vLLM은 KV Cache를 효율적으로 관리해 더 많은 요청을 동시에 처리하고 GPU 처리량을 높이는 LLM 추론, 서빙 엔진이며 PagedAttention, 동적 배칭, 스케줄링, Prefix Caching 등이 모두 KV Cache와 연결됨
![alt text](images/image.png)

KV Cache는 답변을 저장하는 캐시가 아니라, 이미 처리한 토큰의 Attention 계산 결과 중 Key 와 Value를 저장하는 GPU 메모리 공간

## 1. LLM이 답변을 생성하는 과정
사용자 질문 -> Tokenizer -> 토큰 ID 배열 -> Prefill 단계 -> Decode 단계 -> EOS 또는 max_tokens 도달 -> 응답 종료 -> 해당 요청의 KV cache 반환 또는 Prefix Cache 유지 

* prefill 단계 (입력 프롬프트 전체 처리)
- 프롬프트 전체를 한 번에 처리
- 각 토큰의 K, V 계산
- KV Cache에 저장
- 참고 지표: TTFT(Time to First Token)

* Decode 단계 
- 다음 토큰을 하나씩 생성
- 기존 KV Cache를 참고
- 새 토큰의 K(Key), V(Value)를 KV Cache에 추가
- 참고 지표: ITL, TPS, 총 응답시간(E2E Latency)
- ITL: 첫 번째 토큰이 출력된 이후, 다음 토큰이 나올 때까지의 평균 간격, ITL이 낮을 수록 답변 글자가 더 빠르고 부드럽게 이어짐 (ex: 0초: 요청 전송 -> 4초: 첫 토큰 출력 -> 4.05초: 두번째 토큰 출력 -> ITL=0.05초)
- TPS: Tokens Per Second, 1초 동안 생성되는 토큰 수 (TPS = 1 ÷ ITL)

## 2. Prefill과 Decode

### Prefill
Prefill은 사용자의 입력 프롬프트를 처리하는 과정

```md
[System Prompt]
당신은 MLXP 기술지원 AI입니다.

[검색 문서]
문서 1 ...
문서 2 ...
문서 3 ...

[사용자 질문]
Notebook이 실행되지 않는 이유는?
```

이 전체 입력을 Transformer에 통과시키고 모든 레이어에서 K와 V를 생성함

Prefill의 특징:
- 많은 토큰을 병렬로 처리 가능
- 행렬 곱셈 연산량이 큼
- 입력 길이가 길수록 TTFT가 증가
- RAG 문서를 많이 넣으면 Prefill 비용 증가
- Prefill 결과로 KV Cache가 생성됨

### Decode
Decode에서는 한 번의 반복마다 일반적으로 다음 토큰을 생성

```md 
Step 1 → "Notebook"
Step 2 → "이"
Step 3 → "실행되지"
Step 4 → "않는"
```

Decode의 특징 
- 자기회귀방식으로 순차적으로 수행됨
- 이전 토큰이 생성되어야 다음 토큰 생성 가능
- 매 단계에서 기존 KV Cache 참조
- GPU 연산 능력뿐 아니라 메모리 대역폭의 영향을 많이 받음
- 출력 토큰이 길수록 응답 시간이 선형에 가깝게 증가

Chunked Prefill은 긴 Prefill을 여러 조각으로 나눠 Decode 요청과 함께 스케줄링 할 수 있도록 함. 이를 통해 긴 프롬프트 하나가 진행 중인 Decode 요청을 오랫동안 방해하는 현상을 줄일 수 있지만, 설정에 따라 TTFT와 ITL 사이의 우선순위가 달라짐

## 3. vLLM의 구조
![alt text](images/vLLM구조.png)
API Server는 요청 수신과 입력 처리를 담당하고, Engine Core는 Scheduler와 KV Cache를 관리하며 GPU Worker에 실행 작업을 전달함. GPU Worker는 모델 가중치를 적재하고 실제 Forward Pass를 수행함.

그림에서 Model Executor가 Engine Core 내부에 표현된 것은 논리적 구조로는 이해할 수 있음. 다만 실제 프로세스 구조에서는 Engine Core가 Model Executor를 통해 별도의 GPU Worker 프로세스에 작업을 전달하는 형태로 보는 것이 더 정확함. 일반적인 TP=4 구성에서는 API Server 1개, Engine Core 1개, GPU Worker 4개가 실행될 수 있음.

### 3.1 Scheduler의 역할
Scheduler는 각 실행 단계에서 어떤 요청의 토큰을 몇 개 계산할지 결정하는 역할을 함. 

Scheduler가 확인하는 정보
- Waiting Queue에 대기 중인 요청
- 현재 실행 중인 Running 요청
- 요청별로 이미 계산된 토큰 수
- 요청별로 추가 계산해야 하는 토큰 수
- 현재 실행 단계의 Token Budget
- 사용 가능한 KV Cache Block ([KV Cache Block 구조](../LLM/KV_Cache.md#53-vllm의-kv-cache-block))
- 요청의 우선순위와 완료 상태

vLLM V1의 Unified Scheduler는 Prefill 요청과 Decode 요청을 완전히 분리된 두 종류의 작업으로만 다루지 않음.

각 요청에 대해 이번 실행 단계에서 계산할 토큰 수를 결정하고, 전체 Token Budget 안에서 여러 요청을 하나의 Batch로 구성함.

```md
이번 실행 단계의 예시

Request A: Decode 1 token
Request B: Decode 1 token
Request C: Prefill 256 tokens
Request D: Prefill 128 tokens

전체 Scheduled Tokens
= 1 + 1 + 256 + 128
= 386 tokens
```

### 3.2 Scheduler와 KV Cache Manager
Scheduler가 요청을 실행 대상으로 선택하려면 해당 요청의 토큰을 저장할 KV Cache 공간이 있는지 확인해야 함.

따라서 Scheduler와 KV Cache Manager는 다음과 같이 함께 동작함.
```md
1. Scheduler가 요청 선택
        ↓
2. Prefix Cache에 이미 계산된 Block이 있는지 확인
        ↓
3. 이번 단계에서 계산할 Token 수 결정
        ↓
4. 필요한 KV Cache Slot과 Block 계산
        ↓
5. KV Cache Manager에 Block 할당 요청
        ↓
6. Block을 확보한 요청으로 Batch 구성
        ↓
7. Model Executor에 실행 요청
```

KV Cache Manager는 실제로 다음 기능을 담당함.

- 새로운 토큰을 위한 KV Cache Slot 할당
- 요청별 Block ID 관리
- Prefix Cache에 저장된 Block 조회
- 완료된 요청의 Block 해제
- Prefix Cache Block 저장 및 Eviction

KV Cache 공간이 부족하면 Scheduler가 원하는 모든 요청을 이번 Batch에 포함하지 못할 수 있음. 

```md
필요한 KV Block이 충분함
        ↓
요청을 Running Batch에 포함

필요한 KV Block이 부족함
        ↓
새 요청 대기
또는
기존 요청 Preemption
```

vLLM V1에서는 KV Cache가 부족할 때 기본적으로 Swap보다 Recompute 방식의 Preemption을 사용함.

### 3.3 Scheduler 동작 예시 
Scheduler의 한 번의 반복을 단순화 하면 다음과 같음: 

1. 요청 상태 확인
Waiting Queue
├── Request C
└── Request D

Running Requests
├── Request A
└── Request B

2. Token Budget 분배
max_num_batched_tokens = 512

Request A → 1 token
Request B → 1 token
Request C → 256 tokens
Request D → 254 tokens

3. KV Cache 공간 확인 및 Block 할당
Request A → 기존 Block 사용
Request B → 새 Slot 1개 필요
Request C → Prefix Cache Hit 확인
Request D → Prefill용 Block 할당

4. 실행 Batch 구성 
Scheduled Batch
├── Request A
├── Request B
├── Request C
└── Request D

5. Model Executor 실행 
Scheduler Output
        ↓
GPU Worker
        ↓
Model Forward Pass
        ↓
새 Token 및 KV Cache 생성

6. 요청 상태 갱신

완료된 요청
→ Running 목록에서 제거
→ KV Block 반환 또는 Prefix Cache 유지

완료되지 않은 요청
→ Running 상태 유지

새 요청
→ 여유 공간이 있으면 다음 실행 단계에 포함

위 과정이 모델 서빙 중 반복되며, Engine Core는 요청을 계속 스케줄링 하고 GPU Worker에 작업을 전달하는 반복 루프를 실행

### 3.4 Continuous Batching
Continuous Batching은 여러 요청을 처음부터 하나의 고정된 Batch로 묶어 끝까지 실행하는 방식이 아님.

각 실행 단계가 끝날 때마다 완료된 요청을 제거하고 새로운 요청을 Batch에 추가함.

Iteration 1

Batch
├── Request A
├── Request B
└── Request C

Request A가 종료되면 다음 실행 단계에서는 Request D를 추가할 수 있음. 

Iteration 2

Batch
├── Request B
├── Request C
└── Request D 

이처럼 요청이 모두 끝날 떄까지 고정된 Batch를 유지하지 않고, 실행 단계마다 Batch 구성을 동적으로 변경하는 방식이 Continuous Batching임. 

### 3.5 Chuncked Prefill
일반적인 Prefill은 입력 프롬프트 전체를 처리하여 각 토큰의 K와 V를 계산하는 단계임.

입력 프롬프트가 매우 길면 하나의 Prefill 요청이 한 번의 실행 단계에서 많은 Token Budget과 GPU 연산 시간을 사용할 수 있음. 

Request A: Decode 1 token
Request B: Decode 1 token
Request C: Prefill 8,000 tokens

Request C의 8,000개 입력 토큰을 한 번에 처리하면, 이미 답변을 생성 중인 Request A와 Request B의 다음 Decode 실행이 오랫동안 지연될 수 있음.

긴 Prefill 실행
        ↓
Decode 요청이 다음 실행을 기다림
        ↓
토큰 사이의 간격 증가
        ↓
ITL 및 Tail Latency 증가 가능 

Chunked Prefill은 긴 Prefill을 여러 개의 작은 Token Chunk로 나누어 여러 실행 단계에 걸쳐 처리하는 방식임.

예를 들어 max_num_batched_tokens가 512라면 다음과 같이 스케줄링할 수 있음. 

Iteration 1

Request A: Decode 1 token
Request B: Decode 1 token
Request C: Prefill 510 tokens

전체 Scheduled Tokens
= 1 + 1 + 510
= 512 tokens

다음 실행 단계에서도 Decode 요청을 처리하면서 Request C의 다음 Prefill Chunk를 함께 실행함. 

Iteration 2

Request A: Decode 1 token
Request B: Decode 1 token
Request C: Prefill 다음 510 tokens

이를 반복하여 Request C의 전체 입력을 처리함.
Request C Prefill

8,000 tokens
    ↓
Chunk 1
Chunk 2
Chunk 3
...
마지막 Chunk
    ↓
Prefill 완료
    ↓
Decode 단계 시작 

vLLM Scheduler는 각 실행 단계의 남은 max_num_batched_tokens를 기준으로 Prefill 요청에서 이번에 처리할 토큰 수를 제한할 수 있음. 따라서 Chunked Prefill은 Tokenizer가 입력 문장을 여러 문서로 분리하는 기능이 아니라, Scheduler가 하나의 긴 Prefill 연산을 여러 실행 단계로 분할하는 기능임. 

### 3.6 Continuous Batching 과 Chuncked Prefill
Continuous Batching은 실행 단계마다 Batch에 포함할 요청을 변경하는 방식이고, Chunked Prefill은 긴 Prefill 요청이 한 번의 Batch에서 차지하는 토큰 수를 제한 하는 방식임. 

두 기능이 함께 적용되면 다음과 같이 Decode와 Prefill을 같은 Batch에서 처리할 수 있음. 
Scheduled Batch
├── Request A: Decode
├── Request B: Decode
└── Request C: Chunked Prefill 

 따라서 하나의 긴 Prefill 요청이 GPU를 장시간 독점하는 현상을 줄이고, 진행 중인 Decode 요청의 응답 흐름을 유지할 수 있음. 

 각 Prefill Chunk가 처리되면 해당 구간에서 계산된 K와 V가 Request C의 KV Cache에 순차적으로 추가됨. 
 Chunk 1 처리
→ Chunk 1의 K, V 저장

Chunk 2 처리
→ Chunk 2의 K, V 추가

Chunk 3 처리
→ Chunk 3의 K, V 추가

### 3.7 성능상 Trade-off
Chunk 크기는 TTFT, ITL 및 처리량 사이의 균형에 영향을 줌. 

작은 Token Budget
→ Decode 요청을 자주 실행하기 쉬움
→ ITL 개선에 유리할 수 있음
→ 긴 Prefill 완료가 늦어져 TTFT가 증가할 수 있음

큰 Token Budget
→ Prefill을 더 빠르게 완료하기 쉬움
→ TTFT 및 Prefill 처리량에 유리할 수 있음
→ Decode가 Prefill 연산의 영향을 더 크게 받을 수 있음

따라서 max_num_batched_tokens는 워크로드에 맞게 조정해야 함. vLLM 공식 문서도 작은 값은 ITL에, 큰 값은 TTFT와 Prefill 처리량에 상대적으로 유리함.
