전체 문장을 `~함` 문체로 통일하고, 개념상 부정확했던 부분을 바로잡아 순서도 재구성함.

# KV Cache

> 사전 지식: [GPU_Infra/GPU_CUDA_PyTorch_Basics.md#vram---gpu-메모리-구성](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#vram---gpu-메모리-구성) (GPU 메모리 구성)

> 이 문서는 일반적인 Decoder-only Transformer의 Causal Full Attention을 기준으로 설명함.
> Sliding Window Attention, MLA(Multi-head Latent Attention), Cross Attention, Prefix Cache 공유, KV Cache 양자화 등 다른 구조와 최적화가 적용된 모델은 계산 방식이 달라질 수 있음.

## 1. KV Cache가 필요한 이유

### 1.1 LLM의 Auto-regressive 생성 방식

LLM은 출력 문장 전체를 한 번에 생성하지 않음.

입력 프롬프트는 **Prefill 단계**에서 여러 토큰을 병렬로 처리할 수 있지만, 출력 토큰은 **Decode 단계**에서 이전까지 생성된 토큰을 바탕으로 하나씩 순차적으로 생성함.

예를 들어 다음과 같은 요청이 있다고 가정함.

```text
입력: Kubernetes에서

출력 1: Pod
출력 2: 가
출력 3: Pending
출력 4: 인
출력 5: 이유는
...
```

`Pending`을 생성하려면 모델은 다음 문맥을 참고해야 함.

```text
Kubernetes에서
Pod
가
```

이후 `인`을 생성할 때는 다음 문맥을 참고함.

```text
Kubernetes에서
Pod
가
Pending
```

즉, 출력 토큰이 하나 추가될 때마다 지금까지의 입력 토큰과 출력 토큰을 바탕으로 다음 토큰을 예측함.

### 1.2 KV Cache가 없을 때

Transformer의 각 Attention Layer에서는 토큰의 Hidden State로부터 Query, Key, Value를 계산함.

KV Cache가 없다면 새로운 토큰을 생성할 때마다 이전 토큰 전체를 다시 Forward하여 각 Layer의 Key와 Value를 반복해서 계산해야 함.

```text
첫 번째 출력 생성
Kubernetes에서
→ 이전 토큰의 K, V 계산

두 번째 출력 생성
Kubernetes에서 + Pod
→ 전체 토큰의 K, V 다시 계산

세 번째 출력 생성
Kubernetes에서 + Pod + 가
→ 전체 토큰의 K, V 다시 계산
```

문맥이 길어질수록 이미 처리한 토큰의 K와 V를 반복해서 계산하는 비용이 커짐.

### 1.3 KV Cache를 사용할 때

KV Cache는 이전 토큰에 대해 계산한 Key와 Value를 GPU 메모리에 저장함.

```text
이전에 계산한 K, V
        ↓
KV Cache에 저장
        ↓
다음 Decode Step에서 재사용
```

새로운 토큰을 생성할 때는 이전 토큰 전체의 K와 V를 다시 계산하지 않고, 새로 추가된 토큰에 대한 K와 V만 계산하여 KV Cache에 추가함.

```text
기존 토큰의 K, V
→ KV Cache에서 재사용

새로운 토큰의 K, V
→ 새로 계산한 후 KV Cache에 추가
```

Query는 현재 Decode Step에서 어떤 과거 정보가 필요한지를 판단하기 위해 사용되므로, 일반적인 Auto-regressive 추론에서는 과거 Query를 지속적으로 저장하지 않고 과거 Key와 Value를 저장함.

따라서 KV Cache는 반복 연산을 크게 줄여 Auto-regressive Decode 성능을 높이는 핵심 요소임.

다만 KV Cache가 있다고 해서 토큰 생성 비용이 완전히 일정해지는 것은 아님.

Full Attention에서는 새로운 토큰의 Query가 지금까지 저장된 Key들과 Attention Score를 계산하고, 관련된 Value를 읽어야 함.

```text
현재 Query
    ↓
과거 모든 Key와 비교
    ↓
Attention Weight 계산
    ↓
과거 Value를 가중 합산
```

따라서 Sequence가 길어질수록 다음 항목도 증가함.

* 읽어야 하는 KV Cache 데이터
* Attention Score 계산량
* GPU 메모리 대역폭 사용량
* 토큰당 Decode 지연

KV Cache는 이전 토큰의 K와 V를 다시 만드는 연산을 제거하지만, 저장된 K와 V를 읽고 Attention을 계산하는 비용까지 제거하지는 않음.

---

## 2. Attention과 KV Cache 크기

### 2.1 Query, Key, Value

Transformer의 각 Attention Layer는 토큰의 Hidden State를 다음 세 가지 벡터로 변환함.

```text
Q = Query
K = Key
V = Value
```

각 벡터의 역할을 단순화하면 다음과 같음.

* **Query**: 현재 토큰이 어떤 정보를 찾고 있는가
* **Key**: 각 토큰이 어떤 정보를 가지고 있는가
* **Value**: 해당 토큰에서 실제로 가져올 정보는 무엇인가

Scaled Dot-Product Attention은 다음과 같이 계산함.

```text
Attention(Q, K, V)
= softmax(QKᵀ / √dₖ) V
```

계산 과정은 다음과 같음.

```text
1. Query와 Key의 유사도 계산
2. √dₖ로 나누어 값의 크기 조정
3. Softmax로 Attention Weight 계산
4. Attention Weight에 따라 Value를 가중 합산
```

### 2.2 Attention의 동작 예시

다음 문장을 예시로 사용함.

```text
철수는 사과를 샀다. 그는 그것을 먹었다.
```

설명을 단순화하면, `그것`에 해당하는 표현을 처리할 때 현재 Query가 앞선 표현들의 Key와 비교됨.

```text
'그것'에 해당하는 Query
          ↓
철수의 Key
사과의 Key       ← 문맥상 높은 관련성을 가질 수 있음
샀다의 Key
그의 Key
```

문맥상 `사과`와 관련된 Attention Weight가 높게 계산되면, `사과`에 대응하는 Value가 Attention 결과에 더 크게 반영될 수 있음.

```text
Attention Weight가 높은 토큰
        ↓
해당 토큰의 Value가 결과에 크게 반영
```

이는 이해를 위한 단순화된 예시임.

실제 LLM에서는 다음과 같은 차이가 있음.

* 하나의 단어가 여러 토큰으로 나뉠 수 있음
* Attention Head마다 서로 다른 관계를 학습함
* 여러 Layer를 거치면서 정보가 조합됨
* Attention Weight가 하나의 토큰에만 집중된다고 보장할 수 없음

### 2.3 토큰당 KV Cache 크기 계산

일반적인 Dense Full Attention 모델에서 토큰 하나가 사용하는 KV Cache의 이론적 크기는 다음과 같이 계산할 수 있음.

```text
토큰당 KV Cache 크기
= 2
× Transformer Layer 수
× KV Head 수
× Head Dimension
× KV Cache 데이터 타입 크기
```

각 요소의 의미는 다음과 같음.

```text
2                    = Key와 Value
Transformer Layer 수 = KV Cache를 저장하는 Attention Layer 수
KV Head 수            = num_key_value_heads
Head Dimension        = 각 KV Head의 차원
데이터 타입 크기       = BF16, FP16, FP8 등의 바이트 수
```

다음과 같은 모델을 가정함.

```text
Layer 수       = 32
KV Head 수     = 8
Head Dimension = 128
KV Cache dtype = BF16, 2 bytes
```

토큰 하나의 KV Cache 크기는 다음과 같음.

```text
2 × 32 × 8 × 128 × 2 bytes
= 131,072 bytes
= 128 KiB
```

한 요청이 입력과 출력을 합쳐 총 8,192토큰의 Sequence를 유지한다면 다음과 같음.

```text
128 KiB × 8,192
= 1,073,741,824 bytes
= 1 GiB
```

따라서 해당 요청 하나의 이론적 KV Cache 크기는 약 1GiB임.

동일한 크기의 요청 50개가 동시에 실행된다면 다음과 같음.

```text
1 GiB × 50 requests
= 50 GiB
```

즉, 50개 요청이 각각 8,192토큰의 KV Cache를 동시에 유지한다면 전체 Logical KV Cache 크기는 이론적으로 약 50GiB까지 증가할 수 있음.

보다 일반적으로 전체 KV Cache 사용량은 다음과 같이 계산할 수 있음.

```text
전체 KV Cache 크기
= 토큰당 KV Cache 크기
× 현재 Cache에 저장된 전체 토큰 수
```

각 요청의 길이가 다르다면 다음과 같이 계산함.

```text
전체 Cache 토큰 수
= Request 1의 토큰 수
+ Request 2의 토큰 수
+ ...
+ Request N의 토큰 수
```

위 계산은 모델 전체의 이론적 Logical KV Cache 크기를 의미함.

실제 GPU별 사용량은 다음 요소에 따라 달라질 수 있음.

* Tensor Parallel 및 Pipeline Parallel 구성
* KV Head의 GPU별 분할 또는 복제 방식
* KV Cache Block 크기와 마지막 Block의 미사용 공간
* Prefix Cache 공유 여부
* Sliding Window Attention 적용 여부
* KV Cache 데이터 타입 및 양자화
* Hybrid Attention 또는 MLA 구조
* 추론 엔진의 메모리 정렬 및 관리 오버헤드

### 2.4 Attention 구조에 따른 KV Cache 크기 차이

KV Cache 크기는 Query Head 수보다 실제로 저장되는 Key와 Value의 Head 수인 `num_key_value_heads`의 직접적인 영향을 받음.

Hugging Face 계열 모델 설정에서는 일반적으로 다음과 같이 구분할 수 있음.

```text
num_key_value_heads = num_attention_heads
→ MHA

1 < num_key_value_heads < num_attention_heads
→ GQA

num_key_value_heads = 1
→ MQA
```

MHA, GQA, MQA는 Query Head가 Key와 Value Head를 공유하는 방법이 다름. GQA는 MHA와 MQA 사이의 중간 구조이며, MQA는 모든 Query Head가 하나의 Key Head와 Value Head를 공유함. ([arXiv][1])

#### MHA: Multi-Head Attention

MHA에서는 각 Query Head가 독립적인 Key Head와 Value Head를 사용함.

```text
num_attention_heads = 32
num_key_value_heads = 32
```

구조를 단순화하면 다음과 같음.

```text
Q1  → K1,  V1
Q2  → K2,  V2
Q3  → K3,  V3
...
Q32 → K32, V32
```

Query Head 수와 KV Head 수가 같으므로 MHA, GQA, MQA 중 KV Cache 사용량이 가장 큼.

각 Head가 독립적인 Query, Key, Value 표현을 사용할 수 있다는 장점이 있지만, 긴 Context나 많은 동시 요청을 처리할 때 KV Cache의 메모리 사용량과 메모리 대역폭 부담이 커짐.

#### GQA: Grouped-Query Attention

GQA에서는 여러 Query Head를 그룹으로 나누고, 각 그룹이 하나의 Key Head와 Value Head를 공유함.

```text
num_attention_heads = 32
num_key_value_heads = 8
```

이 경우 Query Head 4개가 하나의 KV Head를 공유함.

```text
Q1  ~ Q4  → K1, V1
Q5  ~ Q8  → K2, V2
...
Q29 ~ Q32 → K8, V8
```

동일한 Layer 수, Head Dimension, Sequence 길이, KV Cache dtype을 사용하는 MHA 모델과 비교하면 KV Head 수가 32개에서 8개로 감소함.

```text
GQA의 상대적 KV Cache 크기
= 8 KV Heads / 32 KV Heads
= 1/4
```

따라서 해당 조건에서는 GQA의 KV Cache가 MHA의 약 4분의 1이 됨.

GQA는 여러 Query Head를 유지하면서 KV Head 수를 줄여 MHA의 표현 능력과 MQA의 추론 효율 사이의 균형을 추구하는 구조임.

#### MQA: Multi-Query Attention

MQA에서는 모든 Query Head가 하나의 Key Head와 Value Head를 공유함.

```text
num_attention_heads = 32
num_key_value_heads = 1
```

구조를 단순화하면 다음과 같음.

```text
Q1  ─┐
Q2  ─┤
Q3  ─┤
...  ├→ K1, V1
Q32 ─┘
```

동일한 조건의 MHA 모델과 비교하면 KV Head 수가 32개에서 1개로 감소함.

```text
MQA의 상대적 KV Cache 크기
= 1 KV Head / 32 KV Heads
= 1/32
```

따라서 해당 조건에서는 MQA의 KV Cache가 MHA의 약 32분의 1이 될 수 있음.

MQA는 KV Cache 크기와 Decode 과정의 메모리 대역폭 사용량을 크게 줄일 수 있음.

다만 모든 Query Head가 동일한 Key와 Value를 공유하므로, 모델의 표현 능력과 품질에 영향을 줄 가능성이 있음. 실제 품질 차이는 모델 구조, 학습 방법, 모델 규모 및 데이터에 따라 달라지므로 MQA가 항상 낮은 품질을 보인다고 단정할 수는 없음.

#### Attention 구조 비교

| 구조  | Query Head 수 | KV Head 수 | KV 공유 방식               | 상대적 KV Cache 크기 |
| --- | -----------: | --------: | ---------------------- | --------------: |
| MHA |           32 |        32 | Head별 독립적인 K, V 사용     |               1 |
| GQA |           32 |         8 | Query Head 4개당 K, V 공유 |             1/4 |
| MQA |           32 |         1 | 모든 Query Head가 K, V 공유 |            1/32 |

앞에서 계산한 KV Head 8개의 GQA 모델이 요청당 1GiB를 사용한다고 가정하면, 나머지 조건이 동일할 때 다음과 같이 비교할 수 있음.

```text
GQA, KV Head 8개
= 요청당 약 1 GiB

MHA, KV Head 32개
= 1 GiB × 32 / 8
= 요청당 약 4 GiB

MQA, KV Head 1개
= 1 GiB × 1 / 8
= 요청당 약 128 MiB
```

따라서 모델의 전체 파라미터 수가 비슷하더라도 `num_key_value_heads`가 다르면 요청당 KV Cache 사용량과 동시에 수용할 수 있는 토큰 수가 크게 달라질 수 있음.

---

## 3. KV Cache 최적화 필요성

### 3.1 LLM 서빙의 GPU 메모리 구성

GPU 메모리 전체 구성(Weights / KV Cache / Activations / Communication 등)은 **[GPU_Infra/GPU_CUDA_PyTorch_Basics.md#vram---gpu-메모리-구성](../GPU_Infra/GPU_CUDA_PyTorch_Basics.md#vram---gpu-메모리-구성)** 문서에서 정리함. 여기서는 KV Cache 관련 핵심만 다룸.

Model Weights는 모델을 GPU에 적재한 이후 크기가 비교적 고정적임.

```text
요청이 사용하는 KV Cache
∝ 요청의 현재 Sequence 길이
× Transformer Layer 수
× KV Head 수
× Head Dimension
× KV Cache dtype 크기
```

여러 요청이 동시에 실행될 경우에는 각 요청이 사용하는 Cache 토큰 수를 합산해야 함.

```text
전체 KV Cache 사용량
∝ 모든 실행 요청이 유지하는 전체 토큰 수
```

### 3.2 vLLM의 KV Cache Pool

vLLM은 일반적으로 서버 초기화 과정에서 모델 및 Peak Memory 사용량을 Profiling한 후, 남은 GPU 메모리를 바탕으로 KV Cache에 사용할 수 있는 메모리를 계산함.

KV Cache 크기는 `gpu_memory_utilization`을 통해 자동으로 결정하거나 `kv_cache_memory_bytes`로 직접 지정할 수 있음. ([vLLM][2])

따라서 vLLM 서빙 중에는 KV Cache 전체 공간이 요청마다 무제한으로 계속 확장되는 것이 아님.

```text
서버 시작
    ↓
KV Cache Pool 확보
    ↓
요청에 필요한 KV Block 할당
    ↓
Sequence 증가에 따라 추가 Block 할당
    ↓
요청 종료 후 Block 반환
```

즉, 다음 두 개념을 구분해야 함.

```text
KV Cache 확보 용량
= vLLM이 GPU에 준비한 전체 KV Cache Pool 크기
= 서버 실행 중 비교적 고정적임

KV Cache 실제 사용량
= 실행 중인 요청에 할당된 KV Block의 양
= 요청 수와 토큰 수에 따라 동적으로 변함
```

### 3.3 KV Cache와 동시 처리량

KV Cache는 vLLM에서 동시에 수용할 수 있는 요청 수와 전체 토큰 수를 제한하는 주요 자원 중 하나임.

KV Cache가 주요 병목인 상황에서는 다음 관계가 성립할 수 있음.

```text
사용 가능한 GPU 메모리가 많음
        ↓
더 큰 KV Cache Pool 확보 가능
        ↓
더 많은 토큰과 요청을 동시에 수용 가능
        ↓
더 큰 Continuous Batch 구성 가능
        ↓
전체 처리량 증가 가능
```

다만 KV Cache가 증가한다고 해서 처리량이 항상 비례하여 증가하는 것은 아님.

실제 성능은 다음 요소의 영향도 받음.

* GPU 연산 성능
* GPU 메모리 대역폭
* 입력 및 출력 토큰 길이
* Prefill과 Decode의 비율
* `max_num_seqs`
* `max_num_batched_tokens`
* Tensor Parallel 및 Pipeline Parallel 통신
* 모델 구조와 Attention Kernel
* 요청 도착 패턴

이미 GPU 연산이나 메모리 대역폭이 포화된 상태라면 KV Cache 공간을 늘려도 처리량 증가가 제한될 수 있음.

### 3.4 KV Cache가 부족할 때 발생하는 현상

KV Cache 공간이 부족하면 다음 현상이 발생할 수 있음.

* 새로운 요청의 대기 시간 증가
* 실행 중인 요청의 Preemption 발생
* 선점된 요청의 KV Cache 재계산
* TTFT 증가
* End-to-End Latency 증가
* 전체 처리량 감소
* P95 및 P99 지연 증가

vLLM은 KV Cache 공간이 부족할 때 실행 중인 요청을 선점하여 공간을 확보할 수 있으며, 선점된 요청은 충분한 공간이 생긴 후 다시 계산될 수 있음. 이러한 Preemption과 Recompute는 End-to-End Latency에 부정적인 영향을 줄 수 있음. ([vLLM][3])

따라서 LLM 서빙에서는 KV Cache의 이론적 크기뿐만 아니라, 확보한 KV Cache 공간을 얼마나 효율적으로 할당하고 반환하며 재사용하는지도 중요함.

---

## 4. 기존 KV Cache 할당 방식의 한계

PagedAttention 논문에서 지적한 기존 방식의 문제 중 하나는 요청의 최대 Sequence 길이를 기준으로 큰 연속 메모리 영역을 미리 예약하는 방식임.

예를 들어 다음 요청이 들어왔다고 가정함.

```text
현재 입력 프롬프트 = 2,000 tokens
최대 생성 길이     = 8,000 tokens
최대 전체 길이     = 10,000 tokens
```

실제 답변은 500개의 출력 토큰만 생성하고 종료될 수 있음.

```text
실제 사용 토큰
= 입력 2,000
+ 출력 500
= 총 2,500 tokens
```

그러나 최대 전체 길이인 10,000토큰을 기준으로 연속된 KV Cache 공간을 미리 예약한다면 다음과 같은 공간이 사용되지 않을 수 있음.

```text
예약 공간   = 10,000 tokens
실제 사용   =  2,500 tokens
미사용 공간 =  7,500 tokens
```

이러한 방식에는 다음과 같은 문제가 있음.

### 4.1 미래 토큰을 위한 과도한 사전 예약

실제로 생성될지 알 수 없는 출력 토큰의 KV Cache 공간까지 요청 시작 시점에 미리 예약함.

```text
최대 출력 길이: 8,000 tokens
실제 출력 길이:   500 tokens
```

요청이 예상보다 일찍 종료되면 예약된 공간의 상당 부분이 사용되지 않음.

### 4.2 내부 단편화

하나의 요청에 할당된 메모리 영역 내부에 사용되지 않는 공간이 발생하는 현상임.

```text
Request A에 예약된 공간

[■■■■■■□□□□□□]

■ = 실제 사용된 공간
□ = 예약되었지만 사용되지 않은 공간
```

Request A가 해당 공간을 예약하고 있으면, 미사용 영역을 다른 요청이 즉시 사용하지 못할 수 있음.

### 4.3 외부 단편화

전체 여유 메모리의 합은 충분하지만, 여유 공간이 여러 위치에 나뉘어 있어 필요한 크기의 연속 공간을 확보하지 못하는 현상임.

```text
GPU Memory

[사용 중][여유][사용 중][여유][사용 중][여유]
```

각 여유 공간의 합이 새로운 요청에 필요한 메모리보다 크더라도, 충분히 큰 연속 공간이 없다면 요청을 배치하지 못할 수 있음.

이러한 과도한 예약과 단편화는 동시에 처리할 수 있는 Sequence 수와 Batch 크기를 제한하며, 결과적으로 LLM 서빙 처리량을 낮출 수 있음.

PagedAttention 논문은 KV Cache의 동적인 증가와 감소, 메모리 단편화, 중복 저장이 Batch 크기를 제한하는 문제를 지적하고 이를 해결하기 위해 PagedAttention을 제안함. ([arXiv][4])

---

## 5. PagedAttention

### 5.1 기본 개념

vLLM은 KV Cache를 효율적으로 관리하기 위해 PagedAttention을 사용함.

PagedAttention은 운영체제의 가상 메모리와 Paging 방식에서 아이디어를 얻음.

기존 Attention의 수학적 의미를 바꾸는 것이 아니라, 연속된 Sequence의 KV Cache를 비연속적인 물리 메모리 Block에 저장하고 접근할 수 있도록 구성함. ([vLLM][5])

### 5.2 운영체제의 가상 메모리

프로세스는 자신이 사용하는 메모리가 논리적으로 연속되어 있다고 인식함.

```text
Logical Memory

Page 0
Page 1
Page 2
Page 3
```

하지만 실제 물리 메모리에서 각 Page는 서로 떨어진 Frame에 저장될 수 있음.

```text
Physical Memory

Frame 7 ← Page 0
Frame 1 ← Page 1
Frame 9 ← Page 2
Frame 3 ← Page 3
```

Page Table은 Logical Page와 Physical Frame 사이의 매핑을 관리함.

```text
Logical Page
     ↓
Page Table 조회
     ↓
Physical Frame
```

따라서 프로세스는 논리적으로 연속된 메모리를 사용하면서도, 실제 물리 메모리에서는 비연속 공간을 활용할 수 있음.

### 5.3 vLLM의 KV Cache Block

vLLM은 Sequence의 KV Cache를 고정된 수의 토큰을 담는 Logical Block 단위로 관리함.

```text
Logical KV Blocks

Request A
├── Logical Block 0
├── Logical Block 1
└── Logical Block 2
```

각 Logical Block에 대응하는 Physical Block은 GPU 메모리에서 서로 연속되어 있을 필요가 없음.

```text
Physical KV Blocks

Physical Block 7 ← Logical Block 0
Physical Block 1 ← Logical Block 1
Physical Block 3 ← Logical Block 2
```

Block Table은 요청별 Logical Block과 Physical Block의 매핑을 관리함.

```text
Request A Block Table

Logical Block 0 → Physical Block 7
Logical Block 1 → Physical Block 1
Logical Block 2 → Physical Block 3
```

Attention Kernel은 Block Table을 참조하여 서로 떨어져 있는 Physical KV Block을 하나의 논리적으로 연속된 Sequence처럼 처리함.

### 5.4 토큰 생성에 따른 Block 할당

PagedAttention에서는 요청의 최대 생성 길이에 해당하는 KV Cache 공간 전체를 처음부터 요청에 할당하지 않음.

현재 Sequence를 저장하는 데 필요한 Block을 할당하고, Sequence가 증가하여 기존 Block에 빈 Slot이 없어지면 새로운 Block을 추가로 할당함.

현재 Block 상태가 다음과 같다고 가정함.

```text
Block 0 [■■■■]
Block 1 [■■■□]
```

토큰 하나가 추가되면 기존 Block의 남은 Slot을 사용함.

```text
Block 0 [■■■■]
Block 1 [■■■■]
```

다음 토큰이 추가되면 새로운 Physical Block을 할당함.

```text
Block 0 [■■■■]
Block 1 [■■■■]
Block 2 [■□□□]  ← 새로운 Block 할당
```

따라서 미래에 생성될 가능성이 있는 모든 토큰의 공간을 한 번에 예약하지 않고, 실제 Sequence 길이가 증가하는 만큼 Block을 점진적으로 할당할 수 있음.

### 5.5 PagedAttention의 효과

#### 1. 과도한 사전 할당 감소

요청의 최대 생성 길이에 해당하는 메모리를 처음부터 모두 할당하지 않고, 실제 Sequence 길이에 따라 필요한 Block을 할당함.

```text
기존 방식
최대 길이를 기준으로 큰 공간 예약

PagedAttention
현재 필요한 Block을 점진적으로 할당
```

#### 2. 외부 단편화 완화

Logical Block이 GPU 메모리에서 연속적일 필요가 없으므로, 서로 떨어져 있는 빈 Physical Block을 활용할 수 있음.

```text
빈 Block 위치

Physical Block 1
Physical Block 7
Physical Block 12
```

위 Block들이 서로 떨어져 있어도 하나의 요청에 논리적으로 연결하여 사용할 수 있음.

#### 3. 내부 단편화 제한

Block 기반으로 할당하면 메모리 낭비가 주로 각 Sequence의 마지막 Block에서 발생함.

```text
Block 0 [■■■■]
Block 1 [■■■■]
Block 2 [■■□□]
```

앞의 Block은 모두 사용되고 마지막 Block에서만 일부 Slot이 비어 있으므로, 최대 Sequence 길이 전체를 미리 예약하는 방식보다 내부 단편화를 줄일 수 있음.

#### 4. Block 반환 및 재사용

요청이 종료되면 요청이 사용하던 Physical Block을 반환하고 다른 요청에 다시 할당할 수 있음.

```text
Request A 종료
        ↓
Physical Block 반환
        ↓
Free Block Pool에 추가
        ↓
Request B 또는 Request C에 재할당
```

#### 5. 동시 수용 가능한 토큰 수 증가

KV Cache 공간의 할당 낭비가 줄어들면 같은 크기의 KV Cache Pool에서도 더 많은 요청과 토큰을 동시에 수용할 수 있음.

```text
KV Cache 할당 효율 증가
        ↓
동시 수용 가능한 Sequence 증가
        ↓
Continuous Batch 확대 가능
        ↓
GPU 활용률 및 처리량 향상 가능
```

PagedAttention 논문은 이러한 메모리 관리 방식을 통해 KV Cache 낭비를 줄이고 더 큰 Batch를 구성할 수 있다고 설명함. ([arXiv][4])

### 5.6 PagedAttention이 줄이는 것과 줄이지 않는 것

PagedAttention은 모델 구조상 토큰 하나에 필요한 Key와 Value의 데이터 크기 자체를 줄이는 기술은 아님.

```text
토큰당 KV Cache 데이터 크기
= Layer 수
× KV Head 수
× Head Dimension
× dtype 크기
```

이 크기를 직접 줄이는 방법에는 다음과 같은 기술이 있음.

* GQA
* MQA
* KV Cache 양자화
* Sliding Window Attention
* KV Cache 압축
* MLA와 같은 다른 Attention 구조

PagedAttention이 주로 개선하는 것은 **KV Cache의 할당 및 배치 효율**임.

```text
GQA / MQA
→ 토큰당 저장해야 하는 KV 데이터 자체를 줄임

PagedAttention
→ 저장해야 하는 KV 데이터를 Block 단위로 효율적으로 할당함
```

따라서 두 기술은 서로 다른 문제를 해결하며 함께 적용될 수 있음.

### 5.7 핵심 구조 비교

```text
기존 연속 할당 방식

Request A
[──────────────────────── 큰 연속 공간 ────────────────────────]

문제
- 최대 길이 기준의 과도한 예약
- 내부 단편화
- 외부 단편화
```

```text
PagedAttention

Request A Logical Blocks
[Block 0][Block 1][Block 2]

Block Table
Logical 0 → Physical 7
Logical 1 → Physical 1
Logical 2 → Physical 3

실제 GPU Memory
[Physical 1] ... [Physical 3] ... [Physical 7]
```

PagedAttention의 핵심은 다음과 같음.

```text
KV Cache를 고정 크기 Block 단위로 관리
+ Logical Block과 Physical Block 분리
+ 비연속 Physical Block 사용
+ Block Table을 통한 주소 매핑
+ 필요한 만큼 점진적으로 Block 할당
+ 요청 종료 후 Block 반환 및 재사용
```

현대 vLLM의 KV Cache Manager는 Full Attention 외에도 여러 Attention 유형이 혼합된 모델을 처리하도록 발전하고 있으므로 구체적인 Page 크기, Cache Group 및 Layer별 Block 관리 방식은 버전과 모델 구조에 따라 달라질 수 있음. 그러나 Logical KV Block을 Physical Cache Block에 매핑하여 KV Cache를 효율적으로 관리한다는 기본 원리는 유지됨. ([vLLM][6])

---

## 6. 핵심 정리

### KV Cache의 역할

```text
과거 토큰의 Key와 Value 저장
        ↓
다음 Decode Step에서 재사용
        ↓
이전 토큰의 K와 V 재계산 방지
```

### KV Cache 크기를 결정하는 핵심 요소

```text
KV Cache 크기
∝ Cache에 저장된 토큰 수
× Layer 수
× KV Head 수
× Head Dimension
× dtype 크기
```

### Attention 구조의 차이

```text
MHA
Query Head 수 = KV Head 수
→ KV Cache가 가장 큼

GQA
여러 Query Head가 KV Head를 그룹별로 공유
→ KV Cache 감소

MQA
모든 Query Head가 하나의 KV Head를 공유
→ KV Cache가 가장 작음
```

### vLLM의 KV Cache 관리

```text
서버 초기화 시 KV Cache Pool 확보
        ↓
요청별로 KV Block 할당
        ↓
Sequence 증가 시 추가 Block 할당
        ↓
요청 종료 시 Block 반환
```

### PagedAttention의 역할

```text
토큰당 KV 데이터 크기를 줄이는 기술이 아님

KV Cache를 Block 단위로 효율적으로 배치하여
사전 예약과 메모리 단편화를 줄이는 기술임
```

결론적으로 KV Cache는 Auto-regressive LLM 추론의 반복 연산을 줄이는 핵심 기능이지만, 긴 Context와 높은 동시성에서는 상당한 GPU 메모리를 사용함.

GQA와 MQA는 토큰당 KV Cache 크기를 줄이고, PagedAttention은 확보된 KV Cache 메모리를 더 효율적으로 할당하고 재사용함.

이러한 기술을 함께 활용하면 동일한 GPU 메모리에서 더 많은 요청과 토큰을 수용하고, Continuous Batching의 효율과 전체 서빙 처리량을 높일 수 있음.

특히 **PagedAttention이 토큰당 KV Cache 크기를 줄이는 기술은 아니라는 점**, **vLLM의 KV Cache Pool 용량과 실제 사용량은 구분해야 한다는 점**을 명확히 반영함.
