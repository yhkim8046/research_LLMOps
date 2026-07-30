# 소개

이 글은 LLMOps 환경을 이해하기 위해 필요한 GPU 인프라, LLM 서빙 엔진, KV Cache 등 다양한 계층적 요소를 정리함.

---

## 전체 학습 경로

LLMOps를 구성하는 요소는 계층적으로 연결됨. 아래 순서대로 읽으면 각 문서가 이전 개념을 기반으로 확장되는 구조임.

```text
[1단계] GPU 인프라 기초
        GPU → NVIDIA Driver → CUDA → PyTorch → VRAM
        └─ 모델이 GPU에서 실행되기 위한 계층 구조, 버전 호환성, 배포 확인 항목

                 ↓ (GPU 메모리 구성: Weights / Activations / KV Cache)

[2단계] LLM 서빙의 메모리 문제
        KV Cache가 무엇인지, 왜 문제인지, 어떻게 최적화하는지
        └─ Attention(Q/K/V), 토큰당 KV Cache 크기, MHA/GQA/MQA, PagedAttention

                 ↓ (KV Cache를 효율적으로 관리 → 동시 처리량 향상)

[3단계] LLM 추론·서빙 엔진
        vLLM이 KV Cache를 어떻게 스케줄링하고 처리량을 높이는지
        └─ Prefill/Decode, Scheduler, Continuous Batching, Chunked Prefill
```

---

## 디렉토리 구조

```text
MLOps_Research/
├── README.md                              # 전체 학습 경로 및 문서 간 연결 구조
│
├── GPU_Infra/
│   └── GPU_CUDA_PyTorch_Basics.md         # [1단계] GPU/CUDA/PyTorch 계층 구조, VRAM, 배포 항목
│
├── LLM/
│   ├── KV_Cache.md                        # [2단계] Attention, KV Cache 크기, PagedAttention
│   └── vLLM.md                            # [3단계] 서빙 엔진, 스케줄링, 배칭 전략
```

> Vision 디렉토리는 현재 계획 없음으로 제거함. 필요 시 별도 추가 예정.

---

## 핵심 개념 연결 맵

각 문서가 다루는 핵심 개념과 문서 간 연결 관계를 한눈에 보여줌. 겹치는 개념은 반복 작성 대신 링크로 연결되도록 의도함.

| 개념 | 기준 문서 | 관련 문서 | 설명 |
|---|---|---|---|
| **VRAM / GPU 메모리 구성** | `GPU_Infra` §10, §11 | `LLM/KV_Cache` §3 | GPU 메모리를 Weights / Activations / KV Cache로 분할하는 기준 |
| **Attention (Q/K/V)** | `LLM/KV_Cache` §2 | — | KV Cache 크기를 결정하는 핵심 연산 구조 |
| **Attention 구조 (MHA/GQA/MQA)** | `LLM/KV_Cache` §2.4 | `LLM/vLLM` | KV Cache 크기와 서빙 throughput에 직접 영향 |
| **KV Cache** | `LLM/KV_Cache` | `LLM/vLLM` 전반 | vLLM의 모든 최적화가 KV Cache 관리에서 출발 |
| **PagedAttention** | `LLM/KV_Cache` §5 | `LLM/vLLM` §3.2 | KV Cache 단편화 해결 → vLLM의 핵심 기술 |
| **Scheduler / KV Cache Manager** | `LLM/vLLM` §3.1–§3.3 | `LLM/KV_Cache` §3.2 | KV Cache Pool을 기반으로 요청을 스케줄링 |
| **Continuous Batching** | `LLM/vLLM` §3.4 | — | ML 일반의 static batching과 구별되는 LLM 서빙 전략 |
| **Chunked Prefill** | `LLM/vLLM` §3.5 | — | Prefill과 Decode의 GPU 자원 경합을 조절하는 전략 |
| **CUDA / 버전 호환성** | `GPU_Infra` §5–8 | `LLM/KV_Cache` §3.1 | LLM 서빙에서는 VRAM 구성만 참조, 호환성은 GPU_Infra에서 정의 |
| **용어 정의** | `GLOSSARY.md` | 전체 문서 | 핵심 용어 30+ 개, 정의 + 문서 링크 통합 관리 |

---

## 용어집

전체 문서에서 공통으로 쓰이는 핵심 용어(30개 이상)를 **[GLOSSARY.md](GLOSSARY.md)** 에서 한눈에 확인 가능함. 용어별 정의 1~2문장 + 해당 문서 섹션 링크 포함.

---

## 문서 읽기 순서 요약

1. **`GPU_Infra/GPU_CUDA_PyTorch_Basics.md`**
   - 모델이 GPU에서 실행되는 계층 구조(Model → PyTorch → CUDA → Driver → GPU → VRAM)
   - 버전 호환성, 배포 시 확인 항목

2. **`LLM/KV_Cache.md`**
   - LLM 추론에서 KV Cache가 필요한 이유
   - Attention 연산과 토큰당 KV Cache 크기 계산
   - MHA / GQA / MQA 구조 비교
   - PagedAttention으로 단편화 문제를 해결하는 방식

3. **`LLM/vLLM.md`**
   - LLM 답변 생성 과정(Prefill / Decode)과 핵심 지표(TTFT, ITL, TPS)
   - vLLM 구조: Scheduler와 KV Cache Manager
   - Continuous Batching, Chunked Prefill, 성능 Trade-off
