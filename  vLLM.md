# vLLM 

vLLM은 KV Cache를 효율적으로 관리해 더 많은 요청을 동시에 처리하고 GPU 처리량을 높이는 LLM 추론, 서빙 엔진이며 PagedAttention, 동적 배칭, 스케줄링, Prefix Caching 등이 모두 KV Cache와 연결됨
![alt text](image.png)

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


