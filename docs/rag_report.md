# Part D — Policy Retrieval and RAG

## Document chunking

- Section chunks: 12
- Fixed-size chunks: 10
- Fixed chunk size: 200 characters
- Embedding dimension: 384

### Mid-word boundary examples

- `issing items may rec | eive a partial refun`
- ` Quality  Food quali | ty complaints should`
- `nsation  Compensatio | n must follow the ap`

Section-based chunking preserves policy IDs and complete policy meaning.

Fixed-size chunking can split words, sentences and policy boundaries.

## Cosine similarity verification

- Pairs tested: 30
- Maximum absolute difference: 0.0000001105
- Tolerance: 1e-6
- Result: Passed

## Retrieval evaluation

| Method | Hit@1 | Hit@3 |
|---|---:|---:|
| Section semantic | 1.0000 | 1.0000 |
| Fixed-size semantic | 0.7500 | 1.0000 |
| Keyword baseline | 0.9167 | 1.0000 |

### Question-level results

| Method | Question | Expected | Retrieved | Hit@1 | Hit@3 |
|---|---|---|---|---|---|
| Section semantic | My order is past the promised ETA. | P01 | P01, P02, P05 | 1 | 1 |
| Section semantic | One of my ordered items is missing. | P02 | P02, P03, P01 | 1 | 1 |
| Section semantic | The restaurant sent the wrong dish. | P03 | P03, P04, P10 | 1 | 1 |
| Section semantic | The food quality was poor. What evidence is needed? | P04 | P04, P03, P02 | 1 | 1 |
| Section semantic | Money was deducted but my order failed. | P05 | P05, P03, P02 | 1 | 1 |
| Section semantic | Can I cancel after preparation has started? | P06 | P06, P07, P05 | 1 | 1 |
| Section semantic | How will my approved refund be returned? | P07 | P07, P12, P02 | 1 | 1 |
| Section semantic | Can an agent promise compensation immediately? | P08 | P08, P01, P05 | 1 | 1 |
| Section semantic | What determines my membership benefits? | P09 | P09, P08, P01 | 1 | 1 |
| Section semantic | How are delivery partner complaints investigated? | P10 | P10, P04, P11 | 1 | 1 |
| Section semantic | Who handles unresolved customer disputes? | P11 | P11, P10, P03 | 1 | 1 |
| Section semantic | How are suspicious repeated refund requests handled? | P12 | P12, P07, P02 | 1 | 1 |
| Fixed-size semantic | My order is past the promised ETA. | P01 | F002, F005, F001 | 1 | 1 |
| Fixed-size semantic | One of my ordered items is missing. | P02 | F002, F003, F004 | 1 | 1 |
| Fixed-size semantic | The restaurant sent the wrong dish. | P03 | F003, F004, F002 | 1 | 1 |
| Fixed-size semantic | The food quality was poor. What evidence is needed? | P04 | F003, F004, F002 | 1 | 1 |
| Fixed-size semantic | Money was deducted but my order failed. | P05 | F004, F005, F002 | 1 | 1 |
| Fixed-size semantic | Can I cancel after preparation has started? | P06 | F005, F006, F003 | 1 | 1 |
| Fixed-size semantic | How will my approved refund be returned? | P07 | F006, F005, F003 | 1 | 1 |
| Fixed-size semantic | Can an agent promise compensation immediately? | P08 | F002, F007, F006 | 0 | 1 |
| Fixed-size semantic | What determines my membership benefits? | P09 | F007, F008, F001 | 1 | 1 |
| Fixed-size semantic | How are delivery partner complaints investigated? | P10 | F004, F008, F010 | 0 | 1 |
| Fixed-size semantic | Who handles unresolved customer disputes? | P11 | F004, F009, F003 | 0 | 1 |
| Fixed-size semantic | How are suspicious repeated refund requests handled? | P12 | F009, F010, F005 | 1 | 1 |
| Keyword baseline | My order is past the promised ETA. | P01 | P01, P05, P02 | 1 | 1 |
| Keyword baseline | One of my ordered items is missing. | P02 | P02, P03, P05 | 1 | 1 |
| Keyword baseline | The restaurant sent the wrong dish. | P03 | P03, P01, P02 | 1 | 1 |
| Keyword baseline | The food quality was poor. What evidence is needed? | P04 | P04, P05, P01 | 1 | 1 |
| Keyword baseline | Money was deducted but my order failed. | P05 | P05, P01, P02 | 1 | 1 |
| Keyword baseline | Can I cancel after preparation has started? | P06 | P06, P01, P02 | 1 | 1 |
| Keyword baseline | How will my approved refund be returned? | P07 | P07, P03, P05 | 1 | 1 |
| Keyword baseline | Can an agent promise compensation immediately? | P08 | P01, P08, P04 | 0 | 1 |
| Keyword baseline | What determines my membership benefits? | P09 | P09, P01, P02 | 1 | 1 |
| Keyword baseline | How are delivery partner complaints investigated? | P10 | P10, P01, P03 | 1 | 1 |
| Keyword baseline | Who handles unresolved customer disputes? | P11 | P11, P08, P09 | 1 | 1 |
| Keyword baseline | How are suspicious repeated refund requests handled? | P12 | P12, P07, P02 | 1 | 1 |

## Relevance score analysis

| Question | Expected | Retrieved | Score |
|---|---|---|---:|
| My order is past the promised ETA. | P01 | P01 | 0.5235 |
| One of my ordered items is missing. | P02 | P02 | 0.6230 |
| The restaurant sent the wrong dish. | P03 | P03 | 0.6644 |
| The food quality was poor. What evidence is needed? | P04 | P04 | 0.5509 |
| Money was deducted but my order failed. | P05 | P05 | 0.6350 |
| Can I cancel after preparation has started? | P06 | P06 | 0.6272 |
| How will my approved refund be returned? | P07 | P07 | 0.6710 |
| Can an agent promise compensation immediately? | P08 | P08 | 0.6537 |
| What determines my membership benefits? | P09 | P09 | 0.7112 |
| How are delivery partner complaints investigated? | P10 | P10 | 0.7644 |
| Who handles unresolved customer disputes? | P11 | P11 | 0.4980 |
| How are suspicious repeated refund requests handled? | P12 | P12 | 0.7443 |
| Who invented the telephone? | Out of scope | P03 | 0.0312 |
| How do I solve a quadratic equation? | Out of scope | P03 | 0.0429 |
| What is the capital of Japan? | Out of scope | P06 | -0.0198 |

## Limitations

The policy document and evaluation questions are synthetic.

The small evaluation set does not establish production-level retrieval reliability.

Fixed-size chunks are labelled with every policy section they overlap.

## RAG versus fine-tuning

- Customer-care policies may change frequently.
- RAG allows policy documents to be updated directly.
- Updated documents can be embedded and re-indexed.
- The embedding model need not be retrained.
- Retrieved policy IDs provide traceable evidence.
- Fine-tuning does not guarantee factual policy recall.
- Refund-risk prediction is better suited to the trained Part B classifier.
- RAG and trained predictive models therefore serve complementary purposes.