# So sánh Đối kháng A/B trên 40 Câu Thi Đấu AI4Industry 2026

- **Cùng hệ thống Retrieval**: `AITeamVN/Vietnamese_Embedding_v2` + BM25 + `AITeamVN/Vietnamese_Reranker` (**Retrieval Recall: 100.0%**)
- **GPU chạy thí nghiệm**: `Tesla T4` (14.56 GB VRAM)

## 1. Bảng Tổng Kết Đối Đầu

| Chỉ số | `Qwen/Qwen3-4B-Instruct-2507` | `Qwen/Qwen3.5-4B` |
| :--- | :---: | :---: |
| **Số câu đúng (Accuracy)** | **34/40 (85.0%)** | **34/40 (85.0%)** |
| **Độ chính xác chạy (Precision)** | `float16` | `float16` |
| **Python Sandbox chạy thành công** | `11/11` | `11/11` |
| **Lỗi parse JSON / Fallback** | `5` | `6` |
| **Độ trễ LLM trung bình** | `49471.9 ms` | `34509.4 ms` |
| **Độ trễ E2E (Avg / P95 / Max)** | `50109.8 / 85404.2 / 87909.8 ms` | `35148.3 / 53870.5 / 137515.8 ms` |
| **Peak VRAM (GPU 0)** | `12.52 GB` | `9.38 GB` |

## 2. Accuracy Theo Từng Dạng Câu Hỏi

| Dạng câu hỏi | `Qwen/Qwen3-4B-Instruct-2507` | `Qwen/Qwen3.5-4B` |
| :--- | :---: | :---: |
| `Calculation` | 9/10 (90.0%) | 9/10 (90.0%) |
| `Lookup_Concept` | 5/6 (83.3%) | 6/6 (100.0%) |
| `Lookup_Figure` | 1/1 (100.0%) | 1/1 (100.0%) |
| `Lookup_Spec` | 3/3 (100.0%) | 3/3 (100.0%) |
| `Lookup_Table` | 4/5 (80.0%) | 4/5 (80.0%) |
| `Lookup_VocabMismatch` | 1/1 (100.0%) | 1/1 (100.0%) |
| `MultiEntity_Compare` | 4/4 (100.0%) | 3/4 (75.0%) |
| `MultiSelect` | 3/4 (75.0%) | 3/4 (75.0%) |
| `Negation_Trap` | 2/4 (50.0%) | 2/4 (50.0%) |
| `TrueFalse` | 2/2 (100.0%) | 2/2 (100.0%) |

## 3. Khác Biệt Chi Tiết Từng Câu

### `Qwen/Qwen3-4B-Instruct-2507` ĐÚNG nhưng `Qwen/Qwen3.5-4B` SAI (2 câu)
- **Q02_rs485_compare** (`MultiEntity_Compare`): Exp=`C` | M1=`C` ✅ vs M2=`A` ❌
- **Q08_calc_crc** (`Calculation`): Exp=`C` | M1=`C` ✅ vs M2=`A` ❌

### `Qwen/Qwen3.5-4B` ĐÚNG nhưng `Qwen/Qwen3-4B-Instruct-2507` SAI (2 câu)
- **Q19_calc_mtbf** (`Calculation`): Exp=`B` | M1=`D` ❌ vs M2=`B` ✅
- **Q27_ch4_can_priority** (`Lookup_Concept`): Exp=`B` | M1=`C` ❌ vs M2=`B` ✅

### Cả 2 model ĐỀU SAI (4 câu — cần tối ưu Prompt/Retrieval)
- **Q06_profibus_negation** (`Negation_Trap`): Exp=`C` | M1=`A` | M2=`D` | PageHit=`True`
- **Q23_ch2_mbp_fde_stations** (`Lookup_Table`): Exp=`C` | M1=`A` | M2=`A` | PageHit=`True`
- **Q34_neg_rs485_vs_rs422** (`Negation_Trap`): Exp=`D` | M1=`A` | M2=`A` | PageHit=`True`
- **Q37_multiselect_can_family** (`MultiSelect`): Exp=`['A', 'B', 'C']` | M1=`['A']` | M2=`['B']` | PageHit=`True`

## 4. Kết luận đề xuất
Model thắng cuộc trên bộ 40 câu: **`Qwen/Qwen3.5-4B`** (34/40 = **85.0%**, E2E trung bình `35148.3 ms`).
