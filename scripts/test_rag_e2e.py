"""
Bộ kiểm thử End-to-End cho AI4Industry 2026 Offline Hybrid RAG Pipeline.

Gồm 12 câu hỏi thực chiến bám sát giáo trình 'Mạng Truyền Thông Công Nghiệp' (Hoàng Minh Sơn),
phủ toàn bộ các dạng bài thi:
  1. Tra cứu lệch từ vựng (ví dụ chuẩn Slide 5 BTC: 10BASE-T "cáp xoắn cặp" vs "đôi dây xoắn")
  2. So sánh đa chuẩn vật lý (RS-485 vs RS-232 vs RS-422)
  3. Tra cứu bảng gộp xuyên trang (Bảng 4.4 Foundation Fieldbus trang 164–165)
  4. Tra cứu bảng mã hàm (Modbus Function Code 16)
  5. Tra cứu hình vẽ cấu trúc khung (CAN Standard 2.0A)
  6. Bẫy phủ định (KHÔNG đúng về PROFIBUS-DP)
  7. Tính toán Path B — Hiệu suất truyền dữ liệu E = m(1-p)^n / n (tr.69–70)
  8. Tính toán Path B — Phần dư CRC chia đa thức modulo-2 (tr.73–74)
  9. Tính toán Path B — Thời gian chu kỳ bus AS-i khi có 10 bức điện lỗi (tr.210–211)
 10. Tính toán Path B — Nhồi bit HDLC (tr.75)
 11. Chọn nhiều đáp án (Multi-Select — chuẩn dùng MBP IEC 61158-2)
 12. Nhận định Đúng / Sai (True/False — cấu trúc vòng INTERBUS)

Chạy kiểm thử:
    uv run python scripts/test_rag_e2e.py --config configs/rag.yaml
    uv run python scripts/test_rag_e2e.py --config configs/rag_kaggle_qwen35.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.reasoning.rag_pipeline import AI4IndustryRAGPipeline

TEST_CASES: list[dict[str, Any]] = [
    {
        "id": "Q01_slide5_10base_t",
        "category": "Vocab-Mismatch Lookup (Slide 5)",
        "question": "Chuẩn 10BASE-T sử dụng loại cáp nào và chiều dài tối đa của mỗi đoạn cáp là bao nhiêu?",
        "options": {
            "A": "Cáp đồng trục mỏng, 185 m",
            "B": "Cáp xoắn cặp, 100 m",
            "C": "Cáp quang, 2000 m",
            "D": "Cáp đồng trục dày, 500 m",
        },
        "answer_format": "single_choice",
        "expected": "B",
        "expected_pages": [88, 128, 223, 224],
    },
    {
        "id": "Q02_rs485_compare",
        "category": "Multi-Entity Physical Compare",
        "question": "Trong các chuẩn truyền dẫn vật lý nối tiếp, chuẩn nào cho phép nối tối đa 32 trạm (thu/phát) trên một đường truyền hai dây không cần bộ lặp, với khoảng cách tối đa khoảng 1200 m?",
        "options": {
            "A": "RS-232",
            "B": "RS-422",
            "C": "RS-485",
            "D": "10BASE5",
        },
        "answer_format": "single_choice",
        "expected": "C",
        "expected_pages": [90, 91, 92, 93, 94, 95],
    },
    {
        "id": "Q03_table44_ff_merged",
        "category": "Merged Cross-Page Table (Bảng 4.4)",
        "question": "Trong bảng các dịch vụ truyền thông của Foundation Fieldbus (FMS), nhóm dịch vụ nào bao gồm Event Notification, Acknowledge Event Notification và Alter Event Condition Monitoring?",
        "options": {
            "A": "Context Management",
            "B": "Variable Access",
            "C": "Event Management",
            "D": "Domain Management",
        },
        "answer_format": "single_choice",
        "expected": "C",
        "expected_pages": [148, 149, 150, 151],
    },
    {
        "id": "Q04_modbus_fc16",
        "category": "Table Lookup (Modbus)",
        "question": "Trong giao thức Modbus, mã hàm (Function Code) 16 thực hiện chức năng nào sau đây?",
        "options": {
            "A": "Đọc các thanh ghi lưu trữ (Read Holding Registers)",
            "B": "Ghi nhiều thanh ghi (Preset Multiple Registers)",
            "C": "Đọc trạng thái các cuộn dây (Read Coil Status)",
            "D": "Ghi một cuộn dây đơn (Force Single Coil)",
        },
        "answer_format": "single_choice",
        "expected": "B",
        "expected_pages": [184, 185, 186, 187],
    },
    {
        "id": "Q05_can_frame_id",
        "category": "Figure/Frame Lookup (CAN)",
        "question": "Trong cấu trúc khung dữ liệu của chuẩn CAN (Standard CAN 2.0A), phần định danh (Identifier) có độ dài bao nhiêu bit và tổng độ dài ô phân xử (gồm định danh + bit RTR) là bao nhiêu bit?",
        "options": {
            "A": "Định danh 8 bit, ô phân xử 9 bit",
            "B": "Định danh 11 bit, ô phân xử 12 bit",
            "C": "Định danh 29 bit, ô phân xử 30 bit",
            "D": "Định danh 16 bit, ô phân xử 17 bit",
        },
        "answer_format": "single_choice",
        "expected": "B",
        "expected_pages": [167, 168, 169],
    },
    {
        "id": "Q06_profibus_negation",
        "category": "Negation Trap (KHÔNG đúng)",
        "question": "Phát biểu nào sau đây là KHÔNG đúng về hệ thống bus trường PROFIBUS-DP?",
        "options": {
            "A": "Sử dụng kỹ thuật truyền dẫn RS-485 hoặc cáp quang",
            "B": "Hỗ trợ tốc độ truyền tối đa lên tới 12 Mbit/s",
            "C": "Sử dụng cơ chế truy nhập đường truyền CSMA/CD giống mạng Ethernet truyền thống",
            "D": "Kết hợp nguyên lý Master/Slave và chuyển thẻ bài (Token Passing) giữa các trạm chủ",
        },
        "answer_format": "single_choice",
        "expected": "C",
        "expected_pages": [134, 135, 136, 137, 138, 139, 140],
    },
    {
        "id": "Q07_calc_efficiency",
        "category": "Calculation Path B (Formula F08)",
        "question": "Một bức điện có số bit dữ liệu hữu ích m = 8 bit, tổng chiều dài bức điện n = 19 bit, truyền trên kênh có tỉ lệ bit lỗi p = 10^-3. Theo công thức hiệu suất truyền dữ liệu E trong giáo trình, giá trị E bằng bao nhiêu?",
        "options": {
            "A": "0,720",
            "B": "0,413",
            "C": "0,325",
            "D": "0,512",
        },
        "answer_format": "single_choice",
        "expected": "B",
        "expected_pages": [69, 70],
    },
    {
        "id": "Q08_calc_crc",
        "category": "Calculation Path B (CRC XOR F10)",
        "question": "Cho chuỗi thông tin nguồn I = 110101 và đa thức phát G = 1011 (bậc 3). Áp dụng phép chia nhị phân XOR tính mã CRC, phần dư R và chuỗi bit gửi đi D lần lượt là bao nhiêu?",
        "options": {
            "A": "R = 101, D = 110101101",
            "B": "R = 110, D = 110101110",
            "C": "R = 111, D = 110101111",
            "D": "R = 011, D = 110101011",
        },
        "answer_format": "single_choice",
        "expected": "C",
        "expected_pages": [73, 74],
    },
    {
        "id": "Q09_calc_asi_cycle",
        "category": "Calculation Path B (AS-i Cycle F16)",
        "question": "Trong mạng AS-i có 31 trạm tớ (mỗi chu kỳ có thêm 2 bức điện thông báo tham số, mỗi trao đổi dài 25 bit với thời gian bit 6 µs). Nếu trong một chu kỳ xảy ra 10 bức điện lỗi phải gửi lại, thời gian chu kỳ bus AS-i bằng bao nhiêu?",
        "options": {
            "A": "4,95 ms",
            "B": "5,10 ms",
            "C": "6,45 ms",
            "D": "7,50 ms",
        },
        "answer_format": "single_choice",
        "expected": "C",
        "expected_pages": [210, 211],
    },
    {
        "id": "Q10_calc_bit_stuffing",
        "category": "Calculation Path B (Bit Stuffing F11)",
        "question": "Áp dụng kỹ thuật nhồi bit (bit stuffing) theo chuẩn HDLC (chèn bit 0 sau 5 bit 1 liên tiếp) cho dãy bit dữ liệu nguồn 01111110111110, dãy bit sau khi nhồi bit là gì?",
        "options": {
            "A": "0111110101111100",
            "B": "0111111001111100",
            "C": "011111010111110",
            "D": "0111101101111010",
        },
        "answer_format": "single_choice",
        "expected": "A",
        "expected_pages": [75],
    },
    {
        "id": "Q11_multiselect_mbp",
        "category": "Multi-Select (MBP IEC 61158-2)",
        "question": "Những chuẩn mạng công nghiệp nào sau đây sử dụng kỹ thuật truyền dẫn MBP (IEC 1158-2 / IEC 61158-2) tốc độ 31,25 kbit/s hỗ trợ cấp nguồn trên đường truyền và an toàn cháy nổ? (Chọn tất cả các đáp án đúng)",
        "options": {
            "A": "PROFIBUS-PA",
            "B": "Foundation Fieldbus H1",
            "C": "CANopen",
            "D": "Modbus RTU trên RS-485",
        },
        "answer_format": "multi_select",
        "expected": ["A", "B"],
        "expected_pages": [97, 98, 99, 134, 135, 155, 156],
    },
    {
        "id": "Q12_true_false_interbus",
        "category": "True/False (INTERBUS Ring)",
        "question": "Nhận định sau Đúng hay Sai: Mạng INTERBUS có cấu trúc mạch vòng (ring) khép kín hoạt động theo nguyên lý thanh ghi dịch chuyển (shift register) nối tiếp qua tất cả các trạm tham gia.",
        "options": None,
        "answer_format": "true_false",
        "expected": "Đúng",
        "expected_pages": [194, 195, 196, 197, 198, 199],
    },
]


def is_answer_correct(pred: str | list[str], expected: str | list[str]) -> bool:
    if isinstance(expected, list):
        pred_list = sorted(pred) if isinstance(pred, list) else [str(pred)]
        return pred_list == sorted(expected)
    return str(pred).strip().lower() == str(expected).strip().lower()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy bộ test E2E cho AI4Industry RAG")
    parser.add_argument("--config", default="configs/rag.yaml", help="File cấu hình YAML")
    parser.add_argument("--benchmark", default=None, help="Đường dẫn file JSONL benchmark (vd: data/eval/benchmark_40q.jsonl). Bỏ trống dùng 12 câu mặc định.")
    parser.add_argument("--out", default="eval_e2e_report.json", help="File xuất báo cáo JSON")
    args = parser.parse_args()

    if args.benchmark:
        bm_path = Path(args.benchmark)
        if not bm_path.is_absolute():
            bm_path = PROJECT_ROOT / bm_path
        test_cases = [
            json.loads(line)
            for line in bm_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        test_cases = TEST_CASES

    print(f"=== KHỞI TẠO PIPELINE VỚI CONFIG: {args.config} ({len(test_cases)} câu) ===")
    pipeline = AI4IndustryRAGPipeline(args.config)

    results: list[dict[str, Any]] = []
    n_correct = 0
    n_page_hit = 0
    total_ret_ms = 0.0
    total_llm_ms = 0.0
    total_e2e_ms = 0.0
    e2e_latencies: list[float] = []
    cat_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0, "page_hit": 0})

    for tc in test_cases:
        ans = pipeline.answer(
            question=tc["question"],
            options=tc["options"],
            answer_format=tc["answer_format"],
        )
        ok = is_answer_correct(ans.final_answer, tc["expected"])
        page_hit = bool(set(ans.retrieved_pages) & set(tc["expected_pages"]))
        n_correct += int(ok)
        n_page_hit += int(page_hit)
        cat = tc["category"]
        cat_stats[cat]["total"] += 1
        cat_stats[cat]["correct"] += int(ok)
        cat_stats[cat]["page_hit"] += int(page_hit)

        ret_ms = ans.timings_ms.get("total_retrieval_ms", 0.0)
        llm_ms = ans.timings_ms.get("llm_ms", 0.0)
        e2e_ms = ans.timings_ms.get("total_e2e_ms", 0.0)
        total_ret_ms += ret_ms
        total_llm_ms += llm_ms
        total_e2e_ms += e2e_ms
        e2e_latencies.append(e2e_ms)

        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] {tc['id']} ({cat}) | Mode={ans.reasoning_mode} | "
            f"Pred={ans.final_answer} vs Exp={tc['expected']} | "
            f"PageHit={'Y' if page_hit else 'N'} {ans.retrieved_pages[:5]} | "
            f"Ret={ret_ms:.0f}ms LLM={llm_ms:.0f}ms Total={e2e_ms:.0f}ms"
        )
        if not ok:
            print(f"   -> Evidence: {ans.evidence[:180]}")
            if ans.python_output:
                print(f"   -> Python: {ans.python_output[:180]}")
            if ans.parse_warning:
                print(f"   -> Warning: {ans.parse_warning}")

        results.append(
            {
                "id": tc["id"],
                "chapter": tc.get("chapter", ""),
                "category": cat,
                "expected": tc["expected"],
                "predicted": ans.final_answer,
                "correct": ok,
                "page_hit": page_hit,
                "reasoning_mode": ans.reasoning_mode,
                "confidence": ans.confidence,
                "retrieved_pages": ans.retrieved_pages,
                "evidence": ans.evidence,
                "option_analysis": ans.option_analysis,
                "python_code": ans.python_code,
                "python_output": ans.python_output,
                "timings_ms": ans.timings_ms,
                "parse_warning": ans.parse_warning,
            }
        )

    n = len(test_cases)
    sorted_lat = sorted(e2e_latencies)
    p50_ms = sorted_lat[len(sorted_lat) // 2] if sorted_lat else 0.0
    p95_ms = sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))] if sorted_lat else 0.0
    max_ms = max(sorted_lat) if sorted_lat else 0.0

    summary = {
        "config": args.config,
        "benchmark": args.benchmark or "builtin_12q",
        "llm_backend": pipeline.llm.backend,
        "llm_model": pipeline.llm.model_name,
        "llm_runtime": pipeline.llm.get_runtime_info(),
        "total_questions": n,
        "e2e_correct": n_correct,
        "e2e_accuracy_pct": round(100.0 * n_correct / n, 1),
        "retrieval_page_hit": n_page_hit,
        "retrieval_recall_pct": round(100.0 * n_page_hit / n, 1),
        "avg_retrieval_ms": round(total_ret_ms / n, 1),
        "avg_llm_ms": round(total_llm_ms / n, 1),
        "avg_e2e_ms": round(total_e2e_ms / n, 1),
        "p50_e2e_ms": round(p50_ms, 1),
        "p95_e2e_ms": round(p95_ms, 1),
        "max_e2e_ms": round(max_ms, 1),
        "by_category": {
            k: {
                **v,
                "accuracy_pct": round(100.0 * v["correct"] / v["total"], 1),
                "recall_pct": round(100.0 * v["page_hit"] / v["total"], 1),
            }
            for k, v in sorted(cat_stats.items())
        },
        "results": results,
    }

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== TỔNG KẾT KIỂM THỬ E2E ===")
    print(f"Model LLM          : {pipeline.llm.backend} / {pipeline.llm.model_name} ({summary['llm_runtime']['active_precision']})")
    print(f"Retrieval Recall   : {n_page_hit}/{n} ({summary['retrieval_recall_pct']}%)")
    print(f"E2E Accuracy       : {n_correct}/{n} ({summary['e2e_accuracy_pct']}%)")
    print(f"Avg / P50 / P95 / Max E2E: {summary['avg_e2e_ms']} / {summary['p50_e2e_ms']} / {summary['p95_e2e_ms']} / {summary['max_e2e_ms']} ms (Trần thi đấu: 90,000 ms)")
    for cat, st in summary["by_category"].items():
        print(f"  - {cat:22s}: Acc {st['correct']}/{st['total']} ({st['accuracy_pct']}%) | Recall {st['page_hit']}/{st['total']} ({st['recall_pct']}%)")
    try:
        import subprocess
        vram = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
        print(f"Live GPU VRAM      : {vram}")
    except Exception:
        pass
    print(f"Báo cáo chi tiết   : {out_path}")


if __name__ == "__main__":
    main()
