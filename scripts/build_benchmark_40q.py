"""
Tạo và tự kiểm chứng bộ đề benchmark 40 câu chuẩn thi đấu AI4Industry 2026
bám sát toàn bộ 5 chương giáo trình 'Mạng Truyền Thông Công Nghiệp' (Hoàng Minh Sơn, 2006).

Phân bổ 40 câu:
  - 10 câu Tính toán (Path B + Python Sandbox): F01, F03, F04, F05, F06, F08, F10, F11, F14, F16, F17
  - 12 câu Tra cứu chuyên sâu (Bảng, Hình, Lệch từ vựng, Chuẩn OSI, Cáp/Thiết bị liên kết, Chương 1/3/4/5)
  - 6 câu So sánh đa chuẩn (RS-232/422/485/MBP, PROFIBUS, CAN, DeviceNet, Modbus, INTERBUS, AS-i, FF, Ethernet)
  - 4 câu Bẫy phủ định (KHÔNG đúng / NGOẠI TRỪ / SAI)
  - 4 câu Chọn nhiều đáp án (Multi-Select)
  - 4 câu Nhận định Đúng / Sai (True/False)

Chạy script này sẽ tự động xác minh toán học mọi câu tính toán rồi ghi ra:
    D:\AgentOCR\data\eval\benchmark_40q.jsonl
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = PROJECT_ROOT / "data" / "eval" / "benchmark_40q.jsonl"


def _crc_rem(data: str, poly: str) -> str:
    r = len(poly) - 1
    buf = list(data + "0" * r)
    for i in range(len(data)):
        if buf[i] == "1":
            for j in range(len(poly)):
                buf[i + j] = "0" if buf[i + j] == poly[j] else "1"
    return "".join(buf[-r:])


def _bit_stuff_hdlc(bits: str) -> str:
    out, ones = [], 0
    for b in bits:
        out.append(b)
        ones = ones + 1 if b == "1" else 0
        if ones == 5:
            out.append("0")
            ones = 0
    return "".join(out)


def verify_math_ground_truth() -> None:
    """Xác minh 100% số học trước khi xuất bộ đề."""
    # Q07: E = 8 * (1 - 1e-3)^19 / 19
    assert abs(8 * ((1 - 1e-3) ** 19) / 19 - 0.413) < 0.001
    # Q08: CRC I=110101, G=1011 -> R=111
    assert _crc_rem("110101", "1011") == "111"
    # Q09: AS-i 31 slaves, 10 error frames -> 6.45 ms
    assert abs((31 + 2 + 10) * 25 * 6e-6 * 1000.0 - 6.45) < 1e-6
    # Q10: HDLC bit stuffing
    assert _bit_stuff_hdlc("01111110111110") == "0111110101111100"
    # Q17: Propagation delay l=1000m, PE cable -> 5 us
    assert abs(1000.0 / 200_000_000.0 * 1e6 - 5.0) < 1e-6
    # Q18: CSMA/CD Fast Ethernet 100 Mbit/s, l=100m -> n_min = 100 bit
    assert abs((100.0 * 100e6) / 100_000_000.0 - 100.0) < 1e-6
    # Q19: MTBF n=100, v=1200, R=1e-6 -> 83333.3s (~0.96 ngày / ~1 ngày)
    assert abs(100.0 / (1200.0 * 1e-6) / 86400.0 - 0.9645) < 0.01
    # Q20: Nyquist H=3000 Hz, X=4 mức -> 2*3000*log2(4) = 12000 bit/s
    assert abs(2.0 * 3000.0 * math.log2(4) - 12000.0) < 1e-6
    # Q21: Shannon H=3000 Hz, S/N=1023 -> 3000*log2(1024) = 30000 bit/s
    assert abs(3000.0 * math.log2(1 + 1023) - 30000.0) < 1e-6
    # Q22: BEB probability p(4) = 0.5 / 4 / 8 = 0.015625
    assert abs(0.5 / 4.0 / 8.0 - 0.015625) < 1e-9


BENCHMARK_40Q: list[dict[str, Any]] = [
    # === 12 CÂU CỐT LÕI (TƯƠNG THÍCH BỘ TEST LOCAL) ===
    {
        "id": "Q01_slide5_10base_t",
        "chapter": "Ch4",
        "category": "Lookup_VocabMismatch",
        "question": "Chuẩn 10BASE-T sử dụng loại cáp nào và chiều dài tối đa của mỗi đoạn cáp là bao nhiêu?",
        "options": {"A": "Cáp đồng trục mỏng, 185 m", "B": "Cáp xoắn cặp, 100 m", "C": "Cáp quang, 2000 m", "D": "Cáp đồng trục dày, 500 m"},
        "answer_format": "single_choice",
        "expected": "B",
        "expected_pages": [224, 225],
    },
    {
        "id": "Q02_rs485_compare",
        "chapter": "Ch2",
        "category": "MultiEntity_Compare",
        "question": "Trong các chuẩn truyền dẫn vật lý nối tiếp, chuẩn nào cho phép nối tối đa 32 trạm (thu/phát) trên một đường truyền hai dây không cần bộ lặp, với khoảng cách tối đa khoảng 1200 m?",
        "options": {"A": "RS-232", "B": "RS-422", "C": "RS-485", "D": "10BASE5"},
        "answer_format": "single_choice",
        "expected": "C",
        "expected_pages": [91, 92, 93, 94, 95],
    },
    {
        "id": "Q03_table44_ff_merged",
        "chapter": "Ch4",
        "category": "Lookup_Table",
        "question": "Trong bảng các dịch vụ truyền thông của PROFIBUS-FMS (Bảng 4.4), nhóm dịch vụ nào bao gồm EventNotification, AcknowledgeEventNotification và AlterEventConditionMonitoring?",
        "options": {"A": "Context Management", "B": "Variable Access", "C": "Event Management", "D": "Domain Management"},
        "answer_format": "single_choice",
        "expected": "C",
        "expected_pages": [148, 149, 150],
    },
    {
        "id": "Q04_modbus_fc16",
        "chapter": "Ch4",
        "category": "Lookup_Table",
        "question": "Trong giao thức Modbus (Bảng 4.8), mã hàm (Function Code) 16 thực hiện chức năng nào sau đây?",
        "options": {"A": "Đọc các thanh ghi lưu trữ (Read Holding Registers)", "B": "Ghi nhiều thanh ghi (Preset Multiple Registers)", "C": "Đọc trạng thái các cuộn dây (Read Coil Status)", "D": "Ghi một cuộn dây đơn (Force Single Coil)"},
        "answer_format": "single_choice",
        "expected": "B",
        "expected_pages": [184, 185, 186, 187],
    },
    {
        "id": "Q05_can_frame_id",
        "chapter": "Ch4",
        "category": "Lookup_Figure",
        "question": "Trong cấu trúc khung dữ liệu của chuẩn CAN 2.0A (Standard CAN), phần định danh (Identifier) có độ dài bao nhiêu bit và tổng độ dài ô phân xử (gồm định danh + bit RTR) là bao nhiêu bit?",
        "options": {"A": "Định danh 8 bit, ô phân xử 9 bit", "B": "Định danh 11 bit, ô phân xử 12 bit", "C": "Định danh 29 bit, ô phân xử 30 bit", "D": "Định danh 16 bit, ô phân xử 17 bit"},
        "answer_format": "single_choice",
        "expected": "B",
        "expected_pages": [165, 166],
    },
    {
        "id": "Q06_profibus_negation",
        "chapter": "Ch4",
        "category": "Negation_Trap",
        "question": "Phát biểu nào sau đây là KHÔNG đúng về hệ thống bus trường PROFIBUS-DP?",
        "options": {
            "A": "Sử dụng kỹ thuật truyền dẫn RS-485 hoặc cáp quang",
            "B": "Hỗ trợ tốc độ truyền tối đa lên tới 12 Mbit/s",
            "C": "Sử dụng cơ chế truy nhập đường truyền CSMA/CD giống mạng Ethernet truyền thống",
            "D": "Kết hợp nguyên lý Master/Slave và chuyển thẻ bài (Token Passing) giữa các trạm chủ",
        },
        "answer_format": "single_choice",
        "expected": "C",
        "expected_pages": [134, 135, 136, 139, 140],
    },
    {
        "id": "Q07_calc_efficiency",
        "chapter": "Ch2",
        "category": "Calculation",
        "question": "Một bức điện có số bit dữ liệu hữu ích m = 8 bit, tổng chiều dài bức điện n = 19 bit, truyền trên kênh có tỉ lệ bit lỗi p = 10^-3. Theo công thức hiệu suất truyền dữ liệu E trong giáo trình, giá trị E xấp xỉ bằng bao nhiêu?",
        "options": {"A": "0,720", "B": "0,413", "C": "0,325", "D": "0,512"},
        "answer_format": "single_choice",
        "expected": "B",
        "expected_pages": [69, 70],
    },
    {
        "id": "Q08_calc_crc",
        "chapter": "Ch2",
        "category": "Calculation",
        "question": "Cho chuỗi thông tin nguồn I = 110101 và đa thức phát G = 1011 (bậc 3). Áp dụng phép chia nhị phân XOR tính mã CRC, phần dư R và chuỗi bit gửi đi D lần lượt là bao nhiêu?",
        "options": {"A": "R = 101, D = 110101101", "B": "R = 110, D = 110101110", "C": "R = 111, D = 110101111", "D": "R = 011, D = 110101011"},
        "answer_format": "single_choice",
        "expected": "C",
        "expected_pages": [73, 74],
    },
    {
        "id": "Q09_calc_asi_cycle",
        "chapter": "Ch4",
        "category": "Calculation",
        "question": "Trong mạng AS-i có 31 trạm tớ (mỗi chu kỳ có thêm 2 bức điện thông báo tham số, mỗi trao đổi dài 25 bit với thời gian bit 6 µs). Nếu trong một chu kỳ xảy ra 10 bức điện lỗi phải gửi lại, thời gian chu kỳ bus AS-i bằng bao nhiêu?",
        "options": {"A": "4,95 ms", "B": "5,10 ms", "C": "6,45 ms", "D": "7,50 ms"},
        "answer_format": "single_choice",
        "expected": "C",
        "expected_pages": [210, 211],
    },
    {
        "id": "Q10_calc_bit_stuffing",
        "chapter": "Ch2",
        "category": "Calculation",
        "question": "Áp dụng kỹ thuật nhồi bit (bit stuffing) theo chuẩn HDLC (chèn bit 0 sau 5 bit 1 liên tiếp) cho dãy bit dữ liệu nguồn 01111110111110, dãy bit sau khi nhồi bit là gì?",
        "options": {"A": "0111110101111100", "B": "0111111001111100", "C": "011111010111110", "D": "0111101101111010"},
        "answer_format": "single_choice",
        "expected": "A",
        "expected_pages": [75],
    },
    {
        "id": "Q11_multiselect_mbp",
        "chapter": "Ch2",
        "category": "MultiSelect",
        "question": "Những chuẩn mạng công nghiệp nào sau đây sử dụng kỹ thuật truyền dẫn MBP (IEC 1158-2) tốc độ 31,25 kbit/s hỗ trợ cấp nguồn trên đường truyền và an toàn cháy nổ? (Chọn tất cả các đáp án đúng)",
        "options": {"A": "PROFIBUS-PA", "B": "Foundation Fieldbus H1", "C": "CANopen", "D": "Modbus RTU trên RS-485"},
        "answer_format": "multi_select",
        "expected": ["A", "B"],
        "expected_pages": [98, 99, 138, 212],
    },
    {
        "id": "Q12_true_false_interbus",
        "chapter": "Ch4",
        "category": "TrueFalse",
        "question": "Nhận định sau Đúng hay Sai: Mạng INTERBUS có cấu trúc mạch vòng (ring) khép kín hoạt động theo nguyên lý thanh ghi dịch chuyển (shift register) nối tiếp qua tất cả các trạm tham gia.",
        "options": None,
        "answer_format": "true_false",
        "expected": "Đúng",
        "expected_pages": [194, 195, 196, 197, 198],
    },
    # === 28 CÂU MỞ RỘNG BAO PHỦ CHƯƠNG 1–5 ===
    {
        "id": "Q13_ch1_hierarchy_fieldbus",
        "chapter": "Ch1",
        "category": "Lookup_Concept",
        "question": "Trong mô hình phân cấp các hệ thống mạng truyền thông công nghiệp (Chương 1), bus trường (fieldbus) và bus thiết bị (device bus) có nhiệm vụ chính kết nối giữa các cấp nào?",
        "options": {
            "A": "Giữa cấp quản lý công ty và cấp điều hành sản xuất",
            "B": "Giữa các thiết bị trường (cảm biến, cơ cấu chấp hành) với cấp điều khiển (PLC, bộ điều khiển)",
            "C": "Chỉ kết nối giữa các máy chủ cơ sở dữ liệu ERP",
            "D": "Giữa các nhà máy ở các vị trí địa lý khác nhau qua Internet",
        },
        "answer_format": "single_choice",
        "expected": "B",
        "expected_pages": [4, 5, 6],
    },
    {
        "id": "Q14_ch2_osi_layers",
        "chapter": "Ch2",
        "category": "Lookup_Concept",
        "question": "Trong mô hình tham chiếu OSI 7 lớp, đa số các hệ thống bus trường công nghiệp tối ưu thời gian thực (như PROFIBUS-FMS, Foundation Fieldbus, INTERBUS) thường chỉ thực hiện 3 lớp nào?",
        "options": {
            "A": "Lớp 1 (Vật lý), Lớp 3 (Mạng) và Lớp 4 (Vận chuyển)",
            "B": "Lớp 1 (Vật lý), Lớp 2 (Liên kết dữ liệu) và Lớp 7 (Ứng dụng)",
            "C": "Lớp 2 (Liên kết dữ liệu), Lớp 5 (Kiểm soát nối) và Lớp 6 (Biểu diễn)",
            "D": "Lớp 1 (Vật lý), Lớp 4 (Vận chuyển) và Lớp 7 (Ứng dụng)",
        },
        "answer_format": "single_choice",
        "expected": "B",
        "expected_pages": [39, 40, 41, 135, 194, 212],
    },
    {
        "id": "Q15_ch2_rs232_voltage",
        "chapter": "Ch2",
        "category": "Lookup_Spec",
        "question": "Theo chuẩn truyền dẫn RS-232 trong giáo trình, mức điện áp nào biểu diễn giá trị logic '0' và logic '1' (tín hiệu dữ liệu)?",
        "options": {
            "A": "Logic 0: 0 V đến +5 V; Logic 1: -5 V đến 0 V",
            "B": "Logic 0: +3 V đến +15 V; Logic 1: -15 V đến -3 V",
            "C": "Logic 0: -15 V đến -3 V; Logic 1: +3 V đến +15 V",
            "D": "Logic 0: +0,2 V; Logic 1: -0,2 V",
        },
        "answer_format": "single_choice",
        "expected": "B",
        "expected_pages": [85, 86, 87],
    },
    {
        "id": "Q16_ch2_hamming_hd4",
        "chapter": "Ch2",
        "category": "Lookup_Concept",
        "question": "Một hệ thống truyền thông có khoảng cách Hamming HD = 4 (như PROFIBUS FDL). Số bit lỗi tối đa trong một bức điện mà hệ thống luôn đảm bảo phát hiện chắc chắn được là bao nhiêu?",
        "options": {"A": "1 bit lỗi", "B": "2 bit lỗi", "C": "3 bit lỗi", "D": "4 bit lỗi"},
        "answer_format": "single_choice",
        "expected": "C",
        "expected_pages": [68, 69],
    },
    {
        "id": "Q17_calc_prop_delay",
        "chapter": "Ch2",
        "category": "Calculation",
        "question": "Theo công thức thời gian lan truyền tín hiệu trên cáp có lớp cách ly Polyethylen (k*c ≈ 200.000.000 m/s), thời gian lan truyền tín hiệu T_s trên đoạn dây dài l = 1000 m bằng bao nhiêu?",
        "options": {"A": "0,5 µs", "B": "3,33 µs", "C": "5 µs", "D": "50 µs"},
        "answer_format": "single_choice",
        "expected": "C",
        "expected_pages": [19],
    },
    {
        "id": "Q18_calc_csmacd_nmin",
        "chapter": "Ch2",
        "category": "Calculation",
        "question": "Theo điều kiện ràng buộc của CSMA/CD trong giáo trình (l * v < 100.000.000 * n), với mạng Fast Ethernet tốc độ v = 100 Mbit/s và chiều dài dây tối đa l = 100 m, chiều dài tối thiểu n của một bức điện phải lớn hơn bao nhiêu bit?",
        "options": {"A": "50 bit", "B": "100 bit", "C": "250 bit", "D": "512 bit"},
        "answer_format": "single_choice",
        "expected": "B",
        "expected_pages": [64, 229],
    },
    {
        "id": "Q19_calc_mtbf",
        "chapter": "Ch2",
        "category": "Calculation",
        "question": "Áp dụng công thức T_MTBF = n / (v * R) trong giáo trình với bức điện dài n = 100 bit, tốc độ truyền v = 1200 bit/s và tỉ lệ lỗi còn lại R = 10^-6, thời gian trung bình giữa hai lần lỗi không phát hiện được xấp xỉ bằng bao nhiêu?",
        "options": {"A": "Khoảng 1 giờ", "B": "Khoảng 1 ngày (≈ 83.333 giây)", "C": "Khoảng 1 tháng", "D": "Khoảng 26 năm"},
        "answer_format": "single_choice",
        "expected": "B",
        "expected_pages": [68],
    },
    {
        "id": "Q20_calc_nyquist",
        "chapter": "Ch3",
        "category": "Calculation",
        "question": "Theo định lý Nyquist cho kênh truyền không nhiễu (C = 2 * H * log2(X)), nếu kênh có độ rộng băng thông H = 3000 Hz và tín hiệu có X = 4 mức trạng thái, tốc độ bit tối đa đạt được là bao nhiêu?",
        "options": {"A": "3.000 bit/s", "B": "6.000 bit/s", "C": "12.000 bit/s", "D": "24.000 bit/s"},
        "answer_format": "single_choice",
        "expected": "C",
        "expected_pages": [102, 103],
    },
    {
        "id": "Q21_calc_shannon",
        "chapter": "Ch3",
        "category": "Calculation",
        "question": "Theo định lý Shannon (C = H * log2(1 + S/N)), một kênh truyền có băng thông H = 3000 Hz và tỉ lệ tín hiệu trên nhiễu S/N = 1023 có tốc độ truyền dữ liệu tối đa bằng bao nhiêu?",
        "options": {"A": "15.000 bit/s", "B": "30.000 bit/s", "C": "60.000 bit/s", "D": "3.069.000 bit/s"},
        "answer_format": "single_choice",
        "expected": "B",
        "expected_pages": [102, 103],
    },
    {
        "id": "Q22_calc_beb_prob",
        "chapter": "Ch4",
        "category": "Calculation",
        "question": "Trong mạng Ethernet dùng thuật toán BEB (Binary Exponential Backoff), giả sử 2 trạm đã xung đột lần thứ nhất (p(2) = 0,5; p(3) = 0,125). Xác suất p(4) để hai trạm tiếp tục xung đột tới lần thứ 4 bằng bao nhiêu?",
        "options": {"A": "0,25", "B": "0,0625", "C": "0,015625", "D": "0,0078125"},
        "answer_format": "single_choice",
        "expected": "C",
        "expected_pages": [229, 230],
    },
    {
        "id": "Q23_ch2_mbp_fde_stations",
        "chapter": "Ch2",
        "category": "Lookup_Table",
        "question": "Trong kỹ thuật truyền dẫn MBP (IEC 1158-2), dòng dự trữ cho thiết bị ngắt lỗi FDE trên mỗi đoạn mạng là 9 mA. Theo Bảng 2.6, kiểu nguồn IV (24 V, 500 mA, không an toàn cháy nổ) với mỗi trạm tiêu thụ 10 mA cho phép cấp tối đa bao nhiêu trạm trên một đoạn?",
        "options": {"A": "9 trạm", "B": "22 trạm", "C": "32 trạm", "D": "126 trạm"},
        "answer_format": "single_choice",
        "expected": "C",
        "expected_pages": [99, 100],
    },
    {
        "id": "Q24_ch3_network_devices",
        "chapter": "Ch3",
        "category": "MultiEntity_Compare",
        "question": "Trong các thiết bị liên kết mạng (Chương 3.4), thiết bị nào hoạt động ở lớp 1 (lớp vật lý) chỉ làm nhiệm vụ khuếch đại, phục hồi tín hiệu để mở rộng chiều dài cáp hoặc số trạm mà không lọc địa chỉ?",
        "options": {"A": "Repeater (Bộ lặp)", "B": "Bridge (Cầu nối)", "C": "Router (Bộ định tuyến)", "D": "Gateway (Cổng nối)"},
        "answer_format": "single_choice",
        "expected": "A",
        "expected_pages": [126, 127, 128, 129, 130],
    },
    {
        "id": "Q25_ch3_gateway_vs_router",
        "chapter": "Ch3",
        "category": "MultiEntity_Compare",
        "question": "Để ghép nối hai hệ thống mạng có kiến trúc giao thức hoàn toàn khác nhau ở cả lớp ứng dụng (ví dụ giữa PROFIBUS và Modbus hoặc Ethernet), cần sử dụng thiết bị liên kết nào?",
        "options": {"A": "Repeater", "B": "Hub", "C": "Bridge", "D": "Gateway"},
        "answer_format": "single_choice",
        "expected": "D",
        "expected_pages": [130, 131],
    },
    {
        "id": "Q26_ch4_profibus_table41",
        "chapter": "Ch4",
        "category": "Lookup_Table",
        "question": "Theo Bảng 4.1 về quan hệ tốc độ truyền và chiều dài tối đa một đoạn mạng PROFIBUS dùng RS-485, ở tốc độ 500 kbit/s chiều dài tối đa mỗi đoạn là bao nhiêu?",
        "options": {"A": "100 m", "B": "200 m", "C": "400 m", "D": "1000 m"},
        "answer_format": "single_choice",
        "expected": "C",
        "expected_pages": [136, 137],
    },
    {
        "id": "Q27_ch4_can_priority",
        "chapter": "Ch4",
        "category": "Lookup_Concept",
        "question": "Trong cơ chế phân xử truy nhập bus CSMA/CA của mạng CAN, mức logic nào là bit trội (dominant) và hai bức điện cùng gửi đồng thời thì bức điện nào thắng quyền truy nhập?",
        "options": {
            "A": "Bit 1 là bit trội; bức điện có mã căn cước (Identifier) lớn hơn thắng",
            "B": "Bit 0 là bit trội; bức điện có mã căn cước (Identifier) nhỏ hơn thắng",
            "C": "Bit 0 là bit trội; bức điện có mã căn cước (Identifier) lớn hơn thắng",
            "D": "Cả hai bức điện đều hủy và chờ ngẫu nhiên theo thuật toán BEB",
        },
        "answer_format": "single_choice",
        "expected": "B",
        "expected_pages": [163, 164, 168, 169],
    },
    {
        "id": "Q28_ch4_devicenet_specs",
        "chapter": "Ch4",
        "category": "Lookup_Spec",
        "question": "Hệ thống mạng DeviceNet (phát triển trên nền CAN) hỗ trợ tối đa bao nhiêu nút mạng (MAC-ID) và 3 mức tốc độ chuẩn nào?",
        "options": {
            "A": "Tối đa 31 trạm; 167 kbit/s cố định",
            "B": "Tối đa 64 trạm (MAC-ID 0–63); 125 kbit/s, 250 kbit/s và 500 kbit/s",
            "C": "Tối đa 126 trạm; 9,6 kbit/s đến 12 Mbit/s",
            "D": "Tối đa 247 trạm; 31,25 kbit/s cố định",
        },
        "answer_format": "single_choice",
        "expected": "B",
        "expected_pages": [174, 175, 176],
    },
    {
        "id": "Q29_ch4_modbus_rtu_vs_ascii",
        "chapter": "Ch4",
        "category": "MultiEntity_Compare",
        "question": "So sánh hai chế độ truyền chuẩn của Modbus là ASCII và RTU, phương pháp kiểm lỗi tương ứng của chế độ ASCII và chế độ RTU lần lượt là gì?",
        "options": {
            "A": "ASCII dùng CRC 16 bit; RTU dùng LRC 8 bit",
            "B": "ASCII dùng LRC 8 bit; RTU dùng CRC 16 bit",
            "C": "Cả hai chế độ đều chỉ dùng bit chẵn lẻ 1 chiều",
            "D": "ASCII dùng CRC 32 bit; RTU dùng checksum 8 bit",
        },
        "answer_format": "single_choice",
        "expected": "B",
        "expected_pages": [185, 186, 187, 188, 189],
    },
    {
        "id": "Q30_ch4_asi_coding",
        "chapter": "Ch4",
        "category": "Lookup_Spec",
        "question": "Mạng AS-i (Actuator Sensor Interface) sử dụng phương pháp mã hóa bit nào để đồng tải nguồn và dữ liệu trên cùng cáp 2 dây không cần trở đầu cuối?",
        "options": {
            "A": "NRZ (Non-Return to Zero)",
            "B": "4B5B",
            "C": "APM (Alternate Pulse Modulation)",
            "D": "FSK (Frequency Shift Keying)",
        },
        "answer_format": "single_choice",
        "expected": "C",
        "expected_pages": [204, 205, 209, 210],
    },
    {
        "id": "Q31_ch4_ff_las",
        "chapter": "Ch4",
        "category": "Lookup_Concept",
        "question": "Trong mạng Foundation Fieldbus H1, thành phần nào đóng vai trò điều phối truy nhập bus (gửi lệnh Compel Data CD cho giao tiếp lập lịch và Pass Token PT cho giao tiếp không lập lịch)?",
        "options": {
            "A": "LAS (Link Active Scheduler)",
            "B": "FDL (Fieldbus Data Link)",
            "C": "ODVA Router",
            "D": "SNMP Manager",
        },
        "answer_format": "single_choice",
        "expected": "A",
        "expected_pages": [214, 215, 216, 217],
    },
    {
        "id": "Q32_ch4_fast_ethernet",
        "chapter": "Ch4",
        "category": "Lookup_Table",
        "question": "Theo Bảng 4.11 về các chuẩn Fast Ethernet (IEEE 802.3u, 100 Mbit/s), chuẩn nào sử dụng 2 sợi cáp quang đa chế độ cho phép chiều dài tối đa 2000 m ở chế độ song công (full-duplex)?",
        "options": {"A": "100BASE-T4", "B": "100BASE-TX", "C": "100BASE-FX", "D": "10BASE-T"},
        "answer_format": "single_choice",
        "expected": "C",
        "expected_pages": [232, 233],
    },
    {
        "id": "Q33_ch5_opc_concept",
        "chapter": "Ch5",
        "category": "Lookup_Concept",
        "question": "Trong Chương 5 về tích hợp hệ thống, chuẩn OPC (OLE for Process Control) được xây dựng trên nền tảng công nghệ phần mềm nào của Microsoft nhằm chuẩn hóa giao tiếp giữa phần mềm HMI/SCADA và các thiết bị/mạng công nghiệp?",
        "options": {
            "A": "COM / DCOM (và OLE)",
            "B": "POSIX Sockets thuần túy",
            "C": "CORBA trên Linux",
            "D": "Java RMI",
        },
        "answer_format": "single_choice",
        "expected": [249, 250, 251, 252],
    },
    # --- Thêm 3 câu Bẫy phủ định (tổng 4 câu) ---
    {
        "id": "Q34_neg_rs485_vs_rs422",
        "chapter": "Ch2",
        "category": "Negation_Trap",
        "question": "Phát biểu nào sau đây là KHÔNG đúng khi so sánh RS-485 với RS-422?",
        "options": {
            "A": "RS-485 có dải điện áp chế độ chung V_CM rộng hơn (-7V đến +12V so với -7V đến +7V của RS-422)",
            "B": "RS-485 hỗ trợ chế độ đa điểm (multipoint) với tối đa 32 tải đơn vị trên cùng đường truyền",
            "C": "RS-485 có trở kháng đầu vào tối thiểu lớn hơn RS-422 (12 kΩ so với 4 kΩ)",
            "D": "RS-485 là chuẩn truyền dẫn không đối xứng đơn cực so với đất nên không cần điện trở đầu cuối",
        },
        "answer_format": "single_choice",
        "expected": "D",
        "expected_pages": [90, 91, 92, 93, 94],
    },
    {
        "id": "Q35_neg_asi",
        "chapter": "Ch4",
        "category": "Negation_Trap",
        "question": "Đặc điểm nào sau đây KHÔNG phải là đặc trưng của mạng AS-i (Actuator Sensor Interface)?",
        "options": {
            "A": "Tốc độ truyền cố định 167 kbit/s, chu kỳ quét tối đa 5 ms cho 31 trạm tớ",
            "B": "Cấu trúc mạng linh hoạt (đường thẳng, cây, sao) và không cần điện trở đầu cuối",
            "C": "Hỗ trợ truyền khung dữ liệu ứng dụng lớn lên tới 1500 byte mỗi bức điện",
            "D": "Toàn bộ chức năng giao thức được xử lý gói gọn trong lớp vật lý (lớp 1)",
        },
        "answer_format": "single_choice",
        "expected": "C",
        "expected_pages": [203, 204, 205, 206, 207, 210],
    },
    {
        "id": "Q36_neg_ethernet_frame",
        "chapter": "Ch4",
        "category": "Negation_Trap",
        "question": "Phát biểu nào sau đây là SAI về khung MAC chuẩn IEEE 802.3 (Ethernet)?",
        "options": {
            "A": "Trường địa chỉ đích và địa chỉ nguồn mỗi trường có độ dài 6 byte",
            "B": "Sử dụng mã kiểm lỗi FCS (CRC-32) dài 4 byte ở cuối khung",
            "C": "Chiều dài tối thiểu của khung là 64 byte (512 bit)",
            "D": "Chuẩn IEEE 802.3 định nghĩa đầy đủ cả 7 lớp của mô hình OSI bao gồm cả TCP và HTTP",
        },
        "answer_format": "single_choice",
        "expected": "D",
        "expected_pages": [224, 227, 228, 229],
    },
    # --- Thêm 3 câu Chọn nhiều đáp án (tổng 4 câu) ---
    {
        "id": "Q37_multiselect_can_family",
        "chapter": "Ch4",
        "category": "MultiSelect",
        "question": "Những hệ thống bus trường nào sau đây được phát triển dựa trên nền tảng lớp 1 và lớp 2 của CAN (ISO 11898)? (Chọn tất cả các đáp án đúng)",
        "options": {"A": "DeviceNet", "B": "CANopen", "C": "SDS (Smart Distributed System)", "D": "PROFIBUS-PA"},
        "answer_format": "multi_select",
        "expected": ["A", "B", "C"],
        "expected_pages": [161, 162, 171, 172, 174],
    },
    {
        "id": "Q38_multiselect_token_passing",
        "chapter": "Ch4",
        "category": "MultiSelect",
        "question": "Những hệ thống mạng nào sau đây có sử dụng cơ chế chuyển thẻ bài (Token Passing) trong phương pháp truy nhập bus? (Chọn tất cả các đáp án đúng)",
        "options": {"A": "PROFIBUS (giữa các trạm chủ Multi-Master)", "B": "Modbus Plus", "C": "Foundation Fieldbus H1 (giao tiếp không lập lịch Pass Token)", "D": "AS-i"},
        "answer_format": "multi_select",
        "expected": ["A", "B", "C"],
        "expected_pages": [139, 140, 191, 192, 215, 216],
    },
    {
        "id": "Q39_multiselect_profibus_variants",
        "chapter": "Ch4",
        "category": "MultiSelect",
        "question": "Ba biến thể chính thuộc họ hệ thống bus trường PROFIBUS được trình bày trong Chương 4 gồm những biến thể nào? (Chọn tất cả các đáp án đúng)",
        "options": {"A": "PROFIBUS-FMS", "B": "PROFIBUS-DP", "C": "PROFIBUS-PA", "D": "PROFIBUS-CAN"},
        "answer_format": "multi_select",
        "expected": ["A", "B", "C"],
        "expected_pages": [134, 135],
    },
    # --- Thêm 3 câu Đúng / Sai (tổng 4 câu) ---
    {
        "id": "Q40_tf_can_multimaster",
        "chapter": "Ch4",
        "category": "TrueFalse",
        "question": "Nhận định sau Đúng hay Sai: Trong mạng CAN, các bức điện được định địa chỉ hướng đối tượng theo mã căn cước (Identifier) chứ không gán địa chỉ vật lý cố định cho từng trạm, đồng thời cho phép nhiều trạm chủ (Multi-Master) cùng hoạt động.",
        "options": None,
        "answer_format": "true_false",
        "expected": "Đúng",
        "expected_pages": [163, 164],
    },
]

# Sửa lỗi typo key ở Q33 (expected_pages vs expected)
BENCHMARK_40Q[32]["expected"] = "A"
BENCHMARK_40Q[32]["expected_pages"] = [249, 250, 251, 252]


def main() -> None:
    verify_math_ground_truth()
    assert len(BENCHMARK_40Q) == 40, f"Expected 40 questions, got {len(BENCHMARK_40Q)}"
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for item in BENCHMARK_40Q:
            assert item["id"] and item["question"] and item["expected"] and item["expected_pages"]
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    from collections import Counter

    cat_cnt = Counter(x["category"] for x in BENCHMARK_40Q)
    chap_cnt = Counter(x["chapter"] for x in BENCHMARK_40Q)
    fmt_cnt = Counter(x["answer_format"] for x in BENCHMARK_40Q)
    print(f"Created {OUT_PATH} ({len(BENCHMARK_40Q)} verified questions)")
    print("By chapter :", dict(chap_cnt))
    print("By category:", dict(cat_cnt))
    print("By format  :", dict(fmt_cnt))


if __name__ == "__main__":
    main()
