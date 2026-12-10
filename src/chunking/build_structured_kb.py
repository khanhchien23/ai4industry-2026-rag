"""
Bước 2B — Xây dựng 2 Kho Tri thức Cấu trúc Bổ trợ (100% bám giáo trình Hoàng Minh Sơn 2006):
    1. formulas.json        — 18 công thức & thuật toán tính toán trong sách kèm hằng số quy ước,
                              Python template chuẩn hóa và test tự kiểm chứng khớp ví dụ sách.
    2. protocol_matrix.json — 12 thẻ hồ sơ so sánh (8 họ bus Chương 4 + 4 chuẩn truyền dẫn Chương 2.8)
                              trích đúng thông số & số trang sách, phục vụ câu hỏi so sánh đa thực thể.

Đồng thời tích hợp idempotent 12 `protocol_card` thành các chunk loại `protocol_card` vào
`parents.jsonl` và `children.jsonl` (loại bỏ bản cũ nếu chạy lại).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from build_chunks import build_tri_view, est_tokens

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "data" / "chunked"

# ==============================================================================
# 1. KHO CÔNG THỨC & QUY TẮC TÍNH TOÁN (FORMULAS.JSON)
# ==============================================================================
FORMULAS: list[dict[str, Any]] = [
    {
        "formula_id": "F01_info_bits",
        "name": "Lượng thông tin biểu diễn bằng bit",
        "section_path": "Chương 2 > 2.1.1 Thông tin, dữ liệu và tín hiệu > Lượng thông tin",
        "book_pages": [12, 13],
        "latex": "$N_{\\text{states}} = 2^b \\Rightarrow b = \\lceil \\log_2(N_{\\text{states}}) \\rceil$; $1\\text{ kbit} = 1024\\text{ bit}$ (theo sách tr.13)",
        "variables": {
            "b": "số bit cần dùng",
            "N_states": "số trạng thái / màu / ký tự cần phân biệt",
            "L_chars": "số ký tự trong chuỗi thông báo",
        },
        "book_conventions": [
            "16 màu -> 4 bit; 256 màu hoặc 256 ký tự -> 8 bit; chuỗi 'Hello' 5 ký tự -> 40 bit.",
            "Sách tr.13 quy ước 1 kbit = 1024 bit, 1 Mbit = 1024 kbit, 1 Gbit = 1024 Mbit (lưu ý: trong tốc độ truyền kbit/s thực tế dùng hệ số 1000).",
        ],
        "keywords": ["lượng thông tin", "số bit", "màu", "ký tự", "kbit", "Mbit", "Gbit"],
        "python_template": "import math\nbits = math.ceil(math.log2(n_states))\ntotal_bits = n_chars * bits_per_char",
        "worked_example": "Chuỗi 'Hello' 5 ký tự (8 bit/ký tự) -> 5 * 8 = 40 bit.",
    },
    {
        "formula_id": "F02_bitrate_baud_bit_time",
        "name": "Tốc độ bit, tốc độ baud và chu kỳ bit (thời gian bit)",
        "section_path": "Chương 2 > 2.1.2 Truyền thông, truyền dữ liệu và truyền tín hiệu > Tốc độ truyền và tốc độ bit",
        "book_pages": [18],
        "latex": "$v = f \\cdot n$; $T_B = \\frac{1}{v}$ ($T_B = \\frac{1}{f}$ khi $n = 1$)",
        "variables": {
            "v": "tốc độ truyền / tốc độ bit (bit/s hoặc bps)",
            "f": "tần số nhịp / tốc độ baud (Hz hoặc Baud)",
            "n": "số bit truyền đi trong một nhịp",
            "T_B": "thời gian bit / chu kỳ bit (giây)",
        },
        "book_conventions": ["Với mã hóa 2 trạng thái và 1 bit/nhịp: 1 Baud tương đương 1 bit/s."],
        "keywords": ["tốc độ bit", "tốc độ truyền", "tốc độ baud", "thời gian bit", "chu kỳ bit", "T_B"],
        "python_template": "v = f * n\nT_B = 1.0 / v",
        "worked_example": "v = 167000 bit/s (AS-i) -> T_B = 1 / 167000 ≈ 5.99 µs (sách làm tròn 6 µs).",
    },
    {
        "formula_id": "F03_propagation_delay",
        "name": "Thời gian lan truyền tín hiệu trên dây dẫn",
        "section_path": "Chương 2 > 2.1.2 > Thời gian lan truyền tín hiệu",
        "book_pages": [19],
        "latex": "$T_s = \\frac{l}{k \\cdot c}$, với $k = \\frac{1}{\\sqrt{\\varepsilon}}$; cáp Polyethylen ($\\varepsilon = 2.3 \\Rightarrow k \\approx 0.67$): $T_s\\text{ (giây)} = \\frac{l\\text{ (mét)}}{200{,}000{,}000}$",
        "variables": {
            "T_s": "thời gian lan truyền tín hiệu (giây)",
            "l": "chiều dài dây dẫn (mét)",
            "c": "tốc độ ánh sáng trong chân không = 300.000.000 m/s",
            "k": "hệ số giảm tốc độ truyền (Polyethylen & cáp quang: k ≈ 0.67)",
            "epsilon": "hằng số điện môi lớp cách ly (Polyethylen = 2.3)",
        },
        "book_conventions": ["Sách dùng c = 3e8 m/s, k ≈ 0.67 -> vận tốc lan truyền k*c ≈ 2e8 m/s (tức 5 µs cho mỗi 1000 m)."],
        "keywords": ["thời gian lan truyền", "T_s", "hằng số điện môi", "Polyethylen", "hệ số giảm tốc độ", "chiều dài dây"],
        "python_template": "import math\nc = 300_000_000.0\nk = 1.0 / math.sqrt(epsilon)  # hoặc 0.67 theo quy ước sách\nT_s = l / (k * c)  # hoặc l / 200_000_000.0",
        "worked_example": "l = 1000 m, cáp PE (k*c = 2e8 m/s) -> T_s = 1000 / 2e8 = 5e-6 s = 5 µs.",
    },
    {
        "formula_id": "F04_csma_cd_constraint",
        "name": "Điều kiện ràng buộc chiều dài dây, tốc độ và độ dài khung CSMA/CD",
        "section_path": "Chương 2 > 2.5.5 CSMA/CD > Điều kiện ràng buộc (và Chương 4 > 4.8.4 Ethernet)",
        "book_pages": [64, 229],
        "latex": "$\\frac{n}{v} > 2 T_s \\Leftrightarrow l \\cdot v < 100{,}000{,}000 \\cdot n$",
        "variables": {
            "n": "chiều dài tối thiểu của một bức điện (bit)",
            "v": "tốc độ truyền (bit/s)",
            "l": "chiều dài dây dẫn (mét)",
            "T_s": "thời gian lan truyền tín hiệu (giây)",
        },
        "book_conventions": [
            "Ví dụ Fast Ethernet 100 Mbit/s, l = 100 m -> n > l*v / 10^8 = 100 bit.",
            "Ví dụ Ethernet 10 Mbit/s, l = 2500 m -> n > 250 bit (32 byte); tính cả 4 bộ lặp -> khung tối thiểu 64 byte (512 bit = 51.2 µs).",
        ],
        "keywords": ["CSMA/CD", "điều kiện ràng buộc", "chiều dài bức điện tối thiểu", "lv < 100000000n", "Fast Ethernet", "64 byte"],
        "python_template": "# Điều kiện: l * v < 100_000_000 * n\nn_min = (l * v) / 100_000_000.0\nl_max = (100_000_000.0 * n) / v",
        "worked_example": "Fast Ethernet v=100e6 bit/s, l=100 m -> n_min = 100*100e6/1e8 = 100 bit.",
    },
    {
        "formula_id": "F05_csma_ca_constraint",
        "name": "Điều kiện ràng buộc chiều dài dây và tốc độ CSMA/CA",
        "section_path": "Chương 2 > 2.5.6 CSMA/CA > Điều kiện ràng buộc",
        "book_pages": [65, 66],
        "latex": "$T_B > 2 T_s \\Leftrightarrow \\frac{1}{v} > \\frac{2l}{0.67 \\cdot 300{,}000{,}000} \\Leftrightarrow l \\cdot v < 100{,}000{,}000$",
        "variables": {
            "v": "tốc độ truyền (bit/s)",
            "l": "chiều dài dây dẫn tối đa (mét)",
        },
        "book_conventions": ["Không phụ thuộc chiều dài tối thiểu của bức điện; ví dụ v = 1 Mbit/s -> l < 100 m (thực tế CAN = 40 m ở 1 Mbit/s)."],
        "keywords": ["CSMA/CA", "điều kiện ràng buộc", "lv < 100000000", "thời gian bit", "CAN"],
        "python_template": "l_max = 100_000_000.0 / v\nv_max = 100_000_000.0 / l",
        "worked_example": "v = 1e6 bit/s -> l_max = 1e8 / 1e6 = 100 m.",
    },
    {
        "formula_id": "F06_mtbf",
        "name": "Thời gian trung bình giữa hai lần lỗi (MTBF)",
        "section_path": "Chương 2 > 2.6.1 Đặt vấn đề > Thời gian trung bình giữa hai lần lỗi",
        "book_pages": [68],
        "latex": "$T_{MTBF} = \\frac{n}{v \\cdot R}$",
        "variables": {
            "T_MTBF": "thời gian trung bình giữa hai lần lỗi không phát hiện được (giây)",
            "n": "chiều dài bức điện (bit)",
            "v": "tốc độ truyền (bit/s)",
            "R": "tỉ lệ lỗi còn lại (xác suất bức điện lỗi không phát hiện được)",
        },
        "book_conventions": [
            "Ví dụ sách: n = 100 bit, v = 1200 bit/s: R = 10^-6 -> ~1 ngày (83333 s); R = 10^-10 -> ~26 năm; R = 10^-14 -> ~260.000 năm."
        ],
        "keywords": ["MTBF", "T_MTBF", "thời gian trung bình giữa hai lần lỗi", "tỉ lệ lỗi còn lại"],
        "python_template": "T_sec = n / (v * R)\nT_days = T_sec / 86400.0\nT_years = T_sec / (86400.0 * 365.0)",
        "worked_example": "n=100, v=1200, R=1e-6 -> 83333.3 s ≈ 0.964 ngày ≈ 1 ngày.",
    },
    {
        "formula_id": "F07_hamming_distance",
        "name": "Khoảng cách Hamming (Hamming Distance, HD)",
        "section_path": "Chương 2 > 2.6.1 Đặt vấn đề > Khoảng cách Hamming",
        "book_pages": [68, 69],
        "latex": "$HD = k + 1$",
        "variables": {
            "HD": "khoảng cách Hamming (số bit lỗi tối thiểu không đảm bảo chắc chắn phát hiện được)",
            "k": "số bit lỗi tối đa luôn phát hiện chắc chắn được",
        },
        "book_conventions": [
            "Parity 1 chiều: phát hiện chắc chắn 1 lỗi -> HD = 2.",
            "Parity 2 chiều & đa số bus trường (PROFIBUS FDL, FT2): HD = 4 (phát hiện chắc chắn 3 lỗi).",
            "Hệ thống độ tin cậy rất cao: HD = 6.",
        ],
        "keywords": ["Hamming", "HD", "khoảng cách Hamming", "phát hiện lỗi"],
        "python_template": "HD = k + 1\nk_detectable = HD - 1",
        "worked_example": "Phát hiện chắc chắn k = 3 bit lỗi -> HD = 4.",
    },
    {
        "formula_id": "F08_data_efficiency",
        "name": "Hiệu suất truyền dữ liệu E (khi xét tỉ lệ bit lỗi p)",
        "section_path": "Chương 2 > 2.6.1 Đặt vấn đề > Hiệu suất truyền dữ liệu",
        "book_pages": [69, 70],
        "latex": "$E = \\frac{m (1 - p)^n}{n}$",
        "variables": {
            "E": "hiệu suất truyền dữ liệu (tỉ lệ bit dữ liệu không lỗi / tổng số bit truyền)",
            "m": "số bit dữ liệu hữu ích trong mỗi bức điện",
            "n": "tổng chiều dài bức điện (bit)",
            "p": "tỉ lệ bit lỗi của kênh truyền",
        },
        "book_conventions": [
            "Ví dụ 1: m=8, n=11, p=10^-3 -> E = 0.72.",
            "Ví dụ 2: m=8, n=24, p=10^-3 -> E = 0.325.",
            "Ví dụ 3: m=8, n=19, p=10^-3 -> E = 0.413.",
        ],
        "keywords": ["hiệu suất truyền dữ liệu", "E =", "tỉ lệ bit lỗi", "chiều dài bức điện"],
        "python_template": "E = m * ((1.0 - p) ** n) / n",
        "worked_example": "m=8, n=11, p=1e-3 -> E = 8*(0.999**11)/11 = 0.7193 ≈ 0.72.",
    },
    {
        "formula_id": "F09_parity_bit",
        "name": "Tính bit chẵn lẻ (Parity bit 1 chiều)",
        "section_path": "Chương 2 > 2.6.2 Bit chẵn lẻ (Parity bit)",
        "book_pages": [70],
        "latex": "Parity chẵn: $p = (\\sum b_i) \\bmod 2$; Parity lẻ: $p = 1 - ((\\sum b_i) \\bmod 2)$",
        "variables": {
            "bits": "dãy bit dữ liệu nguồn",
            "p": "bit kiểm tra chẵn lẻ bổ sung",
        },
        "book_conventions": [
            "Parity chẵn: p = 0 khi tổng số bit 1 trong dữ liệu nguồn là chẵn; p = 1 khi lẻ.",
            "Ví dụ sách: nguồn 1001101 (4 bit 1 - chẵn) với parity chẵn -> gửi đi 10011010.",
        ],
        "keywords": ["parity", "bit chẵn lẻ", "chẵn", "lẻ", "dãy bit gửi đi"],
        "python_template": "ones = bits.count('1')\np_even = '0' if ones % 2 == 0 else '1'\np_odd  = '0' if ones % 2 == 1 else '1'",
        "worked_example": "bits = '1001101' (4 bit 1) -> parity chẵn p = '0' -> '10011010'.",
    },
    {
        "formula_id": "F10_crc_division",
        "name": "Tính mã kiểm tra vòng CRC (chia đa thức nhị phân XOR)",
        "section_path": "Chương 2 > 2.6.4 CRC",
        "book_pages": [73, 74],
        "latex": "Đa thức phát $G$ bậc $n$: thêm $n$ bit 0 vào thông tin nguồn $I \\to P$; chia nhị phân (XOR) $P : G$ lấy phần dư $R$ ($n$ bit); gửi $D = P + R$",
        "variables": {
            "I": "chuỗi bit thông tin nguồn",
            "G": "đa thức phát (nhị phân độ dài n+1)",
            "R": "phần dư checksum CRC (n bit)",
            "D": "chuỗi bit truyền đi (I ghép R)",
        },
        "book_conventions": [
            "Phép trừ nhị phân không nhớ = phép XOR (1-1=0, 0-0=0, 1-0=1, 0-1=1).",
            "Ví dụ sách tr.74: I = 110101, G = 1011 (x^3+x+1, bậc 3) -> P = 110101000 -> R = 111 -> D = 110101111.",
        ],
        "keywords": ["CRC", "đa thức phát", "phần dư", "checksum", "chia đa thức nhị phân", "XOR"],
        "python_template": (
            "def crc_rem(data_bits: str, gen_bits: str) -> str:\n"
            "    n = len(gen_bits) - 1\n"
            "    buf = list(data_bits + '0' * n)\n"
            "    for i in range(len(data_bits)):\n"
            "        if buf[i] == '1':\n"
            "            for j in range(len(gen_bits)):\n"
            "                buf[i + j] = '0' if buf[i + j] == gen_bits[j] else '1'\n"
            "    return ''.join(buf[-n:])\n"
            "R = crc_rem(I, G)\n"
            "D = I + R"
        ),
        "worked_example": "I='110101', G='1011' -> R='111', D='110101111'.",
    },
    {
        "formula_id": "F11_bit_stuffing",
        "name": "Nhồi bit (Bit Stuffing)",
        "section_path": "Chương 2 > 2.6.5 Nhồi bit (và Chương 4 > 4.2.7 CAN)",
        "book_pages": [75, 170],
        "latex": "HDLC (tr.75): sau $n=5$ bit 1 liền nhau chèn thêm bit 0. CAN (tr.170): sau 5 bit giống nhau liên tiếp (00000 hoặc 11111) chèn thêm 1 bit nghịch đảo.",
        "variables": {
            "I": "dãy bit nguồn",
            "D": "dãy bit sau khi nhồi bit",
        },
        "book_conventions": [
            "Ví dụ sách tr.75 (n=5): I = 0111111 -> D = 01111101.",
            "CAN tr.170: nhồi bit áp dụng cho bit khởi đầu khung, ô phân xử, ô điều khiển, dữ liệu và dãy CRC.",
        ],
        "keywords": ["nhồi bit", "bit stuffing", "5 bit 1", "5 bit giống nhau", "bit nghịch đảo"],
        "python_template": (
            "def bit_stuff_hdlc(bits: str, n: int = 5) -> str:\n"
            "    out, cnt = [], 0\n"
            "    for b in bits:\n"
            "        out.append(b)\n"
            "        cnt = cnt + 1 if b == '1' else 0\n"
            "        if cnt == n:\n"
            "            out.append('0'); cnt = 0\n"
            "    return ''.join(out)"
        ),
        "worked_example": "I='0111111' (n=5) -> D='01111101'.",
    },
    {
        "formula_id": "F12_rs485_voltage_and_load",
        "name": "Điện áp chế độ chung và dòng tải RS-485",
        "section_path": "Chương 2 > 2.8.1 & 2.8.4 RS-485",
        "book_pages": [84, 93],
        "latex": "$V_{CM} = V_{OS} + V_{NOISE} + V_{GPD}$; tải 32 UL: $I_{\\text{term}} = \\frac{1.5\\text{V}}{60\\,\\Omega} = 25\\text{ mA}$, $I_{\\text{UL}} = 32 \\times 1\\text{ mA} = 32\\text{ mA} \\Rightarrow I_{\\text{driver}} \\ge 60\\text{ mA}$",
        "variables": {
            "V_CM": "điện áp chế độ chung (RS-485: -7V đến 12V; RS-422: -7V đến 7V)",
            "V_OS": "điện áp dịch bộ kích thích",
            "V_NOISE": "nhiễu chế độ chung",
            "V_GPD": "chênh lệch điện áp đất",
            "UL": "số tải đơn vị (32 UL; với 1/2 UL -> 64 trạm; 1/4 UL -> 128 trạm)",
        },
        "book_conventions": [
            "Hai trở đầu cuối 120Ω mắc song song tương ứng tải 60Ω; nếu mắc sai ở cả 10 trạm thì trở tương đương còn 10Ω (tr.96).",
        ],
        "keywords": ["V_CM", "V_OS", "tải đơn vị", "unit load", "60 mA", "trở đầu cuối", "RS-485"],
        "python_template": "V_CM = V_OS + V_NOISE + V_GPD\nR_parallel = R_term / n_terminators\nI_term_mA = (V_OD / R_parallel) * 1000.0",
        "worked_example": "2 trở 120Ω song song = 60Ω, V_OD = 1.5V -> 25 mA; 32 UL * 1 mA = 32 mA -> tổng 57 mA <= 60 mA.",
    },
    {
        "formula_id": "F13_mbp_power_fde",
        "name": "Tính dòng tiêu thụ và số trạm tối đa trên đoạn mạng MBP (IEC 1158-2)",
        "section_path": "Chương 2 > 2.8.5 MBP (IEC 1158-2)",
        "book_pages": [99, 100],
        "latex": "$I_{\\text{total}} = N_{\\text{stations}} \\cdot I_{\\text{station}} + I_{\\text{FDE}}$ ($I_{\\text{FDE}} = 9\\text{ mA}$/đoạn); $I_{\\text{station}} \\ge 10\\text{ mA}$",
        "variables": {
            "N_stations": "số trạm trên một đoạn mạng",
            "I_station": "dòng tiêu thụ mỗi trạm (cơ sở >= 10 mA)",
            "I_FDE": "dòng dự trữ cho thiết bị ngắt lỗi FDE = 9 mA mỗi đoạn",
        },
        "book_conventions": [
            "Bảng 2.6 (với 10 mA/trạm): Kiểu I/II (13.5V, 110 mA, 1.8W, EEx ia/ib IIC) -> 9 trạm; Kiểu III (13.5V, 250 mA, 4.2W, EEx ib IIB) -> 22 trạm; Kiểu IV (24V, 500 mA, 12W, không an toàn cháy nổ) -> 32 trạm.",
        ],
        "keywords": ["MBP", "IEC 1158-2", "FDE", "9mA", "công suất nguồn", "số trạm", "Bảng 2.6", "Bảng 2.7"],
        "python_template": "I_total_mA = n_stations * i_station_mA + 9.0\nmax_stations = int((i_supply_max_mA - 9.0) // i_station_mA)",
        "worked_example": "Nguồn 110 mA, mỗi trạm 10 mA + FDE 9 mA -> tối đa (110-9)//10 = 10 (bảng 2.6 cho 9 trạm).",
    },
    {
        "formula_id": "F14_nyquist_shannon",
        "name": "Định lý Nyquist và Định lý Shannon về tốc độ bit tối đa",
        "section_path": "Chương 3 > 3.1 Phương tiện truyền dẫn",
        "book_pages": [102, 103],
        "latex": "Nyquist (không nhiễu): $C_{\\text{Nyquist}} = 2 H \\log_2 X$; Shannon (có nhiễu): $C_{\\text{Shannon}} = H \\log_2(1 + S/N)$",
        "variables": {
            "H": "độ rộng băng thông kênh truyền (Hz)",
            "X": "số mức trạng thái tín hiệu (tín hiệu nhị phân X = 2 -> C = 2H)",
            "S/N": "tỉ lệ tín hiệu-nhiễu (tuyến tính; nếu đề cho dB thì S/N = 10^(SNR_dB / 10))",
        },
        "book_conventions": ["Với tín hiệu nhị phân (X=2), theo Nyquist tốc độ bit tối đa không vượt quá 2H."],
        "keywords": ["Nyquist", "Shannon", "băng thông", "S/N", "SNR", "tốc độ bit tối đa", "log2"],
        "python_template": "import math\nc_nyquist = 2.0 * H * math.log2(X)\nsnr_linear = 10 ** (snr_db / 10.0) if is_db else snr\nc_shannon = H * math.log2(1.0 + snr_linear)",
        "worked_example": "H = 3000 Hz, X = 2 -> C_Nyquist = 6000 bit/s; H = 3000 Hz, S/N = 1023 -> C_Shannon = 3000 * 10 = 30000 bit/s.",
    },
    {
        "formula_id": "F15_fiber_optics",
        "name": "Góc phản xạ toàn phần và góc lệch tia sáng trong cáp quang",
        "section_path": "Chương 3 > 3.1.3 Cáp quang",
        "book_pages": [108],
        "latex": "Sách tr.108: $\\alpha \\ge \\arctan(n_1/n_2)$ *(đính chính vật lý chuẩn: $\\alpha \\ge \\arcsin(n_2/n_1)$)*; góc tiếp nhận: $\\sin\\varphi = \\sqrt{n_1^2 - n_2^2}$",
        "variables": {
            "n1": "chiết suất lõi sợi quang (thường lớn hơn n2 khoảng 1%)",
            "n2": "chiết suất lớp bọc (n1 > n2)",
            "alpha": "góc tới so với đường trực giao (pháp tuyến)",
            "phi": "góc lệch so với chiều dọc cáp dẫn",
        },
        "book_conventions": ["Sách in arctan(n1/n2) nhưng chuẩn quang học là arcsin(n2/n1); công thức sin(phi) = sqrt(n1^2 - n2^2) chuẩn xác."],
        "keywords": ["cáp quang", "phản xạ toàn phần", "chiết suất", "khúc xạ", "n1", "n2", "sin phi"],
        "python_template": "import math\nalpha_phys_deg = math.degrees(math.asin(n2 / n1))\nalpha_book_deg = math.degrees(math.atan(n1 / n2))\nphi_deg = math.degrees(math.asin(math.sqrt(n1**2 - n2**2)))",
        "worked_example": "n1 = 1.48, n2 = 1.465 -> sin(phi) = sqrt(1.48^2 - 1.465^2) ≈ 0.210 -> phi ≈ 12.1°.",
    },
    {
        "formula_id": "F16_asi_cycle_time",
        "name": "Thời gian chu kỳ bus AS-i (bình thường và khi có bức điện lỗi)",
        "section_path": "Chương 4 > 4.6.6 Bảo toàn dữ liệu (AS-i)",
        "book_pages": [210, 211],
        "latex": "$T_{\\text{cycle}} = (N_{\\text{slaves}} + 2 + N_{\\text{err}}) \\times 25\\text{ bit} \\times 6\\,\\mu\\text{s/bit}$",
        "variables": {
            "N_slaves": "số trạm tớ (tối đa 31 trạm tớ)",
            "N_err": "số bức điện bị lỗi phải gửi lại trong 1 chu kỳ",
            "bit_time": "6 µs/bit (ứng với tốc độ 167 kbit/s)",
            "bits_per_exchange": "25 bit (gồm 14 bit gọi + nghỉ + 7 bit trả lời + nghỉ)",
        },
        "book_conventions": [
            "31 trạm tớ + 2 bức điện thông báo tham số = 33 bức điện -> 33 * 25 * 6 µs = 4.95 ms (<= 5 ms).",
            "1 bức điện lỗi/chu kỳ -> 34 * 25 * 6 µs = 5.1 ms.",
            "10 bức điện lỗi/chu kỳ -> 43 * 25 * 6 µs = 6.45 ms.",
        ],
        "keywords": ["AS-i", "chu kỳ bus", "4.95 ms", "5.1 ms", "6.45 ms", "31 trạm", "6 µs", "bức điện lỗi"],
        "python_template": "T_ms = (n_slaves + 2 + n_err) * 25 * 6e-6 * 1000.0",
        "worked_example": "31 trạm, 0 lỗi -> 4.95 ms; 1 lỗi -> 5.1 ms; 10 lỗi -> 6.45 ms.",
    },
    {
        "formula_id": "F17_ethernet_beb_and_slot",
        "name": "Thuật toán BEB (Binary Exponential Backoff) và xác suất xung đột Ethernet",
        "section_path": "Chương 4 > 4.8.5 Truy nhập bus & 4.8.6 Hiệu suất đường truyền Ethernet",
        "book_pages": [229, 230, 231],
        "latex": "Sau lần xung đột thứ $i$: chọn ngẫu nhiên số khe thời gian trong $[0, 2^i - 1]$ (tối đa $1023$ sau $i=10$; lỗi hệ thống sau 16 lần). Xác suất 2 trạm xung đột lần thứ $i$ ($i \\ge 2$): $p(i) = \\frac{p(i-1)}{2^{i-1}}$ với $p(1)=1$ (nếu đã xung đột lần 1) hoặc $p(2)=0.5, p(3)=0.125, p(4)=0.015625$.",
        "variables": {
            "i": "số lần xung đột liên tiếp",
            "slot_time": "khe thời gian = 512 bit-time (51.2 µs ở 10 Mbit/s)",
            "p_i": "xác suất 2 trạm tiếp tục xung đột tới lần thứ i",
        },
        "book_conventions": [
            "Số khe chờ tối đa dừng ở 1023 sau 10 lần xung đột; báo lỗi hệ thống sau 16 lần liên tiếp.",
            "Với 2 trạm đã xung đột lần 1: p(2) = 0.5, p(3) = 0.5/4 = 0.125, p(4) = 0.125/8 = 0.015625.",
        ],
        "keywords": ["BEB", "Binary Exponential Backoff", "khe thời gian", "512 bit", "1023", "16 lần", "xác suất xung đột"],
        "python_template": (
            "max_slots = min(2 ** i - 1, 1023)\n"
            "p = 0.5  # p(2)\n"
            "for k in range(3, i + 1):\n"
            "    p = p / (2 ** (k - 1))"
        ),
        "worked_example": "i=2 -> 0.5; i=3 -> 0.125; i=4 -> 0.015625.",
    },
    {
        "formula_id": "F18_ethernet_efficiency",
        "name": "Hiệu suất đường truyền tối ưu của mạng Ethernet",
        "section_path": "Chương 4 > 4.8.6 Hiệu suất đường truyền và tính năng thời gian thực",
        "book_pages": [230],
        "latex": "$\\text{Hiệu suất tối ưu} = \\frac{1}{1 + 2 e v l / (c n)}$",
        "variables": {
            "e": "số khe thời gian tranh chấp tối ưu trên một khung (hằng số Euler e ≈ 2.71828)",
            "v": "tốc độ truyền (bit/s)",
            "l": "chiều dài dây dẫn (mét)",
            "c": "tốc độ lan truyền tín hiệu (m/s, ≈ 2e8 m/s trên cáp)",
            "n": "chiều dài trung bình một khung (bit)",
        },
        "book_conventions": ["Tăng tốc độ v hoặc tăng chiều dài l làm giảm hiệu suất tối ưu; tăng chiều dài khung n làm tăng hiệu suất."],
        "keywords": ["hiệu suất tối ưu", "Ethernet", "2evl/cn", "khung 64 byte", "khung 1024 byte"],
        "python_template": "import math\neff = 1.0 / (1.0 + (2.0 * math.e * v * l) / (c_prop * n))",
        "worked_example": "v=10e6, l=1000m, c_prop=2e8, n=512 bit (64B) -> eff ≈ 1/(1 + 2*2.718*1e7*1000/(2e8*512)) ≈ 0.653.",
    },
]

# ==============================================================================
# 2. MA TRẬN SO SÁNH 12 CHUẨN MẠNG & VẬT LÝ (PROTOCOL_MATRIX.JSON)
# ==============================================================================
PROTOCOL_MATRIX: list[dict[str, Any]] = [
    {
        "card_id": "CARD_RS232",
        "entity": "RS-232",
        "category": "Chuẩn truyền dẫn vật lý (Chương 2.8)",
        "section_path": "Chương 2: Cơ sở kỹ thuật > 2.8 Kỹ thuật truyền dẫn > 2.8.2 RS-232",
        "book_pages": [85, 86, 87, 88, 89, 90],
        "pdf_pages": [100, 101, 102, 103, 104, 105],
        "attributes": {
            "Phương thức truyền dẫn": "Không đối xứng (đơn cực, so với đất)",
            "Mức điện áp logic": "Logic 0: +3V đến +15V; Logic 1: -15V đến -3V; vùng -3V..+3V không xác định",
            "Kiểu liên kết & chế độ truyền": "Điểm-điểm (DTE-DCE hoặc DTE-DTE), hai chiều toàn phần (full-duplex), tối thiểu 3 dây (TxD, RxD, GND)",
            "Tốc độ & chiều dài tối đa (theo sách)": "Thông dụng tới 19.2 kBd (30–50 m); modem mới tới 460 kBd (ngắt khó vượt 115.2 kBd)",
            "Số trạm tối đa": "2 thiết bị (1 bộ phát, 1 bộ thu)",
            "Giắc cắm cơ học": "DB-9 (EIA/TIA-574), DB-25, ALT-A (26 chân)",
            "Trở kháng & điện dung tải": "Trở kháng đầu vào 3–7 kΩ; điện dung tải tối đa 2500 pF; dòng ngắn mạch tối đa 500 mA",
        },
    },
    {
        "card_id": "CARD_RS422",
        "entity": "RS-422",
        "category": "Chuẩn truyền dẫn vật lý (Chương 2.8)",
        "section_path": "Chương 2: Cơ sở kỹ thuật > 2.8 Kỹ thuật truyền dẫn > 2.8.3 RS-422",
        "book_pages": [90, 91],
        "pdf_pages": [105, 106],
        "attributes": {
            "Phương thức truyền dẫn": "Chênh lệch đối xứng (2 dây A và B, không phụ thuộc đất, thêm dây đất C giữ V_CM)",
            "Mức điện áp logic": "Chênh lệch dương = logic 0, âm = logic 1; đầu ra có tải R_T=100Ω tối thiểu ±2V; độ nhạy đầu vào ±200 mV",
            "Điện áp chế độ chung V_CM": "-7V đến +7V",
            "Kiểu liên kết & chế độ truyền": "Điểm-điểm hoặc điểm-nhiều điểm (1 phát, tối đa 10 thu); 1 đôi dây -> simplex/half-duplex, 2 đôi dây -> full-duplex",
            "Chiều dài tối đa không bộ lặp": "Tới 1200 m",
            "Trở kháng đầu vào": "Tối thiểu 4 kΩ",
        },
    },
    {
        "card_id": "CARD_RS485",
        "entity": "RS-485",
        "category": "Chuẩn truyền dẫn vật lý (Chương 2.8)",
        "section_path": "Chương 2: Cơ sở kỹ thuật > 2.8 Kỹ thuật truyền dẫn > 2.8.4 RS-485",
        "book_pages": [91, 92, 93, 94, 95, 96, 97, 98],
        "pdf_pages": [106, 107, 108, 109, 110, 111, 112, 113],
        "attributes": {
            "Phương thức truyền dẫn": "Chênh lệch đối xứng (dây A, B + dây nối đất C), hỗ trợ chế độ tri-state",
            "Mức điện áp logic": "Đầu ra có tải 54Ω: ±1.5V..±5V; đầu vào nhận diện ±0.2V (±200 mV)..±5V",
            "Điện áp chế độ chung V_CM": "-7V đến +12V (rộng hơn RS-422)",
            "Kiểu liên kết & cấu hình": "Nhiều điểm (multipoint, chuẩn vật lý phổ biến nhất cho bus trường): 2 dây (half-duplex) hoặc 4 dây (full-duplex Master/Slave)",
            "Số trạm tối đa / đoạn": "32 tải đơn vị (UL) không bộ lặp; 64 trạm với 1/2 UL; 128 trạm với 1/4 UL",
            "Tốc độ & chiều dài tối đa": "Tối đa 10 Mbit/s (một số hệ 12 Mbit/s); chiều dài tối đa 1200 m không bộ lặp (ở tốc độ thấp <= 100 kbit/s); 10 Mbit/s chỉ ~12 m",
            "Trở kháng & trở đầu cuối": "Trở kháng đầu vào >= 12 kΩ (gấp 3 RS-422); trở đầu cuối 100–120 Ω đặt tại 2 đầu dây (chặn song song, RC hoặc chặn tin cậy fail-safe)",
        },
    },
    {
        "card_id": "CARD_MBP",
        "entity": "MBP (IEC 1158-2)",
        "category": "Chuẩn truyền dẫn vật lý (Chương 2.8)",
        "section_path": "Chương 2: Cơ sở kỹ thuật > 2.8 Kỹ thuật truyền dẫn > 2.8.5 MBP (IEC 1158-2)",
        "book_pages": [98, 99, 100],
        "pdf_pages": [113, 114, 115],
        "attributes": {
            "Tên đầy đủ & ứng dụng": "Manchester Coded, Bus-Powered — chuyên dùng điều khiển quá trình (hóa chất, lọc dầu), an toàn cháy nổ (mô hình FISCO, EEx ia/ib)",
            "Chế độ truyền & mã hóa bit": "Đồng bộ, mã hóa Manchester (triệt tiêu DC -> cho phép đồng tải nguồn trên cùng dây tín hiệu)",
            "Tốc độ truyền": "Cố định 31.25 kbit/s",
            "Mức tín hiệu & trở đầu cuối": "Chênh lệch đối xứng, biên độ 0.75–1 V, trở đầu cuối 100 Ω (RC)",
            "Cấu trúc mạng (Topology)": "Đường thẳng (trunk/spur), cây, hình sao hoặc phối hợp",
            "Số trạm & bộ lặp": "Tối đa 32 trạm/đoạn (thực tế 9–22 trạm trong vùng cháy nổ theo Bảng 2.6), tối đa 4 bộ lặp -> tổng tối đa 126 trạm; chiều dài đoạn tới 1900 m (tổng tới 9500 m)",
            "Ứng dụng tiêu biểu": "PROFIBUS-PA và Foundation Fieldbus H1",
        },
    },
    {
        "card_id": "CARD_PROFIBUS",
        "entity": "PROFIBUS (FMS / DP / PA)",
        "category": "Hệ thống bus tiêu biểu (Chương 4.1)",
        "section_path": "Chương 4: Các hệ thống bus tiêu biểu > 4.1 PROFIBUS",
        "book_pages": [134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 150, 151, 154, 157, 158],
        "pdf_pages": [149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 165, 166, 169, 172, 173],
        "attributes": {
            "Chuẩn hóa & phân loại": "DIN 19245 / EN 50170 / IEC 61158; 3 biến thể: PROFIBUS-FMS (cấp điều khiển), PROFIBUS-DP (cấp trường nhanh: DP-V0/V1/V2), PROFIBUS-PA (quá trình/cháy nổ)",
            "Lớp OSI thực hiện": "Lớp 1, 2 (FDL) và lớp 7 (FMS); DP và PA bỏ qua lớp 3–7 dùng giao diện sử dụng DDLM (tối ưu thời gian thực)",
            "Lớp vật lý & mã hóa bit": "DP/FMS: RS-485 (mã NRZ, không đồng bộ UART 11 bit), RS-485IS, cáp quang; PA: MBP IEC 1158-2 (mã Manchester, đồng tải nguồn, 31.25 kbit/s)",
            "Tốc độ & chiều dài (RS-485, Bảng 4.1)": "9.6 kbit/s – 12 Mbit/s: 9.6–93.75 kbit/s -> 1200 m; 187.5 kbit/s -> 1000 m; 500 kbit/s -> 400 m; 1500 kbit/s -> 200 m; 3/6/12 Mbit/s -> 100 m",
            "Số trạm & bộ lặp": "RS-485: tối đa 32 trạm/đoạn, tối đa 9 bộ lặp (10 đoạn), tổng tối đa 126 trạm (địa chỉ 0–126; 127 = broadcast). PA/MBP: tối đa 4 bộ lặp (9500 m)",
            "Truy nhập bus": "Kết hợp Token-Passing (giữa các trạm chủ Multi-Master) và Master/Slave (giữa trạm chủ và trạm tớ)",
            "Dịch vụ lớp 2 (FDL) & bức điện": "SDN, SDA, SRD, CSRD; 4 khung SD1 (10H), SD2 (68H, 1–246 byte), SD3 (A2H, 8 byte), SD4 (DCH, Token); ED=16H; HD = 4; DP-Slave tối đa 246 byte vào / 246 byte ra",
            "Tính năng đặc trưng": "Tệp cấu hình GSD; lệnh SYNC/FREEZE; DP-V1 thêm truyền không tuần hoàn & PROFIsafe; DP-V2 thêm DXB (tớ-tớ) & chế độ đẳng thời (isochronous)",
        },
    },
    {
        "card_id": "CARD_CAN",
        "entity": "CAN (CANopen / SDS)",
        "category": "Hệ thống bus tiêu biểu (Chương 4.2)",
        "section_path": "Chương 4: Các hệ thống bus tiêu biểu > 4.2 CAN",
        "book_pages": [161, 162, 163, 164, 165, 168, 169, 170, 171, 172],
        "pdf_pages": [176, 177, 178, 179, 180, 183, 184, 185, 186, 187],
        "attributes": {
            "Nguồn gốc & chuẩn hóa": "Bosch & Intel, chuẩn quốc tế ISO 11898; phiên bản CAN2.0A (Standard 11-bit ID) và CAN2.0B (Extended 29-bit ID)",
            "Lớp OSI thực hiện": "Lớp 1 (phần trên) và Lớp 2 (MAC + LLC); lớp 7 do các hệ dựa trên CAN định nghĩa (CANopen, DeviceNet, SDS)",
            "Cấu trúc mạng & chiều dài": "Đường thẳng (trunk/drop, đường nhánh < 0.3 m), đôi dây xoắn (ISO 11898 / sách ghi kết hợp RS-485) hoặc cáp quang; thông thường ~64 trạm",
            "Tốc độ & khoảng cách": "Tối đa 1 Mbit/s ở 40 m; 50 kbit/s ở 1000 m",
            "Cơ chế giao tiếp & định địa chỉ": "Hướng đối tượng (theo mã căn cước IDENTIFIER, không đánh địa chỉ trạm), lọc thông báo (Message Filtering), hỗ trợ Multi-Master",
            "Truy nhập bus": "CSMA/CA phân xử theo từng bit (mức trội bit 0 lấn át mức lặn bit 1; mã căn cước càng nhỏ mức ưu tiên càng cao)",
            "Cấu trúc khung & dữ liệu": "4 loại khung: DATA FRAME (0–8 byte dữ liệu), REMOTE FRAME, ERROR FRAME, OVERLOAD FRAME; mã hóa NRZ + nhồi bit sau 5 bit giống nhau",
            "Bảo toàn dữ liệu": "Giám sát bit + CRC 15 bit (G = x^15+x^14+x^10+x^8+x^7+x^4+x^3+1) + nhồi bit + kiểm soát khung; phát hiện tới 5 bit lỗi ngẫu nhiên, lỗi chùm <15 bit, tỉ lệ lỗi còn lại < 4.7*10^-11",
        },
    },
    {
        "card_id": "CARD_DEVICENET",
        "entity": "DeviceNet",
        "category": "Hệ thống bus tiêu biểu (Chương 4.3)",
        "section_path": "Chương 4: Các hệ thống bus tiêu biểu > 4.3 DeviceNet",
        "book_pages": [174, 175, 176, 177, 178, 179, 180],
        "pdf_pages": [189, 190, 191, 192, 193, 194, 195],
        "attributes": {
            "Nền tảng & tổ chức": "Allen-Bradley phát triển trên nền CAN (chỉ dùng khung chuẩn 11-bit), quản lý bởi ODVA, IEC 62026-3",
            "Cấu trúc mạng & tốc độ": "Đường trục/đường nhánh (nhánh < 6 m); 3 tốc độ: 125 kbit/s (500 m), 250 kbit/s (250 m), 500 kbit/s (100 m)",
            "Số trạm & định địa chỉ": "Tối đa 64 trạm (MAC-ID 0–63), hỗ trợ thay nóng khi đang đóng nguồn; địa chỉ thuộc tính: MAC-ID : Object Class : Instance : Attribute",
            "Cơ chế giao tiếp": "Mô hình Producer/Consumer, hỗ trợ cả Peer-to-Peer lẫn Master/Slave; truyền theo sự kiện (Change of State), chu kỳ (Cyclic), hỏi tuần tự (Polling), quét đồng loạt (Strobing)",
            "Thông báo & đối tượng": "Explicit Messaging (thông báo rõ ràng) & I/O Messaging; mô hình đối tượng (Identity, Message Router, DeviceNet, Assembly, Connection, Parameter, Application); 4 nhóm mã căn cước 11-bit (Bảng 4.5)",
        },
    },
    {
        "card_id": "CARD_MODBUS",
        "entity": "Modbus & Modbus Plus",
        "category": "Hệ thống bus tiêu biểu (Chương 4.4)",
        "section_path": "Chương 4: Các hệ thống bus tiêu biểu > 4.4 Modbus",
        "book_pages": [182, 183, 184, 185, 186, 187, 188, 189, 190, 191, 192],
        "pdf_pages": [197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207],
        "attributes": {
            "Phạm vi OSI": "Giao thức lớp 7 (ứng dụng) do Modicon (Schneider) phát triển; chạy trên RS-232, RS-485, TCP/IP, MAP hoặc Modbus Plus",
            "Cơ chế giao tiếp & địa chỉ": "Master/Slave yêu cầu–đáp ứng (trên Modbus Plus hỗ trợ Peer-to-Peer ở lớp dưới); địa chỉ 0–247 (0 = broadcast, 1–247 = trạm tớ)",
            "Hai chế độ truyền chuẩn": "ASCII (ký tự 7 bit, bắt đầu ':', kết thúc CR+LF, nghỉ giữa ký tự <= 1s, kiểm lỗi LRC 8 bit) và RTU (ký tự 8 bit truyền dòng liên tục, khoảng lặng đầu/cuối >= 3.5 thời gian ký tự, nghỉ giữa khung > 1.5 ký tự = lỗi, kiểm lỗi CRC 16 bit)",
            "Mã hàm tiêu biểu (Bảng 4.8)": "Mã yêu cầu 1–127 (lỗi đặt bit cao nhất = 1): 01 Read Coil Status, 02 Read Input Status, 03 Read Holding Registers, 04 Read Input Registers, 05 Force Single Coil, 06 Preset Single Register, 15 Force Multiple Coils, 16 Preset Multiple Registers",
            "Modbus Plus": "Đôi dây xoắn RS-485, tối đa 500 m không bộ lặp (sách), tốc độ tới 1 Mbit/s, truy nhập Token-Passing, đóng gói qua khung LLC -> MAC -> HDLC (CRC 2 byte ở lớp HDLC)",
        },
    },
    {
        "card_id": "CARD_INTERBUS",
        "entity": "INTERBUS",
        "category": "Hệ thống bus tiêu biểu (Chương 4.5)",
        "section_path": "Chương 4: Các hệ thống bus tiêu biểu > 4.5 INTERBUS",
        "book_pages": [193, 194, 195, 196, 197, 198, 199, 200, 201],
        "pdf_pages": [208, 209, 210, 211, 212, 213, 214, 215, 216],
        "attributes": {
            "Nguồn gốc & lớp OSI": "Phoenix Contact (DIN 19258 / EN 50254 / IEC 61158); thực hiện lớp 1 (PHY), lớp 2 (BLL + PDL), lớp 7 (PMS — tập con của MMS)",
            "Cấu trúc mạng (Topology)": "Mạch vòng tích cực (active ring) 2 cấp (mạch vòng chính + bus ngoại vi/bus lắp đặt/bus xa); đường đi và về nằm trong 1 cáp duy nhất (nhìn như đường thẳng/cây); mỗi trạm như 1 bộ lặp",
            "Truyền dẫn, tốc độ & phạm vi": "Đôi dây xoắn RS-485 (5 dây gồm dây đất), mã NRZ, full-duplex; 500 kbit/s: tối đa 400 m giữa 2 trạm, tổng chiều dài tới 13 km, tối đa 256 trạm; INTERBUS-Loop dùng mã Manchester đồng tải nguồn",
            "Cơ chế giao tiếp & truy nhập bus": "Master/Slave kết hợp TDMA bằng khung tổng hợp (summation frame) / thanh ghi dịch chuyển (shift register); gán địa chỉ tự động theo vị trí vật lý; lỗi định vị ngay giữa 2 trạm kề cận",
            "Cấu trúc khung & bảo toàn": "Lớp 2: Loopback (2B) + Dữ liệu sử dụng (0–512B) + CRC (2B) + CNTR (2B); lớp 1 thêm 5 bit/ký tự; rỗi > 20 ms coi như lỗi -> về trạng thái an toàn",
        },
    },
    {
        "card_id": "CARD_ASI",
        "entity": "AS-i (Actuator Sensor Interface)",
        "category": "Hệ thống bus tiêu biểu (Chương 4.6)",
        "section_path": "Chương 4: Các hệ thống bus tiêu biểu > 4.6 AS-i",
        "book_pages": [203, 204, 205, 206, 207, 208, 209, 210, 211],
        "pdf_pages": [218, 219, 220, 221, 222, 223, 224, 225, 226],
        "attributes": {
            "Mục đích & lớp OSI": "Chuyên nối cảm biến và cơ cấu chấp hành nhị phân (số) với cấp điều khiển; toàn bộ xử lý gói gọn trong lớp 1 (lớp vật lý)",
            "Cấu trúc mạng & cáp truyền": "Tùy ý (đường thẳng, cây, sao), KHÔNG cần trở đầu cuối; cáp 2 dây đồng tải nguồn (cáp dẹt vàng AS-i hoặc cáp tròn, dòng >= 2A, 24V DC theo sách); tối đa 100 m không bộ lặp",
            "Số trạm & tốc độ": "1 trạm chủ + tối đa 31 trạm tớ (mỗi trạm tớ 4 I/O -> 124 kênh vào số và 124 kênh ra số); tốc độ cố định 167 kbit/s (thời gian bit = 6 µs); chu kỳ tối đa <= 5 ms (4.95 ms với 31 trạm)",
            "Truy nhập bus & khung bức điện": "Master/Slave polling thuần túy; lời gọi trạm chủ cố định 14 bit (gồm 5 bit địa chỉ A4..A0 + 5 bit thông tin), trả lời trạm tớ cố định 7 bit (4 bit dữ liệu S3..S0); 9 loại lệnh gọi (Hình 4.30)",
            "Mã hóa bit & bảo toàn dữ liệu": "Mã hóa APM (Alternate Pulse Modulation — kết hợp Manchester + AFP, dạng gần hình sin, triệt tiêu DC đồng tải nguồn); kiểm lỗi ở lớp 1 bằng parity + giám sát dạng xung (lấy mẫu 16 lần/bit), HD = 2",
        },
    },
    {
        "card_id": "CARD_FF_H1",
        "entity": "Foundation Fieldbus (H1)",
        "category": "Hệ thống bus tiêu biểu (Chương 4.7)",
        "section_path": "Chương 4: Các hệ thống bus tiêu biểu > 4.7 Foundation Fieldbus",
        "book_pages": [212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223],
        "pdf_pages": [227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238],
        "attributes": {
            "Phạm vi & lớp OSI": "Chuẩn IEC 61158 cho điều khiển quá trình (hóa chất, dầu khí, an toàn cháy nổ); lớp 1 (IEC 1158-2), lớp 2 (DLL), lớp 7 (FAS + FMS); trên lớp 7 là Function Block (FB) & DDL",
            "Lớp vật lý, tốc độ & cáp (Bảng 4.9)": "Tốc độ H1 cố định 31.25 kbit/s, mã Manchester đồng bộ, đồng tải nguồn 9–32V DC, biên độ tín hiệu 0.75–1.0 V; cáp loại A (STP #18 AWG) 1900 m, B 1200 m, C 400 m, D 200 m",
            "Cấu trúc mạng & số trạm": "Điểm-điểm, đường trục/đường nhánh (spur 1–120 m), daisy-chain, hình sao; tối đa 32 trạm/đoạn, tối đa 4 bộ lặp -> tổng 9500 m và lên tới 240 trạm",
            "Truy nhập bus & giao tiếp": "Kết hợp Master/Slave, Token Passing và TDMA dưới quyền điều phối của LAS (Link Active Scheduler): giao tiếp lập lịch (Compel Data CD -> Publisher/Subscriber) và không lập lịch (Pass Token PT theo Live List -> Client/Server, Report Distribution)",
            "Cấu trúc ứng dụng": "Khối tài nguyên (Resource Block), Khối biến đổi (Transducer Block), Khối chức năng (AI, AO, DI, DO, PID, PD, CS, ML, RA, B) cho phép chạy vòng điều khiển kín ngay dưới cấp trường; dữ liệu tối đa 251 byte/khung",
        },
    },
    {
        "card_id": "CARD_ETHERNET",
        "entity": "Ethernet / Fast Ethernet / HSE / Industrial Ethernet",
        "category": "Hệ thống bus tiêu biểu (Chương 4.8)",
        "section_path": "Chương 4: Các hệ thống bus tiêu biểu > 4.8 Ethernet",
        "book_pages": [224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237],
        "pdf_pages": [239, 240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252],
        "attributes": {
            "Chuẩn hóa & lớp OSI": "IEEE 802.3 (chỉ định nghĩa lớp 1 vật lý + lớp con 2a MAC; 2b LLC là 802.2); lớp trên thường dùng TCP/IP; Fast Ethernet = IEEE 802.3u (100 Mbit/s); HSE = IEC 61158 trên Fast Ethernet",
            "Các loại cáp 10 Mbit/s (Bảng 4.10)": "10BASE5 (đồng trục dầy, 500 m, 100 trạm, bus), 10BASE2 (đồng trục mỏng, 200 m theo sách, 30 trạm, bus), 10BASE-T (đôi dây xoắn, 100 m, 1024 trạm, hình sao qua hub/switch), 10BASE-F (cáp quang, 2000 m, 1024 trạm, sao/cây/daisy-chain)",
            "Các loại cáp Fast Ethernet 100 Mbit/s (Bảng 4.11)": "100BASE-T4 (4 đôi UTP hạng 3, 100 m, mã 3 mức), 100BASE-TX (2 đôi hạng 5, 100 m, mã 4B5B, full-duplex), 100BASE-FX (2 sợi quang đa chế độ, 2000 m, full-duplex)",
            "Truy nhập bus & mã hóa": "CSMA/CD với thuật toán chờ BEB (khe 512 bit, tối đa 1023 khe sau 10 xung đột, lỗi sau 16 lần); 10 Mbit/s dùng mã Manchester đồng bộ (+0.85V / -0.85V); dùng Switch để phân vùng xung đột cải thiện thời gian thực",
            "Khung MAC IEEE 802.3": "Mở đầu 7B (55H) + SFD 1B (D5H) + ĐC đích 6B + ĐC nguồn 6B + Độ dài/Kiểu gói 2B (0800H=IP, 0806H=ARP) + Dữ liệu 46–1500B (+ PAD) + FCS CRC-32 4B; khung tối thiểu 64 byte (512 bit)",
            "HSE & Industrial Ethernet (Bảng 4.12)": "HSE (100 Mbit/s, TCP/UDP/IP, DHCP, SNTP, SNMP, dự phòng mạng/thiết bị LRE, FFB) làm bus hệ thống cho FF H1; Industrial Ethernet chịu 0–60°C, vỏ công nghiệp, nguồn 24 VDC, dự phòng tích hợp",
        },
    },
]


def verify_formulas_python() -> list[dict[str, Any]]:
    """Tự kiểm chứng các công thức chính trong FORMULAS bằng Python để đảm bảo 0 lỗi số học."""
    checks: list[dict[str, Any]] = []

    # F01: Hello 5 ký tự = 40 bit
    checks.append({"id": "F01", "ok": 5 * 8 == 40 and int(math.log2(16)) == 4 and int(math.log2(256)) == 8})
    # F03: T_s với l=1000m = 5 us
    checks.append({"id": "F03", "ok": abs(1000 / 200_000_000 - 5e-6) < 1e-12})
    # F04: Fast Ethernet 100Mbit/s, 100m -> 100 bit
    checks.append({"id": "F04", "ok": (100 * 100_000_000) / 100_000_000 == 100})
    # F05: CSMA/CA 1Mbit/s -> 100m
    checks.append({"id": "F05", "ok": 100_000_000 / 1_000_000 == 100})
    # F06: MTBF n=100, v=1200, R=1e-6 -> ~0.964 ngày
    t_days = 100 / (1200 * 1e-6) / 86400
    checks.append({"id": "F06", "ok": abs(t_days - 0.9645) < 0.01})
    # F08: Hiệu suất E ví dụ 1, 2, 3
    e1 = 8 * (0.999 ** 11) / 11
    e2 = 8 * (0.999 ** 24) / 24
    e3 = 8 * (0.999 ** 19) / 19
    checks.append({"id": "F08", "ok": abs(e1 - 0.72) < 0.002 and abs(e2 - 0.325) < 0.002 and abs(e3 - 0.413) < 0.002})
    # F10: CRC I=110101, G=1011 -> R=111
    buf = list("110101" + "000")
    for i in range(6):
        if buf[i] == "1":
            for j, g in enumerate("1011"):
                buf[i + j] = "0" if buf[i + j] == g else "1"
    checks.append({"id": "F10", "ok": "".join(buf[-3:]) == "111"})
    # F11: Bit stuffing 0111111 -> 01111101
    out, cnt = [], 0
    for b in "0111111":
        out.append(b)
        cnt = cnt + 1 if b == "1" else 0
        if cnt == 5:
            out.append("0")
            cnt = 0
    checks.append({"id": "F11", "ok": "".join(out) == "01111101"})
    # F16: AS-i 33/34/43 * 25 * 6us = 4.95 / 5.1 / 6.45 ms
    t0 = 33 * 25 * 6e-6 * 1000
    t1 = 34 * 25 * 6e-6 * 1000
    t10 = 43 * 25 * 6e-6 * 1000
    checks.append({"id": "F16", "ok": abs(t0 - 4.95) < 1e-6 and abs(t1 - 5.1) < 1e-6 and abs(t10 - 6.45) < 1e-6})
    # F17: BEB p(2)=0.5, p(3)=0.125, p(4)=0.015625
    p2 = 0.5
    p3 = p2 / (2 ** 2)
    p4 = p3 / (2 ** 3)
    checks.append({"id": "F17", "ok": p3 == 0.125 and p4 == 0.015625})

    return checks


def append_protocol_cards_to_chunks() -> tuple[int, int]:
    """
    Chuyển 12 thẻ protocol_card thành 12 Parent + 12 Child (chunk_type='protocol_card')
    và gắn idempotent vào cuối parents.jsonl & children.jsonl.
    """
    parents_path = OUT_DIR / "parents.jsonl"
    children_path = OUT_DIR / "children.jsonl"

    # Đọc bản hiện có và lọc bỏ các protocol_card cũ (nếu chạy lại) để đảm bảo idempotent 100%
    parents = [
        json.loads(l)
        for l in parents_path.read_text(encoding="utf-8").splitlines()
        if l.strip() and not json.loads(l)["parent_id"].startswith("PCARD_")
    ]
    children = [
        json.loads(l)
        for l in children_path.read_text(encoding="utf-8").splitlines()
        if l.strip() and json.loads(l).get("chunk_type") != "protocol_card"
    ]

    added_p = 0
    added_c = 0

    for card in PROTOCOL_MATRIX:
        pid = f"PCARD_{card['card_id'].replace('CARD_', '')}"
        cid = f"CCARD_{card['card_id'].replace('CARD_', '')}"
        lines = [f"**Hồ sơ tổng hợp chuẩn: {card['entity']}** ({card['category']})", ""]
        lines.append("| Thuộc tính | Thông số theo giáo trình |")
        lines.append("|---|---|")
        for k, v in card["attributes"].items():
            lines.append(f"| {k} | {v} |")
        raw_md = "\n".join(lines)

        embed_t, bm25_t, llm_t = build_tri_view(
            chunk_type="protocol_card",
            section_path=card["section_path"],
            book_pages=card["book_pages"],
            raw_llm_content=raw_md,
            entities=[card["entity"]],
            corrections=[],
        )

        # Với embed_text của protocol_card, chuyển bảng 2 cột sang dạng câu gọn gàng dễ search
        row_sentences = [f"Tổng hợp thông số kỹ thuật {card['entity']} ({card['category']}):"]
        for k, v in card["attributes"].items():
            row_sentences.append(f"- {k}: {v}.")
        page_label = f"Trang {card['book_pages'][0]}–{card['book_pages'][-1]}"
        embed_t = f"[{card['section_path']} | {page_label} | Bảng tổng hợp giao thức]\n" + "\n".join(row_sentences)
        bm25_t = f"{card['entity']} {card['section_path']} " + " ".join(
            f"{k} {v}" for k, v in card["attributes"].items()
        )

        parents.append(
            {
                "parent_id": pid,
                "chapter": card["section_path"].split(" > ")[0],
                "section_code": "card",
                "section_path": card["section_path"],
                "protocol_entities": [card["entity"]],
                "book_pages": card["book_pages"],
                "pdf_pages": card["pdf_pages"],
                "child_ids": [cid],
                "prev_parent_id": None,
                "next_parent_id": None,
                "has_correction": False,
                "correction_ids": [],
                "token_count_llm": est_tokens(llm_t),
                "llm_text": llm_t,
            }
        )
        children.append(
            {
                "chunk_id": cid,
                "parent_id": pid,
                "chunk_type": "protocol_card",
                "chapter": card["section_path"].split(" > ")[0],
                "section_code": "card",
                "section_path": card["section_path"],
                "protocol_entities": [card["entity"]],
                "book_pages": card["book_pages"],
                "pdf_pages": card["pdf_pages"],
                "has_formula": False,
                "has_correction": False,
                "correction_ids": [],
                "corrections": [],
                "token_count_embed": est_tokens(embed_t),
                "token_count_llm": est_tokens(llm_t),
                "embed_text": embed_t,
                "bm25_text": bm25_t,
                "llm_text": llm_t,
            }
        )
        added_p += 1
        added_c += 1

    with parents_path.open("w", encoding="utf-8") as f:
        for p in parents:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with children_path.open("w", encoding="utf-8") as f:
        for c in children:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    return added_p, added_c


def run_structured_kb() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks = verify_formulas_python()
    assert all(c["ok"] for c in checks), f"Formula verification failed: {checks}"

    (OUT_DIR / "formulas.json").write_text(
        json.dumps(FORMULAS, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "protocol_matrix.json").write_text(
        json.dumps(PROTOCOL_MATRIX, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    added_p, added_c = append_protocol_cards_to_chunks()
    summary = {
        "formulas_count": len(FORMULAS),
        "formulas_verified_all_ok": all(c["ok"] for c in checks),
        "protocol_cards_count": len(PROTOCOL_MATRIX),
        "protocol_cards_added_to_chunks": {"parents": added_p, "children": added_c},
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    run_structured_kb()
