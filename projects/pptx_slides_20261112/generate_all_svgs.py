import glob
import os
import xml.sax.saxutils as sx

PROJ_DIR = r"d:\download\NTN_DRL_Project_Hoan_Chinh (1)\NTN_DRL_Project\projects\pptx_slides_20261112"
SVG_DIR = os.path.join(PROJ_DIR, "svg_output")
os.makedirs(SVG_DIR, exist_ok=True)

W, H = 1280, 720
TOTAL = 17

# Plain white academic theme: dark slate text, neutral borders, one navy accent
BG = "#FFFFFF"
INK = "#111827"
BODY = "#374151"
MUTE = "#6B7280"
LINE = "#D1D5DB"
SOFT = "#F3F4F6"
ACC = "#1F4E79"
FONT = "Arial, Helvetica, sans-serif"

# Inline formulas (compiled to native PowerPoint Office Math <m:oMath>)
F_RUAV = r"R_{\mathrm{UAV}} = \min\left( \sum_{u \in \mathcal{U}_i} R_u^{\mathrm{RF}}, C_{\mathrm{FSO}} \right)"
F_SINR = r"\mathrm{SINR}_u = \frac{P_u g_u}{\sigma^2 + \sum_{j \neq i} P_j g_{u,j}}"
F_RRF = r"R_u^{\mathrm{RF}} = B \log_2(1 + \mathrm{SINR}_u)"
F_LFSO = r"L_{\mathrm{FSO}} = L_{\mathrm{geo}} + L_{\mathrm{cloud}} + L_{\mathrm{turb}} + L_{\mathrm{point}}"
F_LCLOUD = r"L_{\mathrm{cloud}} = \exp\left( -\int \alpha_{\mathrm{ext}}(\mathrm{CLWC}(z)) dz \right)"
F_CFSO = r"C_{\mathrm{FSO}}"
F_LCL = r"L_{\mathrm{cloud}}"
F_REWARD = r"r_t = w_1 \bar{R} - w_2 P_{\mathrm{energy}} + w_3 J - w_4 \mathrm{Pen}"
F_DDQN = r"y_t = r + \gamma Q(s^\prime, \arg\max_{a^\prime} Q(s^\prime, a^\prime; \theta); \theta^-)"
F_DUEL = r"Q(s, a) = V(s) + \left[ A(s, a) - \mathrm{mean}(A) \right]"
F_PHOVER = r"P_{\mathrm{hover}}"
F_PMOVE = r"P_{\mathrm{move}}"
F_PU = r"P_u"
F_GU = r"g_u"
F_LGEO = r"L_{\mathrm{geo}}"
F_LTURB = r"L_{\mathrm{turb}}"
F_LPOINT = r"L_{\mathrm{point}}"


def T(x, y, s, size=16, fill=BODY, weight="normal", anchor="start"):
    a = f' text-anchor="{anchor}"' if anchor != "start" else ""
    w = f' font-weight="{weight}"' if weight != "normal" else ""
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}"{w}{a}>{sx.escape(s)}</text>'


def frame(x, y, w, h):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#FFFFFF" stroke="{LINE}" stroke-width="1"/>'


def img(name, x, y, w, h):
    return f'<image href="../images/{name}" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="xMidYMid meet"/>'


def pic(name, x, y, w, h, pad=6):
    return frame(x, y, w, h) + "\n  " + img(name, x + pad, y + pad, w - 2 * pad, h - 2 * pad)


def band(y, h, text, size=17, x=60, w=1160, color=INK):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{SOFT}"/>' + T(x + 20, y + h / 2 + 6, text, size, color)


def item(x, y, head, sub, num=None):
    out = []
    tx = x
    if num:
        out.append(T(x, y + 6, num, 30, ACC, "bold"))
        tx = x + 48
    out.append(T(tx, y, head, 20, INK, "bold"))
    out.append(T(tx, y + 28, sub, 15, MUTE))
    return "\n  ".join(out)


def page(n, tag, title, body):
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" lang="vi-VN" font-family="{FONT}">
  <rect width="{W}" height="{H}" fill="{BG}"/>
  {T(60, 52, tag, 13, ACC, "bold")}
  {T(60, 92, title, 30, INK, "bold")}
  <line x1="60" y1="112" x2="1220" y2="112" stroke="{LINE}" stroke-width="1"/>
  {body}
  <line x1="60" y1="676" x2="1220" y2="676" stroke="{LINE}" stroke-width="1"/>
  {T(60, 698, "PBL3 — Tối ưu vị trí UAV trong mạng NTN bằng DRL", 11, MUTE)}
  {T(1220, 698, f"{n} / {TOTAL}", 11, MUTE, "normal", "end")}
</svg>"""


# ---------------------------------------------------------------- 1 cover
def s01():
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" lang="vi-VN" font-family="{FONT}">
  <rect width="{W}" height="{H}" fill="{BG}"/>
  {img("logo_bkdn.png", 70, 50, 84, 84)}
  {img("logo_khoa.png", 1126, 50, 84, 84)}
  {T(640, 82, "ĐẠI HỌC ĐÀ NẴNG — TRƯỜNG ĐẠI HỌC BÁCH KHOA", 15, INK, "bold", "middle")}
  {T(640, 110, "Khoa Điện tử và Trí tuệ nhân tạo", 14, MUTE, "normal", "middle")}
  {T(640, 232, "BÁO CÁO TIẾN ĐỘ PBL3", 14, ACC, "bold", "middle")}
  {T(640, 296, "Tối ưu hóa vị trí UAV trong mạng phi mặt đất (NTN)", 36, INK, "bold", "middle")}
  {T(640, 346, "bằng học tăng cường sâu (DRL)", 30, ACC, "normal", "middle")}
  <line x1="440" y1="400" x2="840" y2="400" stroke="{LINE}" stroke-width="1"/>
  {T(200, 460, "Giảng viên hướng dẫn", 13, MUTE)}
  {T(200, 492, "TS. Đào Duy Tuấn", 20, INK, "bold")}
  {T(700, 460, "Sinh viên thực hiện (Nhóm 7)", 13, MUTE)}
  {T(700, 492, "Võ Huy Hùng", 18, INK)}
  {T(1000, 492, "106230014", 18, BODY)}
  {T(700, 524, "Lê Nguyễn Trường Giang", 18, INK)}
  {T(1000, 524, "106230009", 18, BODY)}
  {T(700, 556, "Nguyễn Bá Minh Nhật", 18, INK)}
  {T(1000, 556, "106230020", 18, BODY)}
  {T(640, 650, "Đà Nẵng, tháng 11 / 2026", 13, MUTE, "normal", "middle")}
</svg>"""


# ---------------------------------------------------------------- 2 TOC
def s02():
    items = [
        ("Giới thiệu và mục tiêu", "Slide 3 – 5"),
        ("Các nghiên cứu liên quan", "Slide 6"),
        ("Phương pháp và thuật toán đề xuất", "Slide 7 – 10"),
        ("Mô hình mô phỏng", "Slide 11 – 12"),
        ("Đánh giá kết quả", "Slide 13 – 14"),
        ("Kết luận và hướng cải tiến", "Slide 15"),
        ("Kế hoạch dự kiến", "Slide 16"),
    ]
    rows = []
    for i, (title, sr) in enumerate(items):
        y = 176 + i * 60
        rows.append(T(100, y, str(i + 1), 26, ACC, "bold"))
        rows.append(T(160, y, title, 23, INK))
        rows.append(T(1180, y, sr, 16, MUTE, "normal", "end"))
        rows.append(f'<line x1="100" y1="{y + 20}" x2="1180" y2="{y + 20}" stroke="{LINE}" stroke-width="1"/>')
    rows.append(band(596, 56, "Trạng thái hiện tại: hoàn thiện mô phỏng 2 tầng, Double DQN (1.681 Gbps), Dashboard demo và 19/19 unit test.", 16))
    return page(2, "Mục lục", "Nội dung trình bày", "\n  ".join(rows))


# ---------------------------------------------------------------- 3 context
def s03():
    b = [
        pic("NTN.JPG", 60, 150, 680, 352, 6),
        T(60, 530, "Mạng phi mặt đất tích hợp vệ tinh, HAP, UAV và người dùng mặt đất", 13, MUTE),
        item(780, 200, "Mạng NTN trong 6G", "Vệ tinh – HAP – UAV – mặt đất"),
        item(780, 290, "UAV làm trạm gốc di động", "Phủ sóng nơi đông người, vùng thiên tai"),
        item(780, 380, "FSO backhaul lên HAP", "Liên kết quang, băng thông cỡ Gbps"),
        item(780, 470, "Cần quyết định vị trí", "Vị trí UAV quyết định thông lượng và pin"),
        band(570, 70, "Câu hỏi của đề tài: UAV nên bay đến đâu để mạng tốt nhất mà tốn ít pin nhất?", 18),
    ]
    return page(3, "1. Giới thiệu và mục tiêu", "Bối cảnh nghiên cứu", "\n  ".join(b))


# ---------------------------------------------------------------- 4 problem
def s04():
    b = [
        pic("map_preview.png", 60, 140, 500, 500, 8),
        T(310, 664, "Bản đồ mô phỏng: 3 UAV, 200 người dùng, trường mây", 12, MUTE, "normal", "middle"),
        item(640, 200, "Kênh quang FSO bị mây làm suy hao", "Thông lượng bị giới hạn ở backhaul", "1"),
        item(640, 310, "Pin của UAV có hạn", "Bay nhiều thì tốn năng lượng", "2"),
        item(640, 420, "Người dùng thay đổi liên tục", "Thuật toán cổ điển tính quá chậm", "3"),
        f'<rect x="640" y="540" width="580" height="100" fill="{SOFT}"/>',
        T(660, 584, "Cần thuật toán quyết định nhanh", 19, INK, "bold"),
        T(660, 614, "và thích ứng được: học tăng cường sâu.", 17, BODY),
    ]
    return page(4, "1. Giới thiệu và mục tiêu", "Vấn đề cần giải quyết", "\n  ".join(b))


# ---------------------------------------------------------------- 5 goals
def s05():
    cols = [
        ("> 1.5", "Gbps", "Thông lượng mạng", "Hiện tại: 1.681 Gbps"),
        ("> 3.0", "Mbit/J", "Hiệu quả năng lượng", "Hiện tại: 3.161 Mbit/J"),
        ("0.1–0.8", "g/m³", "Mật độ mây (CLWC)", "Đã đưa vào mô phỏng"),
        ("< 0.1", "ms", "Độ trễ quyết định", "Hiện tại: 0.046 ms"),
    ]
    b = []
    for i, (num, unit, label, now) in enumerate(cols):
        x = 60 + i * 295
        b.append(T(x, 240, num, 56, ACC, "bold"))
        b.append(T(x, 280, unit, 20, MUTE))
        b.append(T(x, 360, label, 21, INK, "bold"))
        b.append(f'<line x1="{x}" y1="388" x2="{x + 250}" y2="388" stroke="{LINE}" stroke-width="1"/>')
        b.append(T(x, 422, now, 16, BODY))
    b.append(f'<rect x="60" y="490" width="1160" height="110" fill="{SOFT}"/>')
    b.append(T(84, 536, "Mục tiêu: UAV tự chọn vị trí để tăng thông lượng, tiết kiệm năng lượng", 19, INK))
    b.append(T(84, 568, "và tránh vùng mây dày.", 19, INK))
    b.append(T(60, 640, "Kịch bản kiểm thử: 3 UAV, 200 người dùng, 10 seed riêng", 15, MUTE))
    return page(5, "1. Giới thiệu và mục tiêu", "Mục tiêu và chỉ số đánh giá", "\n  ".join(b))


# ---------------------------------------------------------------- 6 related work
def s06():
    rows = [
        ("Tối ưu lồi (SCA)", "Wu et al., IEEE TWC 2018", "Tính toán nặng, khó chạy thời gian thực"),
        ("Heuristic / Greedy", "Alzenad et al., IEEE WCL 2017", "Trễ 15.7 ms mỗi bước, dễ kẹt cực trị cục bộ"),
        ("DRL đơn lớp (DQN, DDPG)", "Wang et al., IEEE TCCN 2021", "Chỉ xét RF, bỏ qua FSO và mây"),
    ]
    b = [
        T(60, 168, "Hướng nghiên cứu", 14, MUTE, "bold"),
        T(400, 168, "Công trình", 14, MUTE, "bold"),
        T(740, 168, "Hạn chế", 14, MUTE, "bold"),
        f'<line x1="60" y1="184" x2="1220" y2="184" stroke="{INK}" stroke-width="1.5"/>',
    ]
    for i, (a, c, d) in enumerate(rows):
        y = 236 + i * 78
        b += [
            T(60, y, a, 20, INK, "bold"),
            T(400, y, c, 18, BODY),
            T(740, y, d, 18, BODY),
            f'<line x1="60" y1="{y + 30}" x2="1220" y2="{y + 30}" stroke="{LINE}" stroke-width="1"/>',
        ]
    b.append(f'<rect x="60" y="478" width="1160" height="84" fill="{SOFT}"/>')
    b += [
        T(80, 528, "Đề tài này (D3QN)", 20, ACC, "bold"),
        T(400, 528, "Dueling Double DQN", 18, INK),
        T(740, 528, "Xét đồng thời RF, FSO, mây và năng lượng bay", 18, INK),
    ]
    b.append(T(60, 612, "Khoảng trống: chưa có công trình xét đồng thời FSO backhaul,", 17, BODY))
    b.append(T(60, 640, "mây và năng lượng bay cho đội UAV.", 17, BODY))
    return page(6, "2. Các nghiên cứu liên quan", "So sánh với các hướng tiếp cận khác", "\n  ".join(b))


# ---------------------------------------------------------------- 7 architecture
def s07():
    def box(x, y, w, h, label, strong=False):
        f = SOFT if strong else "#FFFFFF"
        return (
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{f}" stroke="{INK}" stroke-width="1.2"/>'
            + T(x + w / 2, y + h / 2 + 6, label, 16, INK, "bold" if strong else "normal", "middle")
        )

    d = 'stroke="#6B7280" stroke-width="1.5" stroke-dasharray="6,4"'
    b = [
        f'<line x1="320" y1="210" x2="135" y2="300" {d}/>',
        f'<line x1="320" y1="210" x2="320" y2="300" {d}/>',
        f'<line x1="320" y1="210" x2="505" y2="300" {d}/>',
        f'<line x1="135" y1="350" x2="135" y2="460" {d}/>',
        f'<line x1="320" y1="350" x2="320" y2="460" {d}/>',
        f'<line x1="505" y1="350" x2="505" y2="460" {d}/>',
        box(150, 150, 340, 60, "HAP — độ cao 20 km", True),
        '<rect x="245" y="240" width="150" height="26" fill="#FFFFFF"/>',
        T(320, 258, "FSO 1550 nm", 14, ACC, "bold", "middle"),
        box(70, 300, 130, 50, "UAV 1"),
        box(255, 300, 130, 50, "UAV 2"),
        box(440, 300, 130, 50, "UAV 3"),
        '<rect x="255" y="392" width="130" height="26" fill="#FFFFFF"/>',
        T(320, 410, "RF 2 GHz", 14, ACC, "bold", "middle"),
        box(70, 460, 500, 56, "200 người dùng mặt đất (1500 m × 1500 m)", True),
        T(70, 548, "Mỗi UAV phục vụ nhóm người dùng gần nhất", 14, MUTE),
        T(700, 178, "Thông lượng của mỗi UAV bị giới hạn", 20, INK, "bold"),
        T(700, 206, "bởi đoạn yếu hơn trong hai liên kết:", 15, MUTE),
        f'<rect x="700" y="232" width="520" height="84" fill="{SOFT}"/>',
        f'<text x="960" y="282" font-size="20" fill="{INK}" text-anchor="middle"><tspan data-pptx-inline-formula="{F_RUAV}">R_UAV = min(ΣR_u^RF, C_FSO)</tspan></text>',
        item(700, 362, "Access", "RF 2 GHz, băng thông 20 MHz"),
        item(700, 434, "Backhaul", "FSO 1550 nm lên HAP"),
        item(700, 506, "Dự phòng", "Ngoài vùng phủ UAV: nối thẳng HAP"),
        band(584, 64, "Điểm nghẽn: mây làm yếu FSO thì RF mạnh đến đâu dữ liệu vẫn tắc ở backhaul.", 17),
    ]
    return page(7, "3. Phương pháp và thuật toán", "Kiến trúc mạng 2 tầng HAP – UAV – người dùng", "\n  ".join(b))


# ---------------------------------------------------------------- 8 channel models
def s08():
    def fbox(x, cx, y, h, formula, preview, size=19):
        return (
            f'<rect x="{x}" y="{y}" width="520" height="{h}" fill="#FFFFFF" stroke="{LINE}" stroke-width="1"/>'
            f'<text x="{cx}" y="{y + h / 2 + 7}" font-size="{size}" fill="{INK}" text-anchor="middle">'
            f'<tspan data-pptx-inline-formula="{formula}">{preview}</tspan></text>'
        )

    b = [
        T(60, 160, "Kênh vô tuyến (RF)", 20, ACC, "bold"),
        T(700, 160, "Kênh quang (FSO)", 20, ACC, "bold"),
        fbox(60, 320, 190, 110, F_SINR, "SINR_u = P_u g_u / (σ² + ΣP_j g_u,j)"),
        fbox(60, 320, 320, 80, F_RRF, "R_u^RF = B log₂(1 + SINR_u)"),
        fbox(700, 960, 190, 80, F_LFSO, "L_FSO = L_geo + L_cloud + L_turb + L_point", 17),
        fbox(700, 960, 300, 100, F_LCLOUD, "L_cloud = exp(−∫α_ext(CLWC(z))dz)"),
        f'<text x="60" y="440" font-size="16" fill="{BODY}">B = 20 MHz; <tspan data-pptx-inline-formula="{F_PU}">P_u</tspan> công suất phát; <tspan data-pptx-inline-formula="{F_GU}">g_u</tspan> hệ số kênh</text>',
        f'<text x="700" y="440" font-size="16" fill="{BODY}"><tspan data-pptx-inline-formula="{F_LGEO}">L_geo</tspan> hình học; <tspan data-pptx-inline-formula="{F_LTURB}">L_turb</tspan> nhiễu loạn; <tspan data-pptx-inline-formula="{F_LPOINT}">L_point</tspan> lệch tia</text>',
        f'<rect x="60" y="490" width="1160" height="110" fill="{SOFT}"/>',
        f'<text x="84" y="536" font-size="19" fill="{INK}">Mây dày làm <tspan data-pptx-inline-formula="{F_LCL}">L_cloud</tspan> tăng, dung lượng <tspan data-pptx-inline-formula="{F_CFSO}">C_FSO</tspan> giảm.</text>',
        T(84, 570, "Vì vậy UAV cần tránh vùng mây dày khi chọn vị trí.", 19, INK),
    ]
    return page(8, "3. Phương pháp và thuật toán", "Mô hình kênh truyền", "\n  ".join(b))


# ---------------------------------------------------------------- 9 MDP
def s09():
    cols = [
        ("Trạng thái", ["Vector 142 chiều", "Vị trí và pin của 3 UAV", "Lưới người dùng 10 × 10, mật độ mây"]),
        ("Hành động", ["5 hành động rời rạc", "Đứng yên, Đông, Tây, Bắc, Nam", "Mỗi bước 30 m, tốc độ 15 m/s"]),
    ]
    b = []
    for i, (h, ls) in enumerate(cols):
        x = 60 + i * 400
        b.append(T(x, 170, h, 22, ACC, "bold"))
        b.append(f'<line x1="{x}" y1="186" x2="{x + 340}" y2="186" stroke="{LINE}" stroke-width="1"/>')
        for j, l in enumerate(ls):
            b.append(T(x, 236 + j * 52, l, 18, BODY))
    b.append(T(860, 170, "Phần thưởng", 22, ACC, "bold"))
    b.append(f'<line x1="860" y1="186" x2="1220" y2="186" stroke="{LINE}" stroke-width="1"/>')
    b.append(f'<rect x="860" y="210" width="360" height="70" fill="{SOFT}"/>')
    b.append(f'<text x="1040" y="252" font-size="16" fill="{INK}" text-anchor="middle"><tspan data-pptx-inline-formula="{F_REWARD}">r_t = w₁R̄ − w₂P_energy + w₃J − w₄Pen</tspan></text>')
    b.append(T(860, 322, "Thưởng thông lượng và công bằng", 18, BODY))
    b.append(T(860, 374, "Phạt năng lượng và ra khỏi biên", 18, BODY))
    b.append(T(860, 426, "Phạt khi hai UAV gần hơn 50 m", 18, BODY))
    b.append(f'<line x1="60" y1="470" x2="1220" y2="470" stroke="{LINE}" stroke-width="1"/>')
    b.append(T(60, 508, "Vector trạng thái 142 chiều gồm", 18, INK, "bold"))
    for i, (n, l) in enumerate([("12", "Vị trí và pin của 3 UAV"), ("100", "Lưới người dùng 10 × 10"), ("30", "Mây và trạng thái FSO")]):
        x = 60 + i * 400
        b.append(T(x, 576, n, 44, ACC, "bold"))
        b.append(T(x, 610, l, 16, BODY))
    return page(9, "3. Phương pháp và thuật toán", "Mô hình hóa bài toán học tăng cường (MDP)", "\n  ".join(b))


# ---------------------------------------------------------------- 10 D3QN
def s10():
    def box(x, y, w, h, label):
        return (
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#FFFFFF" stroke="{INK}" stroke-width="1.2"/>'
            + T(x + w / 2, y + h / 2 + 6, label, 15, INK, "normal", "middle")
        )

    g = f'stroke="{MUTE}" stroke-width="1.5"'
    b = [
        T(60, 170, "Double DQN", 20, ACC, "bold"),
        T(60, 200, "Tách chọn hành động và đánh giá giá trị", 15, MUTE),
        f'<rect x="60" y="222" width="590" height="70" fill="{SOFT}"/>',
        f'<text x="355" y="264" font-size="17" fill="{INK}" text-anchor="middle"><tspan data-pptx-inline-formula="{F_DDQN}">y_t = r + γQ(s′, argmax Q(s′, a′; θ); θ⁻)</tspan></text>',
        T(60, 360, "Dueling", 20, ACC, "bold"),
        T(60, 390, "Tách giá trị trạng thái V và lợi thế hành động A", 15, MUTE),
        f'<rect x="60" y="412" width="590" height="70" fill="{SOFT}"/>',
        f'<text x="355" y="454" font-size="18" fill="{INK}" text-anchor="middle"><tspan data-pptx-inline-formula="{F_DUEL}">Q(s,a) = V(s) + [A(s,a) − mean(A)]</tspan></text>',
        f'<line x1="950" y1="190" x2="950" y2="220" {g}/>',
        f'<line x1="950" y1="260" x2="950" y2="290" {g}/>',
        f'<line x1="950" y1="290" x2="830" y2="310" {g}/>',
        f'<line x1="950" y1="290" x2="1070" y2="310" {g}/>',
        f'<line x1="830" y1="350" x2="950" y2="400" {g}/>',
        f'<line x1="1070" y1="350" x2="950" y2="400" {g}/>',
        f'<line x1="950" y1="440" x2="950" y2="470" {g}/>',
        box(850, 150, 200, 40, "Trạng thái s (142)"),
        box(830, 220, 240, 40, "Lớp chung 128, ReLU"),
        box(740, 310, 180, 40, "V(s)"),
        box(980, 310, 180, 40, "A(s, a)"),
        box(850, 400, 200, 40, "Kết hợp dueling"),
        box(830, 470, 240, 40, "Q cho 5 hành động"),
        T(60, 548, "Huấn luyện: Huber loss, epsilon giảm từ 1.0 về 0.05 ở tập 400", 16, BODY),
        band(584, 60, "Mạng nhỏ nên suy luận chỉ 0.046 ms mỗi bước.", 18),
    ]
    return page(10, "3. Phương pháp và thuật toán", "Kiến trúc mạng D3QN", "\n  ".join(b))


# ---------------------------------------------------------------- 11 simulation
def s11():
    b = [
        pic("map_preview.png", 60, 140, 480, 480, 8),
        pic("sim_start.png", 570, 140, 290, 246, 5),
        pic("sim_end.png", 570, 400, 290, 246, 5),
        T(60, 646, "Bản đồ mô phỏng (trái) và quỹ đạo UAV đầu / cuối episode (giữa)", 12, MUTE),
        T(890, 190, "Thiết lập", 22, ACC, "bold"),
    ]
    rows = ["Vùng 1500 × 1500 m", "3 UAV, 1 HAP ở 20 km", "200 người dùng di động", "UAV bay ở độ cao 250 m, 15 m/s", "RF 2 GHz, FSO 1550 nm"]
    for i, r in enumerate(rows):
        b.append(T(890, 236 + i * 40, r, 16, BODY))
    b.append(f'<text x="890" y="450" font-size="16" fill="{BODY}"><tspan data-pptx-inline-formula="{F_PHOVER}">P_hover</tspan> = 120 W</text>')
    b.append(f'<text x="890" y="490" font-size="16" fill="{BODY}"><tspan data-pptx-inline-formula="{F_PMOVE}">P_move</tspan> = 160 W</text>')
    b.append(T(890, 550, "Kiểm thử trên 10 seed riêng", 16, BODY))
    b.append(T(890, 578, "(30000 – 30009)", 16, MUTE))
    return page(11, "4. Mô hình mô phỏng", "Môi trường mô phỏng", "\n  ".join(b))


# ---------------------------------------------------------------- 12 dashboard
def s12():
    b = [
        pic("interface_preview.png", 60, 140, 500, 520, 6),
        item(640, 200, "Canvas 1500 × 1500 m", "Vị trí UAV, vùng phủ sóng và mây", "1"),
        item(640, 310, "Số liệu theo thời gian thực", "Thông lượng, năng lượng, số người dùng", "2"),
        item(640, 420, "Chọn 1 trong 6 thuật toán", "Chạy, tạm dừng, đi từng bước", "3"),
        item(640, 530, "Đổi kịch bản (seed)", "Chạy lại cùng điều kiện để so sánh", "4"),
    ]
    return page(12, "4. Mô hình mô phỏng", "Giao diện dashboard", "\n  ".join(b))


# ---------------------------------------------------------------- 13 results
def s13():
    b = [
        pic("comparison.png", 60, 140, 600, 420, 6),
        T(60, 582, "So sánh 6 chính sách trên 10 kịch bản kiểm thử (giá trị trung bình)", 12, MUTE),
    ]
    cols = [(700, "Chính sách", "start"), (960, "Gbps", "end"), (1085, "Mbit/J", "end"), (1210, "ms", "end")]
    for x, t, a in cols:
        b.append(T(x, 168, t, 14, MUTE, "bold", a))
    b.append(f'<line x1="700" y1="184" x2="1220" y2="184" stroke="{INK}" stroke-width="1.5"/>')
    data = [
        ("Fixed", "0.828", "1.680", "0.000"),
        ("Random", "0.888", "1.474", "0.005"),
        ("Greedy", "1.756", "3.986", "15.720"),
        ("DQN", "1.425", "2.800", "0.064"),
        ("Double DQN", "1.681", "3.161", "0.046"),
        ("D3QN (500 tập)", "1.240", "2.279", "0.083"),
    ]
    for i, r in enumerate(data):
        y = 220 + i * 50
        strong = r[0] == "Double DQN"
        wgt = "bold" if strong else "normal"
        col = INK if strong else BODY
        if strong:
            b.append(f'<rect x="700" y="{y - 26}" width="520" height="40" fill="{SOFT}"/>')
        b.append(T(710, y, r[0], 16, col, wgt))
        b += [
            T(960, y, r[1], 16, col, wgt, "end"),
            T(1085, y, r[2], 16, col, wgt, "end"),
            T(1210, y, r[3], 16, col, wgt, "end"),
        ]
        b.append(f'<line x1="700" y1="{y + 14}" x2="1220" y2="{y + 14}" stroke="{LINE}" stroke-width="1"/>')
    b.append(T(700, 526, "Double DQN đạt 95.7% thông lượng của Greedy,", 16, BODY))
    b.append(T(700, 552, "nhưng suy luận nhanh hơn khoảng 340 lần (0.046 ms).", 16, BODY))
    b.append(band(600, 56, "Độ lệch chuẩn Double DQN (0.345 Gbps) thấp hơn Greedy (0.626 Gbps), cho kết quả ổn định hơn.", 17))
    return page(13, "5. Đánh giá kết quả", "Kết quả so sánh các chính sách", "\n  ".join(b))


# ---------------------------------------------------------------- 14 training
def s14():
    b = [
        T(60, 146, "Double DQN", 16, INK, "bold"),
        pic("training_double.png", 60, 156, 760, 220, 5),
        T(60, 408, "D3QN (500 tập)", 16, INK, "bold"),
        pic("training_d3qn.png", 60, 418, 760, 220, 5),
    ]
    stats = [
        ("19 / 19", "unit test đạt"),
        ("1.7 × 10⁻¹⁰", "sai số gradient so với NumPy"),
        ("500 tập", "D3QN chưa hội tụ hẳn"),
    ]
    for i, (n, l) in enumerate(stats):
        y = 210 + i * 150
        b.append(T(880, y, n, 36, ACC, "bold"))
        b.append(T(880, y + 34, l, 16, BODY))
        b.append(f'<line x1="880" y1="{y + 56}" x2="1220" y2="{y + 56}" stroke="{LINE}" stroke-width="1"/>')
    return page(14, "5. Đánh giá kết quả", "Quá trình huấn luyện và kiểm thử", "\n  ".join(b))


# ---------------------------------------------------------------- 15 conclusion
def s15():
    done = [
        "Mô hình mạng NTN 2 tầng (RF, FSO, mây)",
        "Double DQN: 1.681 Gbps, 3.161 Mbit/J",
        "Suy luận 0.046 ms, nhanh hơn Greedy khoảng 340 lần",
        "Dashboard demo và 19 unit test",
    ]
    todo = [
        ("D3QN chưa hội tụ", "Huấn luyện 2000 tập trên GPU"),
        ("3 UAV chạy độc lập", "Chia sẻ tham số giữa các UAV"),
        ("Mây sinh ngẫu nhiên", "Dùng dữ liệu khí tượng thật"),
        ("Chưa có trễ truyền lan, hàng đợi", "Bổ sung vào mô hình"),
    ]
    b = [
        T(60, 170, "Đã làm được", 24, ACC, "bold"),
        f'<line x1="60" y1="188" x2="580" y2="188" stroke="{LINE}" stroke-width="1"/>',
        T(660, 170, "Hạn chế và hướng cải tiến", 24, ACC, "bold"),
        f'<line x1="660" y1="188" x2="1220" y2="188" stroke="{LINE}" stroke-width="1"/>',
    ]
    for i, t in enumerate(done):
        b.append(T(60, 246 + i * 80, t, 19, BODY))
    for i, (a, c) in enumerate(todo):
        b.append(T(660, 246 + i * 80, a, 19, INK, "bold"))
        b.append(T(660, 274 + i * 80, c, 16, MUTE))
    b.append(band(570, 70, "Trọng tâm tiếp theo: huấn luyện D3QN sâu hơn và chia sẻ tham số để tiệm cận Greedy.", 18))
    return page(15, "6. Kết luận và hướng cải tiến", "Kết luận", "\n  ".join(b))


# ---------------------------------------------------------------- 16 plan
def s16():
    wk = [
        ("Tuần 1", ["D3QN 2000 tập trên GPU", "5 seed, khoảng tin cậy 95%", "Chỉnh learning rate"], "D3QN hội tụ tốt hơn"),
        ("Tuần 2", ["Chia sẻ tham số giữa UAV", "Giao tiếp nhẹ giữa UAV", "Tinh chỉnh hàm thưởng"], "Thông lượng D3QN > 1.70 Gbps"),
        ("Tuần 3", ["Mây dày, CLWC > 1.5 g/m³", "Đo độ trễ đầu cuối", "Xem UAV né mây"], "Giữ kết nối FSO khi mây dày"),
        ("Tuần 4", ["Viết báo cáo PBL3", "Đóng gói mã nguồn, Docker", "Quay demo, chuẩn bị bảo vệ"], "Hoàn thành và bảo vệ đồ án"),
    ]
    b = [f'<line x1="190" y1="200" x2="1090" y2="200" stroke="{LINE}" stroke-width="2"/>']
    for i, (w, ls, goal) in enumerate(wk):
        x = 190 + i * 300
        b.append(f'<circle cx="{x}" cy="200" r="9" fill="{ACC}"/>')
        b.append(T(x, 162, w, 24, ACC, "bold", "middle"))
        for j, l in enumerate(ls):
            b.append(T(x, 262 + j * 40, l, 15, BODY, "normal", "middle"))
        b.append(f'<rect x="{x - 130}" y="430" width="260" height="110" fill="{SOFT}"/>')
        b.append(T(x, 466, "Kết quả mong đợi", 13, MUTE, "bold", "middle"))
        b.append(T(x, 506, goal, 15, INK, "bold", "middle"))
    return page(16, "7. Kế hoạch dự kiến", "Kế hoạch 4 tuần tới", "\n  ".join(b))


# ---------------------------------------------------------------- 17 thanks
def s17():
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" lang="vi-VN" font-family="{FONT}">
  <rect width="{W}" height="{H}" fill="{BG}"/>
  {img("logo_bkdn.png", 70, 50, 84, 84)}
  {img("logo_khoa.png", 1126, 50, 84, 84)}
  {T(640, 320, "Xin cảm ơn!", 52, INK, "bold", "middle")}
  {T(640, 372, "Nhóm 7 mong nhận được góp ý của thầy cô", 20, BODY, "normal", "middle")}
  <line x1="440" y1="420" x2="840" y2="420" stroke="{LINE}" stroke-width="1"/>
  {T(640, 462, "GVHD: TS. Đào Duy Tuấn", 15, MUTE, "normal", "middle")}
  {T(640, 490, "SVTH: Võ Huy Hùng, Lê Nguyễn Trường Giang, Nguyễn Bá Minh Nhật", 15, MUTE, "normal", "middle")}
</svg>"""


builders = [s01, s02, s03, s04, s05, s06, s07, s08, s09, s10, s11, s12, s13, s14, s15, s16, s17]

for old in glob.glob(os.path.join(SVG_DIR, "*.svg")):
    os.remove(old)
for i, fn in enumerate(builders, 1):
    with open(os.path.join(SVG_DIR, f"{i:02d}_slide.svg"), "w", encoding="utf-8") as f:
        f.write(fn())
    print(f"Generated: {i:02d}_slide.svg")
print(f"\nAll {len(builders)} slides generated successfully in {SVG_DIR}")
