import json
import random
from pathlib import Path

from shared.core.config import settings

POLICIES = [
    {
        "doc_id": "HR-LV-2026",
        "title": "연차휴가 운영 규정",
        "department": "인사팀",
        "category": "근태",
        "version": "2026.1",
        "effective_date": "2026-01-01",
        "content": (
            "제1조(목적) 이 규정은 임직원의 연차휴가 부여, 신청, 이월 기준을 정한다.\n\n"
            "제2조(부여) 1년간 80% 이상 출근한 직원에게 15일의 연차휴가를 부여한다. "
            "3년 이상 근속한 직원은 매 2년마다 1일을 가산하며 최대 25일까지 부여한다. "
            "입사 1년 미만 직원은 1개월 개근 시 1일의 연차휴가가 발생한다.\n\n"
            "제3조(신청) 연차휴가는 사용 3일 전까지 그룹웨어 HR-LV 메뉴에서 신청하고 팀장의 승인을 받는다. "
            "반차는 4시간 단위로 사용하며 오전 반차는 13시, 오후 반차는 14시를 기준으로 한다.\n\n"
            "제4조(이월) 미사용 연차휴가는 다음 해 3월 31일까지 최대 5일을 이월할 수 있다. "
            "이월분은 기한이 지나면 소멸하며 금전으로 보상하지 않는다.\n\n"
            "제5조(사용 촉진) 회사는 매년 7월 1일 미사용 연차 현황을 통지하고, "
            "직원은 10일 이내에 사용 계획을 제출해야 한다."
        ),
    },
    {
        "doc_id": "HR-RW-03",
        "title": "재택근무 운영 지침",
        "department": "인사팀",
        "category": "근무제도",
        "version": "3.0",
        "effective_date": "2025-09-01",
        "content": (
            "제1조(목적) 이 지침은 재택근무 대상, 신청 절차, 근무 수칙을 정한다.\n\n"
            "제2조(대상) 입사 6개월이 지난 정규직 직원은 주 2일까지 재택근무를 할 수 있다. "
            "임신 중이거나 만 8세 이하 자녀를 둔 직원은 주 3일까지 재택근무를 할 수 있다.\n\n"
            "제3조(신청) 재택근무는 전주 금요일 18시까지 그룹웨어 HR-RW 메뉴에서 신청하고 팀장의 승인을 받는다.\n\n"
            "제4조(근무 수칙) 재택근무 중에는 오전 10시부터 오후 4시까지 메신저에 접속해 있어야 하며, "
            "사내 시스템은 회사가 지급한 VPN-GATE-7 클라이언트로만 접속한다.\n\n"
            "제5조(장비) 회사는 재택근무자에게 모니터 1대를 대여할 수 있으며 신청과 반납은 총무팀에 한다."
        ),
    },
    {
        "doc_id": "SEC-VPN-07",
        "title": "원격 접속 및 VPN 보안 규정",
        "department": "보안팀",
        "category": "정보보안",
        "version": "7.2",
        "effective_date": "2026-03-01",
        "content": (
            "제1조(목적) 이 규정은 사외에서 사내 시스템에 접속할 때 지켜야 할 보안 기준을 정한다.\n\n"
            "제2조(접속 수단) 사외 접속은 회사가 지급한 VPN 클라이언트 VPN-GATE-7으로만 허용한다. "
            "개인 VPN, 원격제어 프로그램, 공용 PC를 통한 접속은 금지한다.\n\n"
            "제3조(인증) VPN 로그인은 OTP 2단계 인증을 거쳐야 한다. "
            "OTP 기기를 분실하면 즉시 보안팀(내선 7070)에 신고하고 임시 인증서를 발급받는다.\n\n"
            "제4조(세션) VPN 세션은 30분 동안 입력이 없으면 자동으로 종료되며, 하루 최대 접속 시간은 12시간이다.\n\n"
            "제5조(계정 잠금) 비밀번호를 5회 연속 틀리면 계정이 잠기며 보안팀 승인 후 해제된다. "
            "비밀번호는 90일마다 변경하고 최근 3회 사용한 비밀번호는 다시 쓸 수 없다."
        ),
    },
    {
        "doc_id": "FIN-EXP-12",
        "title": "출장비 및 경비 정산 규정",
        "department": "재무팀",
        "category": "경비",
        "version": "12.0",
        "effective_date": "2026-01-15",
        "content": (
            "제1조(목적) 이 규정은 국내외 출장 경비의 지급 기준과 정산 절차를 정한다.\n\n"
            "제2조(숙박비) 국내 출장 숙박비는 1박 기준 서울 12만 원, 그 밖의 지역 9만 원 한도에서 실비로 지급한다. "
            "해외 출장 숙박비는 1박 미화 180달러 한도에서 실비로 지급한다.\n\n"
            "제3조(일비) 국내 출장 일비는 1일 3만 원, 해외 출장 일비는 1일 미화 60달러를 정액으로 지급한다.\n\n"
            "제4조(정산) 출장 종료 후 7일 이내에 경비 정산 시스템 FIN-EXP에 영수증을 첨부해 정산을 신청한다. "
            "기한을 넘기면 재무팀장의 승인이 필요하다.\n\n"
            "제5조(법인카드) 법인카드로 결제한 금액은 개인 경비로 다시 청구할 수 없으며 주류 구입비는 지급하지 않는다."
        ),
    },
    {
        "doc_id": "GA-FAC-02",
        "title": "사내 시설 및 회의실 이용 규정",
        "department": "총무팀",
        "category": "시설",
        "version": "2.1",
        "effective_date": "2025-11-01",
        "content": (
            "제1조(목적) 이 규정은 회의실과 공용 시설의 예약과 이용 기준을 정한다.\n\n"
            "제2조(예약) 회의실은 그룹웨어 GA-ROOM 메뉴에서 최대 2주 전까지 예약할 수 있으며 1회 예약은 2시간을 넘을 수 없다.\n\n"
            "제3조(취소) 예약은 시작 1시간 전까지 시스템에서 취소한다. "
            "예약하고 사용하지 않은 경우가 한 달에 3회 누적되면 다음 달 한 달간 예약이 제한된다.\n\n"
            "제4조(대회의실) 30인 이상이 사용하는 대회의실 A는 사용 5일 전까지 총무팀의 승인을 받아야 한다.\n\n"
            "제5조(정리) 회의가 끝나면 화이트보드를 지우고 비품을 제자리에 둔다. 회의실에서 음식물 섭취는 금지한다."
        ),
    },
]

LINEUPS = [
    ("NR-GAMER15", "누리", "누리 게이머 15", "노트북", 1_250_000),
    ("NR-SLIM14", "누리", "누리 슬림 14", "노트북", 890_000),
    ("HB-PRO16", "한빛", "한빛 프로 16", "노트북", 1_490_000),
    ("HB-AIR13", "한빛", "한빛 에어 13", "노트북", 790_000),
    ("GO-CREATOR16", "가온", "가온 크리에이터 16", "노트북", 1_690_000),
    ("GO-BIZ15", "가온", "가온 비즈 15", "노트북", 990_000),
    ("MR-BOOK15", "마루", "마루북 15", "노트북", 850_000),
    ("SB-ULTRA17", "솔빛", "솔빛 울트라 17", "노트북", 1_990_000),
    ("GO-TOWER", "가온", "가온 타워", "데스크탑", 1_090_000),
    ("MR-STATION", "마루", "마루 스테이션", "데스크탑", 1_290_000),
    ("SB-GAMEBOX", "솔빛", "솔빛 게임박스", "데스크탑", 1_490_000),
    ("HB-CUBE", "한빛", "한빛 큐브", "미니PC", 590_000),
    ("NR-MINI", "누리", "누리 미니", "미니PC", 490_000),
]
CPUS = {
    "I5": ("인텔 코어 i5-14500H", 0),
    "I7": ("인텔 코어 i7-14700H", 220_000),
    "I9": ("인텔 코어 i9-14900HX", 480_000),
    "R5": ("AMD 라이젠 5 8645HS", -20_000),
    "R7": ("AMD 라이젠 7 8845HS", 190_000),
    "R9": ("AMD 라이젠 9 8945HX", 450_000),
}
GPUS = {
    "IRIS": ("인텔 내장 그래픽", 0),
    "4050": ("지포스 RTX 4050", 260_000),
    "4060": ("지포스 RTX 4060", 420_000),
    "4070": ("지포스 RTX 4070", 680_000),
    "4080": ("지포스 RTX 4080", 1_150_000),
}
GPU_RANK = {name: rank for rank, (name, _) in enumerate(GPUS.values())}
RAMS = {8: 0, 16: 90_000, 32: 240_000, 64: 560_000}
SSDS = {"512": ("512GB", 0), "1T": ("1TB", 90_000), "2T": ("2TB", 240_000)}


def _review(gpu: str, ram: int) -> str:
    if gpu == "IRIS":
        good, bad = "가볍고 배터리가 오래간다는 평이 많아요.", "게임이나 3D 작업에는 그래픽 성능이 부족하다는 의견이 있어요."
    elif gpu in ("4050", "4060"):
        good, bad = "캐주얼 게임과 영상 편집을 무난하게 돌린다는 평가예요.", "고사양 게임에서는 팬 소음이 커진다는 리뷰가 있어요."
    else:
        good, bad = "최신 게임과 4K 영상 편집도 쾌적하다는 리뷰가 많아요.", "발열과 무게가 아쉽다는 의견이 있어요."
    if ram == 8:
        bad = "8GB 메모리는 브라우저 탭을 많이 열면 버벅인다는 리뷰가 있어요."
    elif ram >= 32:
        good = "메모리가 넉넉해 가상머신과 영상 작업이 여유롭다는 평이에요."
    return f"{good} {bad}"


def build_products() -> list[dict]:
    rng = random.Random(42)
    cpu_keys, gpu_keys, ram_keys = list(CPUS), list(GPUS), list(RAMS)
    products: list[dict] = []
    for i, (base, brand, lineup, category, base_price) in enumerate(LINEUPS):
        cpus = [cpu_keys[(i + j) % 6] for j in (0, 2, 4)]
        gpus = gpu_keys[:3] if category == "미니PC" else gpu_keys[i % 3 : i % 3 + 3]
        rams = ram_keys[i % 2 : i % 2 + 3]
        for cpu in cpus:
            for gpu in gpus:
                for ram in rams:
                    for ssd in SSDS:
                        cpu_name, cpu_add = CPUS[cpu]
                        gpu_name, gpu_add = GPUS[gpu]
                        ssd_label, ssd_add = SSDS[ssd]
                        gpu_label = "내장 그래픽" if gpu == "IRIS" else f"RTX {gpu}"
                        usage = {"IRIS": "문서 작업과 온라인 강의"}.get(gpu, "게임과 영상 편집" if gpu in ("4050", "4060") else "고사양 게임과 크리에이터 작업")
                        products.append({
                            "product_id": f"P{len(products) + 1:04d}",
                            "name": f"{lineup} ({cpu} · {gpu_label} · {ram}GB · {ssd_label})",
                            "brand": brand,
                            "category": category,
                            "model_code": f"{base}-{cpu}-{gpu}-{ram}-{ssd}",
                            "base_model": base,
                            "cpu": cpu_name,
                            "gpu": gpu_name,
                            "ram_gb": ram,
                            "ssd": ssd_label,
                            "price": base_price + cpu_add + gpu_add + RAMS[ram] + ssd_add + rng.randint(-3, 3) * 10_000,
                            "rating": round(rng.uniform(3.6, 4.9), 1),
                            "description": f"{brand} {category} {lineup} 시리즈. {usage}에 맞춘 구성입니다.",
                            "review_summary": _review(gpu, ram),
                        })
    return products[:1000]


def build_golden_qa(products: list[dict]) -> list[dict]:
    items = []
    for n, p in enumerate((products[i] for i in (12, 256, 497, 741)), 1):
        items.append({
            "id": f"EK-{n}",
            "query_type": "exact_keyword",
            "question": f"모델코드 {p['model_code']} 제품의 RAM 용량과 가격은 얼마인가요?",
            "ground_truth": f"{p['model_code']}({p['name']})의 RAM은 {p['ram_gb']}GB이고 가격은 {p['price']:,}원입니다.",
            "reference_product_ids": [p["product_id"]],
        })
    for n, p in enumerate((products[i] for i in (100, 387, 632, 914)), 1):
        lineup = p["name"].split(" (")[0]
        items.append({
            "id": f"SH-{n}",
            "query_type": "single_hop",
            "question": f"{lineup} 중 {p['cpu']}, {p['gpu']}, {p['ram_gb']}GB 메모리, {p['ssd']} SSD를 갖춘 모델의 가격은 얼마인가요?",
            "ground_truth": f"해당 구성은 {p['name']}({p['model_code']})이며 가격은 {p['price']:,}원입니다.",
            "reference_product_ids": [p["product_id"]],
        })
    for n, a in enumerate((products[i] for i in (150, 420, 666, 880)), 1):
        b = next(
            q for q in products
            if q["base_model"] == a["base_model"] and q["cpu"] == a["cpu"] and q["ram_gb"] == a["ram_gb"]
            and q["ssd"] == a["ssd"] and q["gpu"] != a["gpu"]
        )
        stronger = max((a, b), key=lambda p: GPU_RANK[p["gpu"]])
        items.append({
            "id": f"MH-{n}",
            "query_type": "multi_hop",
            "question": f"{a['model_code']}와 {b['model_code']} 중 그래픽 성능이 더 높은 모델은 무엇이고, 두 모델의 가격 차이는 얼마인가요?",
            "ground_truth": f"그래픽 성능이 더 높은 모델은 {stronger['model_code']}({stronger['gpu']})이고, 두 모델의 가격 차이는 {abs(a['price'] - b['price']):,}원입니다.",
            "reference_product_ids": [a["product_id"], b["product_id"]],
        })
    return items


def read_json(name: str, data_dir: Path | None = None) -> list[dict]:
    return json.loads(((data_dir or settings.DATA_DIR) / name).read_text(encoding="utf-8"))


def ensure_sample_files(data_dir: Path) -> dict[str, str]:
    data_dir.mkdir(parents=True, exist_ok=True)
    builders = (
        ("policies.json", lambda: POLICIES),
        ("korean_products.json", build_products),
        ("golden_qa.json", lambda: build_golden_qa(read_json("korean_products.json", data_dir))),
    )
    status = {}
    for name, build in builders:
        path = data_dir / name
        status[name] = "exists" if path.exists() else "created"
        if status[name] == "created":
            path.write_text(json.dumps(build(), ensure_ascii=False, indent=2), encoding="utf-8")
    return status
