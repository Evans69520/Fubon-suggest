"""
自動抓取富邦人壽「業務通路現售（不含網路投保／投資型／純年金）」保障型商品條款，
透過 Gemini API（含 Google Search 輔助探索）轉換為雙十字保障圖規則（status: pending）。
用法：
  export GEMINI_API_KEY="你的API_KEY"
  python3 scripts/fetch_fubon_products.py
"""
import io
import json
import os
import re
from datetime import datetime, timezone, timedelta
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader
from google import genai
from google.genai import types

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRODUCTS_JSON = os.path.join(ROOT_DIR, "products.json")
EXTRA_URLS_FILE = os.path.join(ROOT_DIR, "extra_urls.txt")

MAX_NEW_PER_RUN = int(os.environ.get("MAX_NEW_PER_RUN", "15"))

# 內建已驗證商品代號（不重複抓）
BUILTIN_CODES = {
    "XWS5", "HKR5", "HSV", "HSV1", "HSV2", "HSV3",
    "SJR1", "CWR3", "PCC5", "SDL", "ADG", "ADH", "ADM", "TMR"
}

# 富邦人壽現售保障型分類頁（排除投資型 investing、年金 annuity-assurance、旅平 life-trip、OIU）
FUBON_CATEGORY_PAGES = [
    "https://www.fubon.com/life/product/personal/health",
    "https://www.fubon.com/life/product/personal/accident",
    "https://www.fubon.com/life/product/personal/life-refund",
]

# 排除網銷、投資型、年金、OIU 與旅平險之網址與名稱關鍵字
EXCLUDED_URL_PARTS = (
    "/direct/", "/online/", "/ec/", "/net/", "/oiu/",
    "/investing/", "/annuity-assurance/", "/life-trip/", "/group/",
)
EXCLUDED_NAME_KEYWORDS = (
    "網投", "網路投保", "線上投保", "e把罩", "e桶金", "e鑫", "e生",
    "變額", "投資型", "即期年金", "利率變動型年金", "旅行平安", "旅平險",
    "財富管理專屬", "國際)",
)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
}


def load_products_json():
    if os.path.exists(PRODUCTS_JSON):
        with open(PRODUCTS_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "updatedAt": "",
        "lastCheckedAt": "",
        "lastCheckSummary": "",
        "options": {"sumSurgery": True, "adhCare": True, "lifeDeath": True, "globalMode": "sum"},
        "customProducts": []
    }


def save_products_json(data):
    tz_tw = timezone(timedelta(hours=8))
    data["updatedAt"] = datetime.now(tz_tw).isoformat(timespec="seconds")
    with open(PRODUCTS_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def is_excluded_url(url: str) -> bool:
    low = url.lower()
    if any(part in low for part in EXCLUDED_URL_PARTS):
        return True
    return False


def is_online_or_non_protection(name: str, raw_text: str = "") -> bool:
    if any(kw in name for kw in EXCLUDED_NAME_KEYWORDS):
        return True
    if raw_text:
        head = raw_text[:2500]
        # 官網明確標示「網路投保」且未標示「專人服務／預約業務員諮詢」者視為網銷商品
        if "網路投保" in head and ("專人服務" not in head and "預約業務員諮詢" not in head):
            return True
    return False


def discover_urls_from_html() -> set:
    urls = set()
    for cat_url in FUBON_CATEGORY_PAGES:
        try:
            resp = requests.get(cat_url, headers=HEADERS, timeout=20)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if "/life/product/personal/" in href and href.count("/") >= 5:
                    full = urljoin("https://www.fubon.com", href.split("?")[0].split("#")[0])
                    if not is_excluded_url(full):
                        urls.add(full)
            # 也掃描 HTML 內嵌 JSON 中的商品路徑
            for m in re.findall(r"/life/product/personal/(?:health|accident|life-refund)/[A-Za-z0-9_\-]+", resp.text):
                full = urljoin("https://www.fubon.com", m)
                if not is_excluded_url(full):
                    urls.add(full)
        except Exception as e:
            print(f"[略過分類頁] {cat_url}: {e}")

    if os.path.exists(EXTRA_URLS_FILE):
        with open(EXTRA_URLS_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and line.startswith("http"):
                    urls.add(line)
    return urls


def discover_urls_with_gemini(client: genai.Client, known_codes: set) -> list:
    """利用 Gemini Google Search 探索官網動態分頁（顯示更多）背後的現售非網銷保障型商品網址。"""
    queries = [
        "富邦人壽 現售 住院醫療 實支實付 手術險 主約 附約（排除網路投保）",
        "富邦人壽 現售 防癌險 癌症險（排除網路投保）",
        "富邦人壽 現售 重大傷病 重大疾病 長期照顧險（排除網路投保）",
        "富邦人壽 現售 意外險 傷害保險 骨折（排除網路投保、旅平險）",
        "富邦人壽 現售 保障型 終身壽險 定期壽險（排除網路投保、投資型、年金、外幣儲蓄）",
    ]
    found_urls = set()
    for q in queries:
        prompt = f"""請使用 Google 搜尋找出富邦人壽官網（https://www.fubon.com/life/product/personal/...）目前「現售」且屬於「業務員專人服務（非網路投保）」的商品頁面網址。
本次搜尋主題：{q}
規則：
1. 僅回傳 fubon.com/life/product/personal/health/...、/accident/...、/life-refund/... 開頭的「單一商品詳情頁」網址。
2. 嚴格排除網路投保（網投、e把罩、direct、online）、投資型（變額）、年金險、旅平險、OIU。
3. 請以純 JSON 陣列回傳網址字串，例如 ["https://www.fubon.com/life/product/personal/health/HSY1-HSY2"]，不要加其他文字。"""
        try:
            resp = client.models.generate_content(
                model="gemini-3.8-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                    temperature=0.1,
                ),
            )
            txt = resp.text or ""
            for u in re.findall(r"https://www\.fubon\.com/life/product/personal/(?:health|accident|life-refund)/[A-Za-z0-9_\-]+", txt):
                if not is_excluded_url(u):
                    tail = u.rstrip("/").split("/")[-1].upper()
                    if tail not in known_codes:
                        found_urls.add(u)
        except Exception as e:
            print(f"[Gemini 探索略過] {q[:18]}...: {e}")
    return sorted(found_urls)


def extract_text_from_url(url):
    resp = requests.get(url, headers=HEADERS, timeout=25)
    resp.raise_for_status()
    ctype = resp.headers.get("Content-Type", "").lower()

    if url.lower().endswith(".pdf") or "application/pdf" in ctype:
        reader = PdfReader(io.BytesIO(resp.content))
        pages_text = [p.extract_text() or "" for p in reader.pages[:10]]
        return "\n".join(pages_text)[:15000], url

    soup = BeautifulSoup(resp.text, "html.parser")
    pdf_links = []
    for a in soup.find_all("a", href=True):
        if ".pdf" in a["href"].lower():
            pdf_links.append(urljoin(url, a["href"]))

    page_text = soup.get_text("\n", strip=True)[:8000]
    clause_url = url
    for pdf_url in pdf_links[:1]:
        try:
            p_resp = requests.get(pdf_url, headers=HEADERS, timeout=25)
            p_resp.raise_for_status()
            reader = PdfReader(io.BytesIO(p_resp.content))
            pdf_text = "\n".join(p.extract_text() or "" for p in reader.pages[:8])
            page_text += "\n\n[PDF條款節錄]\n" + pdf_text[:8000]
            clause_url = pdf_url
        except Exception:
            pass
    return page_text, clause_url


def parse_with_gemini(client, url, raw_text):
    prompt = f"""你是台灣富邦人壽保險條款解析專家。請根據以下商品頁面／條款文字，萃取出「雙十字保障圖」所需的計算規則 JSON。
來源網址：{url}

規則重點：
1. 若此商品屬於「網路投保專用（網投）」、「投資型（變額）」、「純年金險」或「旅平險」，請將 isExcluded 設為 true。
2. code 請填官方標準商品代號（如 HSY1、XWS5、HJA4、SWL 等大寫英數）。
3. category 僅限：醫療 / 防癌 / 重傷 / 長照 / 意外 / 主約壽險。
4. unit 僅限：元 / 萬元 / 單位，並設定 baseAmount（下方 rules 金額是對應每多少保額，例如日額 1000 元就填 baseAmount: 1000、保額 10 萬元填 baseAmount: 10、1 單位填 1）。
5. rules 欄位（每 1 個 baseAmount 所對應的新台幣元數，無則填 0）：
  - hosp: 疾病住院日額（1~30天內一般病房＋看護＋出院療養加總）
  - misc: 住院醫療雜費上限
  - surgOutMin / surgOutMax: 門診手術下限與上限
  - surgInMin / surgInMax: 住院手術下限與上限
  - accOut: 意外門診實支（一般基本限額）
  - accHospExtra: 意外住院實支增額（無則填 0）
  - accHosp: 意外住院日額
  - fracMin / fracMax: 意外骨折下限與上限
  - ciMin / ciMax: 重大傷病/重大疾病下限與上限
  - cInitMin / cInitMax: 癌症初次罹患下限與上限
  - cHosp: 癌症住院日額（含出院療養）
  - cSurgMin / cSurgMax: 癌症手術下限與上限
  - cChemoMin / cChemoMax: 癌症化療／放療日額下限與上限
  - death: 一般身故／意外身故保險金（一律排除交通、天災、海外等增額給付）
  - disMin / disMax: 僅限意外失能下限與上限（1~11級，排除增額給付）
  - burnMin / burnMax: 一般重大燒燙傷下限與上限（排除顏面傷害整型）
  - ltcLump: 長照或疾病+意外全失能一次金（切勿混入 disMin/disMax）
  - ltcMonthly: 長照或疾病+意外全失能月扶助金（若為年給付請除以12換算月額）

【重要排除規則】：
- 嚴格排除任何「增額給付」（大眾運輸、海外、電梯、地震、颱風、一氧化碳、節日加倍等）。
- 排除產險／非通用項目（如顏面傷害、傷害門診手術定額、責任險、慰問金、救護車等）。

商品原始文字：
{raw_text}
"""
    schema = types.Schema(
        type=types.Type.OBJECT,
        properties={
            "isExcluded": types.Schema(type=types.Type.BOOLEAN),
            "code": types.Schema(type=types.Type.STRING),
            "name": types.Schema(type=types.Type.STRING),
            "category": types.Schema(type=types.Type.STRING, enum=["醫療", "防癌", "重傷", "長照", "意外", "主約壽險"]),
            "unit": types.Schema(type=types.Type.STRING, enum=["元", "萬元", "單位"]),
            "baseAmount": types.Schema(type=types.Type.NUMBER),
            "min": types.Schema(type=types.Type.NUMBER),
            "max": types.Schema(type=types.Type.NUMBER),
            "step": types.Schema(type=types.Type.NUMBER),
            "defaultAmt": types.Schema(type=types.Type.NUMBER),
            "hint": types.Schema(type=types.Type.STRING),
            "aiNote": types.Schema(type=types.Type.STRING),
            "rules": types.Schema(
                type=types.Type.OBJECT,
                properties={
                    k: types.Schema(type=types.Type.NUMBER) for k in [
                        "hosp", "misc", "surgOutMin", "surgOutMax", "surgInMin", "surgInMax",
                        "accOut", "accHospExtra", "accHosp", "fracMin", "fracMax",
                        "ciMin", "ciMax", "cInitMin", "cInitMax", "cHosp", "cChemoMin", "cChemoMax",
                        "cSurgMin", "cSurgMax", "death", "disMin", "disMax", "burnMin", "burnMax",
                        "ltcLump", "ltcMonthly"
                    ]
                },
            ),
        },
        required=["isExcluded", "code", "name", "category", "unit", "baseAmount", "defaultAmt", "hint", "rules"],
    )

    resp = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.1,
        ),
    )
    return json.loads(resp.text)


def main():
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("請先設定環境變數 GEMINI_API_KEY")

    client = genai.Client(api_key=api_key)
    data = load_products_json()
    known_codes = set(BUILTIN_CODES) | {p["code"].upper() for p in data["customProducts"]}
    known_urls = {p.get("clauseUrl", "") for p in data["customProducts"] if p.get("clauseUrl")}

    urls = discover_urls_from_html()
    print(f"官網 HTML 發現 {len(urls)} 個候選頁面，啟動 Gemini 探索現售非網銷保障型商品...")
    ai_urls = discover_urls_with_gemini(client, known_codes)
    urls.update(ai_urls)
    candidates = sorted(u for u in urls if u not in known_urls and not is_excluded_url(u))
    print(f"合併後共有 {len(candidates)} 個候選商品頁面，本次上限新增 {MAX_NEW_PER_RUN} 筆...")

    added = 0
    remaining = 0
    for idx, url in enumerate(candidates):
        tail = url.rstrip("/").split("/")[-1].upper()
        if tail in known_codes:
            continue
        if added >= MAX_NEW_PER_RUN:
            remaining = len(candidates) - idx
            break

        try:
            raw_text, clause_url = extract_text_from_url(url)
            if len(raw_text) < 100:
                continue
            if is_online_or_non_protection("", raw_text):
                print(f"[排除網銷/非保障] {url}")
                continue

            parsed = parse_with_gemini(client, url, raw_text)
            if parsed.get("isExcluded"):
                print(f"[AI 排除網銷/非保障] {parsed.get('name', url)}")
                continue

            code = re.sub(r"[^A-Z0-9\-]", "", parsed.get("code", "").upper())
            name = str(parsed.get("name", "")).strip()
            if not code or code in known_codes or is_online_or_non_protection(name, raw_text):
                continue

            unit = parsed["unit"]
            base_amt = parsed.get("baseAmount") or (1000 if unit == "元" else 1)
            prod_entry = {
                "code": code,
                "name": name,
                "category": parsed["category"],
                "type": "number",
                "unit": unit,
                "baseAmount": base_amt,
                "step": parsed.get("step") or (100 if unit == "元" else (10 if unit == "萬元" else 1)),
                "min": parsed.get("min") or (100 if unit == "元" else (10 if unit == "萬元" else 1)),
                "max": parsed.get("max") or (5000 if unit == "元" else (2000 if unit == "萬元" else 10)),
                "defaultAmt": parsed.get("defaultAmt") or base_amt,
                "hint": parsed.get("hint", ""),
                "clauseUrl": clause_url,
                "aiNote": f"{parsed.get('aiNote', '')}（來源：{url}）",
                "isCustom": True,
                "status": "pending",
                "rules": parsed["rules"],
            }
            data["customProducts"].append(prod_entry)
            known_codes.add(code)
            added += 1
            print(f"[新增待審核 {added}/{MAX_NEW_PER_RUN}] {code} {name}")
        except Exception as e:
            print(f"[解析失敗] {url}: {e}")

    taipei_now = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    data["lastCheckedAt"] = taipei_now
    if added > 0 and remaining > 0:
        data["lastCheckSummary"] = f"新增 {added} 筆待審（尚有候選待下次抓取）"
    elif added > 0:
        data["lastCheckSummary"] = f"新增 {added} 筆待審"
    else:
        data["lastCheckSummary"] = "無新商品"
    save_products_json(data)
    print(f"完成！{data['lastCheckSummary']}（檢查時間：{taipei_now}）")


if __name__ == "__main__":
    main()
