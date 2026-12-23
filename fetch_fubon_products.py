"""
自動抓取富邦人壽現售與指定停售商品條款，並透過 Gemini API 轉換為雙十字保障圖規則（status: pending）。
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

# 內建 11 項已驗證商品代號（不重複抓）
BUILTIN_CODES = {
    "XWS5", "HKR5", "HSV", "HSV1", "HSV2", "HSV3",
    "SJR1", "CWR3", "PCC5", "SDL", "ADG", "ADH", "ADM", "TMR"
}

FUBON_CATEGORY_PAGES = [
    "https://www.fubon.com/life/product/personal/health",
    "https://www.fubon.com/life/product/personal/accident",
    "https://www.fubon.com/life/product/personal/life-refund",
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
}


def load_products_json():
    if os.path.exists(PRODUCTS_JSON):
        with open(PRODUCTS_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "updatedAt": "",
        "options": {"sumSurgery": True, "adhCare": True, "lifeDeath": True, "globalMode": "sum"},
        "customProducts": []
    }


def save_products_json(data):
    tz_tw = timezone(timedelta(hours=8))
    data["updatedAt"] = datetime.now(tz_tw).isoformat(timespec="seconds")
    with open(PRODUCTS_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def discover_product_urls():
    urls = set()
    for cat_url in FUBON_CATEGORY_PAGES:
        try:
            resp = requests.get(cat_url, headers=HEADERS, timeout=20)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if "/life/product/personal/" in href and href.count("/") >= 5:
                    urls.add(urljoin("https://www.fubon.com", href))
        except Exception as e:
            print(f"[略過分類頁] {cat_url}: {e}")

    if os.path.exists(EXTRA_URLS_FILE):
        with open(EXTRA_URLS_FILE, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and line.startswith("http"):
                    urls.add(line)
    return sorted(urls)


def extract_text_from_url(url):
    resp = requests.get(url, headers=HEADERS, timeout=25)
    resp.raise_for_status()
    ctype = resp.headers.get("Content-Type", "").lower()

    if url.lower().endswith(".pdf") or "application/pdf" in ctype:
        reader = PdfReader(io.BytesIO(resp.content))
        pages_text = [p.extract_text() or "" for p in reader.pages[:10]]
        return "\n".join(pages_text)[:15000]

    soup = BeautifulSoup(resp.text, "html.parser")
    # 同時找頁面上的條款或 DM PDF 連結
    pdf_links = []
    for a in soup.find_all("a", href=True):
        if ".pdf" in a["href"].lower():
            pdf_links.append(urljoin(url, a["href"]))

    page_text = soup.get_text("\n", strip=True)[:8000]
    for pdf_url in pdf_links[:1]:
        try:
            pr = requests.get(pdf_url, headers=HEADERS, timeout=25)
            if pr.ok and "pdf" in pr.headers.get("Content-Type", "").lower():
                reader = PdfReader(io.BytesIO(pr.content))
                pdf_text = "\n".join((p.extract_text() or "") for p in reader.pages[:8])
                page_text += "\n\n[條款/DM PDF]\n" + pdf_text[:8000]
        except Exception:
            pass
    return page_text


def parse_with_gemini(client, url, raw_text):
    prompt = f"""
你是台灣富邦人壽保險條款分析專家。請閱讀以下商品資料，萃取出「雙十字保障圖」所需的換算規則。
來源網址：{url}

規則定義：
- 「unit」只能是 "元"、"萬元" 或 "單位"。
- 「min」、「max」、「step」請依商品投保規則填入最低保額、最高保額與增減級距（若規則未寫明，依同類商品給合理上下限）。
- 「rules」內的所有數值，皆代表「每輸入 1 單位（或 1 元 / 1 萬元）保額」所對應的新台幣「元數」，沒有該項給付請填 0：
  - hosp: 疾病住院日額（只看 1~30 天內一般病房＋住院看護＋出院療養加總）
  - misc: 住院醫療雜費上限
  - surgOutMin / surgOutMax: 門診手術下限與上限
  - surgInMin / surgInMax: 住院手術下限與上限
  - accOut: 意外門診實支
  - accHospExtra: 意外住院實支增額（無則填 0）
  - accHosp: 意外住院日額
  - fracMin / fracMax: 意外骨折下限與上限
  - ciMin / ciMax: 重大傷病/重大疾病下限與上限
  - cInitMin / cInitMax: 癌症初次罹患下限與上限
  - cHosp: 癌症住院日額（含出院療養）
  - cSurgMin / cSurgMax: 癌症手術下限與上限
  - cChemoMin / cChemoMax: 癌症化療與放療日額的下限與上限（若相同填同值；若不同如化療800、放療1000則填 min=800, max=1000）
  - death: 一般身故／意外身故保險金
  - disMin / disMax: 僅限意外失能下限與上限（1~11級）
  - ltcLump: 長照或疾病+意外全失能一次金
  - ltcMonthly: 長照或疾病+意外全失能月扶助金
  - burnMin / burnMax: 重大燒燙傷下限與上限
- 【重要排除】：death 與 disMin/disMax 只取「一般基本保額」，一律排除大眾運輸／航空／火災／海外／特定節日等任何增額給付；亦排除顏面傷害、食物中毒、責任險、慰問金等非標準項目。
- 若無法辨識商品代號或商品內容不完整，請回傳 code 為空字串。

商品資料內容：
{raw_text[:12000]}
"""
    schema = types.Schema(
        type=types.Type.OBJECT,
        properties={
            "code": types.Schema(type=types.Type.STRING),
            "name": types.Schema(type=types.Type.STRING),
            "category": types.Schema(type=types.Type.STRING, enum=["醫療", "防癌", "重傷", "意外", "主約壽險"]),
            "unit": types.Schema(type=types.Type.STRING, enum=["元", "萬元", "單位"]),
            "min": types.Schema(type=types.Type.NUMBER),
            "max": types.Schema(type=types.Type.NUMBER),
            "step": types.Schema(type=types.Type.NUMBER),
            "defaultAmt": types.Schema(type=types.Type.NUMBER),
            "hint": types.Schema(type=types.Type.STRING),
            "aiNote": types.Schema(type=types.Type.STRING),
            "rules": types.Schema(
                type=types.Type.OBJECT,
                properties={k: types.Schema(type=types.Type.NUMBER) for k in [
                    "hosp", "misc", "surgOutMin", "surgOutMax", "surgInMin", "surgInMax",
                    "accOut", "accHospExtra", "accHosp", "fracMin", "fracMax",
                    "ciMin", "ciMax", "cInitMin", "cInitMax", "cHosp", "cChemoMin", "cChemoMax", "cSurgMin", "cSurgMax",
                    "death", "disMin", "disMax", "burnMin", "burnMax", "ltcLump", "ltcMonthly"
                ]}
            )
        },
        required=["code", "name", "category", "unit", "min", "max", "step", "defaultAmt", "hint", "aiNote", "rules"]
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

    urls = discover_product_urls()
    print(f"共發現 {len(urls)} 個候選商品頁面，開始比對新商品...")

    added = 0
    for url in urls:
        # 快速從網址末端猜測代號跳過已知商品
        tail = url.rstrip("/").split("/")[-1].upper()
        if tail in known_codes:
            continue

        try:
            raw_text = extract_text_from_url(url)
            if len(raw_text) < 100:
                continue
            parsed = parse_with_gemini(client, url, raw_text)
            code = re.sub(r"[^A-Z0-9\-]", "", parsed.get("code", "").upper())
            if not code or code in known_codes:
                continue

            unit = parsed["unit"]
            prod_entry = {
                "code": code,
                "name": parsed["name"],
                "category": parsed["category"],
                "type": "number",
                "unit": unit,
                "step": parsed.get("step") or (100 if unit == "元" else (10 if unit == "萬元" else 1)),
                "min": parsed.get("min") or (100 if unit == "元" else (10 if unit == "萬元" else 1)),
                "max": parsed.get("max") or (5000 if unit == "元" else (2000 if unit == "萬元" else 10)),
                "defaultAmt": parsed.get("defaultAmt") or 1,
                "hint": parsed.get("hint", ""),
                "aiNote": f"{parsed.get('aiNote', '')}（來源：{url}）",
                "isCustom": True,
                "status": "pending",
                "rules": parsed["rules"],
            }
            data["customProducts"].append(prod_entry)
            known_codes.add(code)
            added += 1
            print(f"[新增待審核] {code} {parsed['name']}")
        except Exception as e:
            print(f"[解析失敗] {url}: {e}")

    taipei_now = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
    data["lastCheckedAt"] = taipei_now
    data["lastCheckSummary"] = f"新增 {added} 筆待審" if added > 0 else "無新商品"
    save_products_json(data)
    if added > 0:
        print(f"完成！共新增 {added} 筆待審核商品至 products.json（檢查時間：{taipei_now}）")
    else:
        print(f"本次無發現新商品，已更新檢查時間至 products.json（{taipei_now}）")


if __name__ == "__main__":
    main()
