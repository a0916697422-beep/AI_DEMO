"""室內裝修客服。以同一個中文模型比對查詢與知識庫問題。"""
import csv
import html
import json
import os
import re
from pathlib import Path

import numpy as np
import requests
import streamlit as st
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent
MODEL = "BAAI/bge-small-zh-v1.5"
st.set_page_config(page_title="AI 線上客服系統", page_icon="🏠", layout="centered")
cfg = {**dotenv_values(ROOT / ".env"), **os.environ}
url = (cfg.get("SUPABASE_URL") or "").strip().rstrip("/")
key = cfg.get("SUPABASE_PUBLISHABLE_KEY") or cfg.get("SUPABASE_KEY") or cfg.get("SUPABASE_ANON_KEY") or ""
remote = bool(url or key)


@st.cache_resource
def encoder():
    # 同一個程序共用模型，避免每次點擊都重新載入。
    from fastembed import TextEmbedding
    return TextEmbedding(MODEL, threads=4)


@st.cache_data(ttl=300, show_spinner=False)
def knowledge(endpoint, api_key):
    # 僅讀取公開問答。設定雲端後若連線失敗，明確報錯，避免混用資料。
    if endpoint or api_key:
        if not re.fullmatch(r"https://[a-z0-9-]+\.supabase\.co", endpoint) or not api_key:
            raise ValueError("請檢查 .env 中的專案網址及公開金鑰。")
        headers = {"apikey": api_key}
        if api_key.startswith("eyJ"):
            import base64
            try:
                role = json.loads(base64.urlsafe_b64decode(api_key.split(".")[1]+"==="))["role"]
            except (ValueError, IndexError, KeyError, TypeError):
                role = None
            if role != "anon":
                raise ValueError("請使用 anon 或 Publishable 公開金鑰。")
            headers["Authorization"] = "Bearer " + api_key
        elif not api_key.startswith("sb_publishable_"):
            raise ValueError("請使用 Publishable 公開金鑰。")
        res = requests.get(endpoint + "/rest/v1/qa_512", headers=headers,
                           params={"select":"id,question,answer,embedding","order":"id.asc"},
                           timeout=15, allow_redirects=False)
        if res.status_code not in (200, 206):
            raise ValueError(f"資料庫回應 HTTP {res.status_code}，請檢查公開金鑰及讀取權限。")
        rows = res.json()
        if not rows:
            raise ValueError("沒有可讀取的問答，請確認資料匯入及 RLS 政策。")
        pairs = [(r["question"], r["answer"]) for r in rows]
        vectors = [json.loads(v) if isinstance(v, str) else v for v in (r["embedding"] for r in rows)]
    else:
        with (ROOT / "qa_512.csv").open(encoding="utf-8-sig", newline="") as f:
            data = list(csv.DictReader(f))
        pairs = [(r["question"], r["answer"]) for r in data]
        vectors = [[r[f"v{i:03}"] for i in range(1,513)] for r in data]
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.shape != (len(pairs), 512) or not np.isfinite(matrix).all():
        raise ValueError("知識庫需要有效的 512 維向量。")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("知識庫含有零向量，請重新檢查資料。")
    return pairs, matrix / norms


def search(question):
    # 先編碼使用者問題，正規化後以內積求餘弦相似度。
    query = next(iter(encoder().embed([question])))
    if query.shape != (512,) or not np.isfinite(query).all() or not np.linalg.norm(query):
        raise RuntimeError("invalid embedding")
    pairs, matrix = knowledge(url, key)
    scores = matrix @ (query / np.linalg.norm(query))
    return [(*pairs[i], float(scores[i])) for i in np.argsort(-scores)[:3]]


st.html("""
<style>
.stApp {background:#f6f5ef;color:#193e39;color-scheme:light}
.stMainBlockContainer {max-width:860px;padding:3.8rem 1.2rem 2rem}
.hero {background:#123f3b;color:#fffaf0;padding:32px;border-radius:24px;position:relative;overflow:hidden}
.hero small,.tag {letter-spacing:2px;font-size:12px;font-weight:700;color:#f5c083}
.hero h1 {color:#fffaf0;font-size:clamp(25px,5vw,36px);padding:12px 0 8px}
.hero p {color:#d2e7dc;margin:0;font-size:15px;max-width:75%}
.hero svg {position:absolute;right:3%;top:12%;width:23%;height:76%}
.msg {width:fit-content;max-width:88%;padding:15px 19px;background:white;border:1px solid #dedfd6;
border-radius:4px 19px 19px;line-height:1.8;overflow-wrap:anywhere;white-space:pre-wrap;color:#193e39}
.msg.mine {margin-left:auto;background:#16665c;color:white;border-radius:19px 4px 19px 19px}
.msg b {display:block;font-size:12px;color:#357568;margin-bottom:4px}
.msg.mine b {color:#cce9db}
.msg small {display:block;color:#526b65;margin-top:10px}
.note {border-top:1px solid #d9ddd3;padding:16px 0;color:#52635e;font-size:14px;line-height:1.8}
.stApp button[kind=primaryFormSubmit],.stApp button[kind=primary] {background:#14645b;border-color:#14645b;color:white}
.stApp button[kind=secondary],.stApp details {background:#fffefa;color:#193e39;border-color:#d8ded4;border-radius:14px}
.stApp [data-testid=stForm] {background:white;border-radius:18px;border:1px solid #cfdcd5}
.stApp [data-testid=stForm] label {color:#193e39}
@media(max-width:560px){.hero{padding:22px}.hero svg{display:none}.hero p{max-width:100%}.msg{max-width:96%}}
</style>
<section class="hero"><small>●　室內裝修諮詢</small><h1>AI 線上客服系統</h1>
<p>想了解建材、工期或施工細節？用自己的話提問，找出相關問答。</p>
<svg viewBox="0 0 180 130" fill="none" stroke="#efc78e" stroke-width="2" aria-hidden="true">
<circle cx="134" cy="29" r="18" fill="#efc78e"/><path d="M5 65L74 10L144 65M20 53V116H130V55M5 116H175M40 116V70H69V116M86 70H113V95H86Z M99 70V95M86 82H113M154 116V81"/>
<ellipse cx="154" cy="78" rx="14" ry="24" fill="#286057"/></svg></section>
""")


def bubble(text, mine=False, source=""):
    # 輸入與資料庫文字一律跳脫，避免被當作 HTML。
    label = "你" if mine else "裝修小助手"
    foot = f"<small>{html.escape(source)}</small>" if source else ""
    st.html(f'<div class="msg {"mine" if mine else ""}"><b>{label}</b>{html.escape(text)}{foot}</div>')


history = st.session_state.setdefault("history", [])
if st.session_state.pop("reset_input", False):
    st.session_state["draft"] = ""
left, right = st.columns([3, 1], vertical_alignment="center")
left.html(f'<div style="color:#41675f;font-size:14px">問答來源　·　{"Supabase" if remote else "本機 CSV"}</div>')
if right.button("清除對話", disabled=not history):
    del st.session_state["history"]
    st.session_state["reset_input"] = True
    st.rerun()

if not history:
    bubble("你好！今天想了解哪一項裝修問題？可以點選下方範例，或直接輸入問題。")
    for col, example in zip(st.columns(3), ["老屋翻新要多久？", "地板怎麼選？", "施工噪音怎麼管？"]):
        if col.button(example, width="stretch"):
            st.session_state["draft"] = example

for question, hits in history:
    bubble(question, True)
    q, answer, score = hits[0]
    if score < 0.6:
        bubble("目前找不到足夠相似的問題。請補充裝修項目、空間或材料名稱，再試一次。")
        continue
    bubble(answer, source=f"參考問題　{q}　·　相似度 {score:.3f}")
    for q, answer, score in hits[1:]:
        if score >= 0.6:
            with st.expander("相關問題　" + q):
                st.text(answer)

with st.form("ask"):
    prompt = st.text_input("想問什麼？", placeholder="例如：30 坪老屋重新裝潢需要幾個月？",
                           key="draft", max_chars=200)
    sent = st.form_submit_button("送出查詢", type="primary", width="stretch")
if sent:
    if not prompt.strip():
        st.warning("請先輸入問題。")
    else:
        try:
            with st.spinner("正在比對裝修問答…"):
                matches = search(prompt.strip())
            history.append((prompt.strip(), matches))
            st.session_state["reset_input"] = True
            st.rerun()
        except requests.RequestException:
            st.error("無法連線至資料庫，請確認網路及專案狀態。")
        except ValueError as exc:
            st.error(str(exc) if str(exc).startswith(("請","知識庫","資料庫","沒有")) else "請檢查模型與向量資料格式。")
        except Exception:
            st.error("搜尋未完成。請確認模型已下載、問答檔案存在，且資料欄位正確。")

st.html('<div class="note"><b>使用提醒</b><br>此模型僅供教學展示。回覆來自既有問答，相似度不代表正確率。請勿輸入個人資料，實際施工請洽專業人員。</div>')
