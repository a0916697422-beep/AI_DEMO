# AI 線上客服系統

AI_DEMO · AI問答系統

這個 Streamlit 示範程式從室內裝修問答庫搜尋相似問題，直接顯示原有回答。每次提問獨立搜尋，不會將歷史對話加入查詢。

## 在 Windows PowerShell 啟動

在專案目錄執行。已有 Python 3.12 虛擬環境時可略過第一行。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run main.py --server.port 8502
```

開啟 http://localhost:8502 。第一次使用需連網下載 FastEmbed 模型。點選範例後可修改文字，再按「送出查詢」。按「清除對話」可移除本次工作階段的紀錄。

## 資料來源

- 本機模式只需將 qa_512.csv 放在 main.py 旁，保留 id、question、answer 和 v001 至 v512。未設定 Supabase 時自動使用此檔案。
- 雲端模式請先確認 public.qa_512 已匯入 300 筆問答。資料表須包含 id、question、answer 和 embedding（vector(512)）。匯入腳本未隨倉庫公開。確認資料適合公開後，為 anon 角色設定 SELECT 權限與 RLS 讀取政策。

在專案根目錄的 .env 填入以下兩項，儲存後重新整理網頁。請勿提交 .env 或使用管理金鑰。

```dotenv
SUPABASE_URL=https://你的專案代碼.supabase.co
SUPABASE_PUBLISHABLE_KEY=你的公開金鑰
```

雲端模式透過 REST API 讀取可見問答與向量，快取五分鐘。連線失敗時顯示錯誤。此版本用一次請求讀取目前的 300 筆資料，若資料量超過 API 回傳上限，需改用分頁或資料庫端搜尋。

## 搜尋與驗證

1. 使用 BAAI/bge-small-zh-v1.5 將問題轉成 512 維向量。更換模型時也需重新產生知識庫向量。
2. 在 Streamlit 伺服器上以 NumPy 計算餘弦相似度，選出前三名。示範門檻為 0.60，低於門檻的結果不顯示。門檻尚未經正式評測。
3. 試問「老屋翻新要多久？」應優先看到 20 到 30 坪老屋翻新的工期，並可展開相關問答。空白送出時應提示輸入問題。

若要發佈至 Streamlit 託管環境，入口選 main.py，將 requirements.txt 一併部署。本機資料模式需包含 qa_512.csv，雲端模式則將上述兩個設定存成環境變數。這個示範頁面沒有登入限制，請只提供可公開的問答。
