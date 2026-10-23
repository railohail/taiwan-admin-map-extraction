# IJGIS 投稿格式核對(2026-09-07)

來源:Taylor & Francis 的 IJGIS「Instructions for authors」(tandfonline 直接擋爬蟲,透過 r.jina.ai 鏡像讀取)+ Overleaf 官方模板頁 + IJGIS 特刊 CFP。引號內為原文。

## 一眼看完:符合 / 不符合

| 項目 | IJGIS 規定 | 我們現況 | 狀態 |
|---|---|---|---|
| 字數 | "There are no word limits" ;典型 18–20 頁 ≈ "5,000–8,000 words" | §1–7 ≈ **15,800 字**(不含附錄、參考文獻) | ⚠ 沒有硬限制,但約為典型長度的 2 倍 |
| 摘要 | "unstructured abstract of 200 words" | 193 字 | ✅ |
| 關鍵字 | "Between 2 and 5 keywords" | 5 個 | ✅ |
| 標題 | 無字數規定 | 17 字 | ✅ |
| 審稿 | **"double anonymous peer review"** | 稿件內有作者/校名 | ✗ 投稿版要去識別化(見下) |
| Data and codes availability statement | **必填**;"cannot be satisfied by 'available upon reasonable request'";要放 Figshare/Dryad/雲端的 **PRIVATE SHARING LINK** | 目前寫「on acceptance 釋出於 [repository URL]」 | ✗ 投稿前就要先建好匿名 deposit 並填入私人連結 |
| Declaration/Disclosure of interest | 結構要求列有 "declaration of interest statement" | 缺 | ✗ 已補一段 stub(main.tex) |
| 圖片 | "300 dpi for colour, at the correct size";彩圖免費 | 5 張 PNG 皆 300 dpi、1300–2400 px 寬 | ✅ |
| 圖表位置 | "inserted into the main document" | 已內嵌 | ✅ |
| 參考文獻格式 | 作者–年份;T&F 提供 reference guide(files.taylorandfrancis.com/tf_v.pdf) | natbib + apalike(作者–年份) | ⚠ 內容相容,投稿時換成 T&F 模板附的 .bst |
| LaTeX 模板 | "InteractTFVLaTeX.zip"(interact class;Overleaf 模板為 tGIS2e) | 自訂 article class | ⚠ 投稿時換 class;內容不用改 |
| ORCID | 標題頁 "Where available, please also include ORCiDs" | 無 | 申請一個(免費,5 分鐘) |
| 單位 | SI 單位 | 無單位問題 | ✅ |
| Key policy highlights | "if appropriate",3–5 條約 100 字 | 屬政策類文章用,我們不適用 | 略 |
| 預印本 | "Authors should only deposit anonymous manuscripts to online depositories" | 未上傳 | 決定前**不要**掛署名 arXiv |

## 投稿前要做的事(依重要性)

1. **Data & code deposit(最花時間的一項)**
   把要釋出的東西(生成資料集或其樣本+生成腳本、偵測器 checkpoint、prompt/JSON schema、評估與分析腳本)打包上 Figshare 或 Zenodo,設為 private link,填進 statement。內容本身要匿名(README 不能有姓名、校名、GitHub 帳號)。
2. **去識別化**
   標題頁(姓名、單位、ORCID、通訊作者 email)另存一個 cover page 檔上傳;正文檔案把 `\author` 拿掉。正文目前唯一要留意的是 main.tex 的作者區塊與 §6.6 的 "Our earlier characterisation…"(指本文前段,不是指自己以前的論文,可保留)。
3. **長度取捨(請老師決定)**
   沒有硬限制,但 15.8k 字約為期刊典型的兩倍。若要壓,最可切的是把 §6 中的 SAM3 對照、set-of-marks 細節、retrieval 的 metadata enrichment 細節移到附錄或 supplemental(Figshare 上可放),主文目標 10–11k。方法與主結果不動。
4. **換模板**:下載 InteractTFVLaTeX.zip(或用 Overleaf 的 IJGIS 模板),換 documentclass 與 .bst;xeCJK 要確認在該 class 下仍可用(正文有縣市/鄉鎮中文字)。
5. **補齊**:Disclosure statement(已加 stub)、Acknowledgements/funding(中研院 GIS 計畫的計畫編號)、ORCID、共同作者順序與單位(老師確認後填入 main.tex 註解處)。

## 已經動的檔案
- `main.tex`:第一作者單位已填(中央大學資訊工程學系／人工智慧國際碩士學位學程);三位共同作者留註解待確認順序與單位;新增 Disclosure statement 一段。
