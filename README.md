# OSAT_FAC

FAC control limit 計算工具。建議使用 Python 3.10。

```powershell
python -m pip install -r requirements.txt
python generate_fac_rawdata.py
python oob_module_NGK_nostatic.py
```

產生器預設在 `input` 建立 200 張模擬圖，10 種 Pattern 各 20 張。輸出包括 `All_Chart_Information.xlsx` 和 `raw_charts`。現有資料可保留，另用 `python generate_fac_rawdata.py --output input_sim --per-pattern 20 --seed 704` 生成一組新的資料。在程式的「更換資料」選取產生的 Excel 和 CSV 資料夾。

AllChart 的 `Resolution` 是量測解析度。`digit` 接受 0 到 14 的整數，管制限取到小數點後 `digit + 1` 位。留空時依 `Resolution` 的小數位數取整。FAC 工具列開啟取樣降頻時，每張圖可用 `smplngrefresh` 指定自己的間隔。
